"""Remote client request shape, cost and error mapping, with the SDK call stubbed (no network)."""

import types

import anthropic
import httpx2
import pytest

from docylsis.generation.ask import ANSWER_SCHEMA
from docylsis.generation.llm import AnthropicClient, LLMError, api_schema


def test_api_schema_meets_structured_output_rules():
    s = api_schema(ANSWER_SCHEMA)
    claim = s["$defs"]["Claim"]
    for obj in (s, claim):
        assert obj["additionalProperties"] is False and set(obj["required"]) == set(obj["properties"])
    text = str(s)
    assert "maxLength" not in text and "maxItems" not in text and "minLength" not in text
    assert "maxLength" in str(ANSWER_SCHEMA)          # the original keeps them for our Pydantic check


def stub_client(response=None, error=None):
    c = AnthropicClient("claude-haiku-5-5", api_key="test-key", usd_per_mtok_in=0.10, usd_per_mtok_out=0.50)
    calls = []

    def create(**kw):
        calls.append(kw)
        if error:
            raise error
        return response
    c.client = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))
    return c, calls


def reply(text='{"insufficient": false, "claims": []}', stop="end_turn", tin=2000, tout=300):
    return types.SimpleNamespace(content=[types.SimpleNamespace(type="thinking"), types.SimpleNamespace(type="text", text=text)],
                                 stop_reason=stop, usage=types.SimpleNamespace(input_tokens=tin, output_tokens=tout))


MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "question + sources"}]


def test_request_shape_and_cost():
    c, calls = stub_client(reply())
    out = c.complete(MESSAGES, schema=ANSWER_SCHEMA, num_ctx=32000, max_tokens=4096)
    kw = calls[0]
    assert kw["model"] == "claude-haiku-5-5" and kw["max_tokens"] == 4096 and kw["system"] == "rules"
    assert kw["messages"] == [{"role": "user", "content": "question + sources"}]
    assert kw["output_config"]["effort"] == "low"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert not {"temperature", "top_p", "top_k"} & set(kw)
    assert out.text.startswith('{"insufficient"') and out.prompt_tokens == 2000
    assert out.cost_usd == pytest.approx((2000 * 0.10 + 300 * 0.50) / 1e6)


def test_max_tokens_and_refusal_are_reported():
    c, _ = stub_client(reply(stop="max_tokens"))
    assert c.complete(MESSAGES, schema=ANSWER_SCHEMA, num_ctx=1, max_tokens=1).truncated
    c, _ = stub_client(reply(text="", stop="refusal"))
    out = c.complete(MESSAGES, schema=ANSWER_SCHEMA, num_ctx=1, max_tokens=1)
    assert out.stop_reason == "refusal" and out.text == ""


REQ = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize("error,needle", [
    (anthropic.AuthenticationError("bad", response=httpx2.Response(401, request=REQ), body=None), "authentication"),
    (anthropic.RateLimitError("slow", response=httpx2.Response(429, request=REQ), body=None), "rate limited"),
    (anthropic.InternalServerError("boom", response=httpx2.Response(500, request=REQ), body=None), "500"),
    (anthropic.APIConnectionError(request=REQ), "unreachable"),
])
def test_errors_become_llm_errors_without_the_key(error, needle):
    c, _ = stub_client(error=error)
    with pytest.raises(LLMError) as e:
        c.complete(MESSAGES, schema=ANSWER_SCHEMA, num_ctx=1, max_tokens=1)
    assert needle in str(e.value) and "test-key" not in str(e.value)


# --- Ollama streaming client ----------------------------------------------------------

import io
import json as _json
import urllib.error

from docylsis.generation.llm import DegenerateOutput, LLMError, OllamaClient


class _Stream(io.BytesIO):
    def __init__(self, lines, on_line=None):
        super().__init__(b"".join(_json.dumps(x).encode() + b"\n" for x in lines))
        self.on_line = on_line

    def __iter__(self):
        for line in self.getvalue().splitlines(keepends=True):
            if self.on_line:
                self.on_line()
            yield line


def _ollama(monkeypatch, lines=None, raises=None, on_line=None):
    sent = {}

    def urlopen(req, timeout):
        sent.update(body=_json.loads(req.data), timeout=timeout)
        if raises:
            raise raises
        return _Stream(lines, on_line)
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return sent


def _call(client=None):
    return (client or OllamaClient("qwen")).complete([{"role": "user", "content": "q"}], schema={"type": "object"},
                                                     num_ctx=4096, max_tokens=768)


def test_ollama_stream_is_joined(monkeypatch):
    sent = _ollama(monkeypatch, [{"message": {"content": '{"a"'}}, {"message": {"content": ": 1}"}},
                                 {"message": {"content": ""}, "done": True, "done_reason": "stop",
                                  "prompt_eval_count": 10, "eval_count": 4}])
    r = _call()
    assert (r.text, r.prompt_tokens, r.completion_tokens, r.truncated) == ('{"a": 1}', 10, 4, False)
    assert sent["body"]["stream"] is True and sent["body"]["options"]["num_predict"] == 768


def test_ollama_length_stop_is_truncated(monkeypatch):
    _ollama(monkeypatch, [{"message": {"content": "{"}, "done": True, "done_reason": "length"}])
    assert _call().truncated


def test_ollama_deadline_stops_a_runaway_generation(monkeypatch):
    clock = iter(range(0, 10_000, 50))
    monkeypatch.setattr("docylsis.generation.llm.time.monotonic", lambda: next(clock))
    _ollama(monkeypatch, [{"message": {"content": " "}}] * 100)
    with pytest.raises(DegenerateOutput):
        _call(OllamaClient("qwen", deadline=120))


@pytest.mark.parametrize("raises,kind", [
    (TimeoutError("timed out"), DegenerateOutput),
    (urllib.error.URLError("refused"), LLMError),
])
def test_ollama_transport_errors(monkeypatch, raises, kind):
    _ollama(monkeypatch, raises=raises)
    with pytest.raises(kind) as e:
        _call()
    assert type(e.value) is kind


def test_ollama_errors_in_stream(monkeypatch):
    _ollama(monkeypatch, [{"message": {"content": "x"}}, {"error": "token repeat limit reached"}])
    with pytest.raises(DegenerateOutput):
        _call()
    _ollama(monkeypatch, [{"error": "model not found"}])
    with pytest.raises(LLMError) as e:
        _call()
    assert type(e.value) is LLMError
    _ollama(monkeypatch, [{"message": {"content": "x"}}])            # stream cut off
    with pytest.raises(LLMError):
        _call()


def test_ollama_deadline_holds_when_the_server_sends_only_blank_lines(monkeypatch):
    """Experiment 2: a stalled call ran 11 minutes past a 120 s deadline."""
    clock = iter(range(0, 10_000, 50))
    monkeypatch.setattr("docylsis.generation.llm.time.monotonic", lambda: next(clock))

    def urlopen(req, timeout):
        s = io.BytesIO(b"\n" * 100)
        s.__iter__ = None
        return s
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(DegenerateOutput):
        _call(OllamaClient("qwen", deadline=120))
