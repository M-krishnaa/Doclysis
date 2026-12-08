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
