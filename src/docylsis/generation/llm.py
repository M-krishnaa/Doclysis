"""Model clients. One interface: complete(messages, schema, num_ctx, max_tokens) -> LLMResult.

OllamaClient is the local model, AnthropicClient the remote one (Claude).

OllamaClient calls Ollama's /api/chat with stdlib urllib (no extra dependency):
- `format` = the answer's JSON schema (Ollama structured outputs), so the model is
  constrained to valid JSON of that shape; the caller still validates with Pydantic.
- `num_ctx` is always sent: Ollama's default context is small and it truncates the
  prompt silently when the prompt is longer (spec 7.6).
- temperature 0 and a fixed seed, so runs are repeatable.
Tests use FakeLLM (tests/conftest.py) with the same interface; CI never calls a model.
"""

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


class LLMError(Exception):
    """The model server failed or returned something unusable."""


class DegenerateOutput(LLMError):
    """The server aborted generation because the model looped (Ollama: "token repeat limit
    reached"). The model is at fault, not the server, so callers treat it as invalid output."""


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    prompt_tokens: int | None      # as counted by the server
    completion_tokens: int | None
    truncated: bool = False        # the answer hit max_tokens
    stop_reason: str | None = None  # e.g. "refusal" from Claude; the text then may not match the schema
    cost_usd: float | None = None  # estimated from token counts; local models cost 0


class OllamaClient:
    """Local model through Ollama's /api/chat, streamed so one call has a wall-clock
    deadline. A non-streamed reply sends nothing until generation ends, and a stalled
    grammar-constrained decode once held a call for 37 minutes (Step 11). Closing the
    connection makes Ollama stop generating."""

    def __init__(self, model: str, url: str = "http://127.0.0.1:11434", deadline: float = 120.0,
                 think: bool | None = None):
        self.model = model
        self.url = url.rstrip("/")
        self.deadline = deadline
        self.think = think

    def complete(self, messages: list[dict], *, schema: dict, num_ctx: int, max_tokens: int) -> LLMResult:
        body = {"model": self.model, "messages": messages, "stream": True, "format": schema,
                "options": {"num_ctx": num_ctx, "num_predict": max_tokens, "temperature": 0, "seed": 0}}
        if self.think is not None:   # thinking models (qwen3.5) spend the token budget thinking unless told not to
            body["think"] = self.think
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        stop_at = time.monotonic() + self.deadline
        parts, last = [], None
        try:
            # the socket timeout bounds the wait for each line; stop_at bounds the whole call
            with urllib.request.urlopen(req, timeout=self.deadline) as resp:
                for line in resp:
                    # checked on every line, blank ones too: a stalled server that only sends
                    # keep-alive blank lines once held a call for 11 minutes past a 120 s deadline
                    if time.monotonic() > stop_at:
                        raise DegenerateOutput(f"no complete reply within {self.deadline:.0f} s")
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise _ollama_error(data["error"])
                    parts.append(data.get("message", {}).get("content", ""))
                    if data.get("done"):
                        last = data
                        break
                    if time.monotonic() > stop_at:
                        raise DegenerateOutput(f"no complete reply within {self.deadline:.0f} s")
        except urllib.error.HTTPError as e:
            raise _ollama_error(e.read()[:300].decode("utf-8", "replace"), e.code) from e
        except TimeoutError as e:
            raise DegenerateOutput(f"no output for {self.deadline:.0f} s") from e
        except (urllib.error.URLError, json.JSONDecodeError) as e:
            raise LLMError(f"ollama unreachable at {self.url}: {e}") from e
        if last is None:
            raise LLMError("ollama stream ended without a final message")
        return LLMResult(text="".join(parts), model=self.model,
                         prompt_tokens=last.get("prompt_eval_count"), completion_tokens=last.get("eval_count"),
                         truncated=last.get("done_reason") == "length")


def _ollama_error(detail: str, code: int | None = None) -> LLMError:
    """A looping model is the model's fault (escalation may help); anything else is not."""
    if "repeat limit" in detail:
        return DegenerateOutput(detail)
    return LLMError(f"ollama {code or 'error'}: {detail}")


def api_schema(schema: dict) -> dict:
    """Pydantic JSON schema -> the subset Claude's structured outputs accept.

    The API needs additionalProperties: false and every property required on each
    object, and rejects string/array length constraints. Those constraints are dropped
    here and still enforced afterwards by our own Pydantic validation (ask.py)."""
    if isinstance(schema, list):
        return [api_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: api_schema(v) for k, v in schema.items()
           if k not in ("minLength", "maxLength", "minItems", "maxItems", "default")}
    if out.get("type") == "object" and "properties" in out:
        out["additionalProperties"] = False
        out["required"] = list(out["properties"])
    return out


class AnthropicClient:
    """Remote model through Anthropic's official SDK (decision note 024).

    Structured output via output_config.format; thinking stays adaptive (Claude Haiku
    5.5 runs it by default) with a low effort to keep cost and latency down, so
    max_tokens must cover thinking plus the answer. No sampling parameters: the
    current API rejects them. The SDK retries rate limits and 5xx itself (2 retries)."""

    def __init__(self, model: str, *, api_key: str | None, effort: str = "low",
                 usd_per_mtok_in: float = 0.0, usd_per_mtok_out: float = 0.0, timeout: float = 60.0):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=2)
        self.model = model
        self.effort = effort
        self.prices = (usd_per_mtok_in, usd_per_mtok_out)

    def complete(self, messages: list[dict], *, schema: dict, num_ctx: int, max_tokens: int) -> LLMResult:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        a = self._anthropic
        try:
            resp = self.client.messages.create(
                model=self.model, max_tokens=max_tokens, system=system, messages=turns,
                output_config={"effort": self.effort,
                               "format": {"type": "json_schema", "schema": api_schema(schema)}})
        except a.AuthenticationError as e:
            raise LLMError("anthropic: authentication failed (check the API key)") from e
        except a.RateLimitError as e:
            raise LLMError("anthropic: rate limited after retries") from e
        except a.APIStatusError as e:
            raise LLMError(f"anthropic {e.status_code}: {type(e).__name__}: {str(e.message)[:200]}") from e
        except a.APIConnectionError as e:
            raise LLMError(f"anthropic unreachable: {type(e).__name__}") from e
        text = next((b.text for b in resp.content if b.type == "text"), "")
        usage = resp.usage
        cost = (usage.input_tokens * self.prices[0] + usage.output_tokens * self.prices[1]) / 1_000_000
        return LLMResult(text=text, model=self.model, prompt_tokens=usage.input_tokens,
                         completion_tokens=usage.output_tokens, truncated=resp.stop_reason == "max_tokens",
                         stop_reason=resp.stop_reason, cost_usd=cost)
