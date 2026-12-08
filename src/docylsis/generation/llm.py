"""Model clients. One interface: complete(messages, schema, num_ctx, max_tokens) -> LLMResult.

OllamaClient calls Ollama's /api/chat with stdlib urllib (no extra dependency):
- `format` = the answer's JSON schema (Ollama structured outputs), so the model is
  constrained to valid JSON of that shape; the caller still validates with Pydantic.
- `num_ctx` is always sent: Ollama's default context is small and it truncates the
  prompt silently when the prompt is longer (spec 7.6).
- temperature 0 and a fixed seed, so runs are repeatable.
Tests use FakeLLM (tests/conftest.py) with the same interface; CI never calls a model.
"""

import json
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


class OllamaClient:
    def __init__(self, model: str, url: str = "http://127.0.0.1:11434", timeout: float = 300.0):
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout

    def complete(self, messages: list[dict], *, schema: dict, num_ctx: int, max_tokens: int) -> LLMResult:
        body = {"model": self.model, "messages": messages, "stream": False, "format": schema,
                "options": {"num_ctx": num_ctx, "num_predict": max_tokens, "temperature": 0, "seed": 0}}
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as e:
            detail = e.read()[:300].decode("utf-8", "replace")
            if "repeat limit" in detail:
                raise DegenerateOutput(detail) from e
            raise LLMError(f"ollama {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            raise LLMError(f"ollama unreachable at {self.url}: {e}") from e
        if "message" not in data:
            raise LLMError(f"unexpected ollama reply: {str(data)[:200]}")
        return LLMResult(text=data["message"].get("content", ""), model=self.model,
                         prompt_tokens=data.get("prompt_eval_count"), completion_tokens=data.get("eval_count"),
                         truncated=data.get("done_reason") == "length")
