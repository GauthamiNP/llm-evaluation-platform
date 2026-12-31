"""A small Ollama client that streams, so time to first token can be measured."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from .models import Generation, GenerationOptions, ModelInfo, Timing

DEFAULT_HOST = "http://localhost:11434"


class OllamaError(RuntimeError):
    """The request failed. The run can go on to the next case."""


class OllamaUnavailable(OllamaError):
    """The server cannot be reached, so there is no point in going on."""


class GenerationTimeout(OllamaError):
    pass


def resolve_host(host: str | None = None) -> str:
    value = (host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).rstrip("/")
    if "://" not in value:
        value = f"http://{value}"
    # OLLAMA_HOST is often set to the address that the *server* binds to.
    return value.replace("://0.0.0.0", "://localhost")


class OllamaClient:
    def __init__(self, host: str | None = None, timeout_s: float = 180,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.host = resolve_host(host)
        self.timeout_s = timeout_s
        self._http = httpx.Client(base_url=self.host, transport=transport,
                                  timeout=httpx.Timeout(timeout_s, connect=5))

    def close(self) -> None:
        self._http.close()

    def _json(self, method: str, path: str, **kwargs: Any) -> dict:
        try:
            response = self._http.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()
        except httpx.TransportError as exc:
            raise OllamaUnavailable(f"cannot reach Ollama at {self.host}: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaError(f"Ollama returned {exc.response.status_code} for {path}") from exc

    def version(self) -> str:
        return self._json("GET", "/api/version")["version"]

    def models(self) -> list[ModelInfo]:
        found = []
        for item in self._json("GET", "/api/tags").get("models", []):
            details = item.get("details") or {}
            found.append(ModelInfo(
                name=item["name"], digest=item["digest"], size_bytes=item.get("size"),
                parameter_size=details.get("parameter_size"),
                quantization=details.get("quantization_level"), family=details.get("family"),
            ))
        return sorted(found, key=lambda m: m.name)

    def load(self, model: str, options: GenerationOptions) -> None:
        """Load the model and warm it up, so the first case is not slower than the rest."""
        self.generate(model, "Say OK.", options.model_copy(update={"num_predict": 4}))

    def unload(self, model: str) -> None:
        self._json("POST", "/api/generate", json={"model": model, "keep_alive": 0})

    def generate(self, model: str, prompt: str, options: GenerationOptions, *,
                 system: str | None = None, schema: dict | None = None) -> Generation:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": model, "messages": messages, "stream": True, "options": options.model_dump(),
        }
        if schema is not None:
            body["format"] = schema
        parts: list[str] = []
        first: float | None = None
        final: dict | None = None
        start = time.perf_counter()
        try:
            with self._http.stream("POST", "/api/chat", json=body) as response:
                if response.status_code != 200:
                    message = response.read().decode("utf-8", "replace")[:300]
                    raise OllamaError(f"Ollama returned {response.status_code}: {message}")
                for line in response.iter_lines():
                    # httpx limits each read, not the whole reply, so check that here.
                    if time.perf_counter() - start > self.timeout_s:
                        raise GenerationTimeout(f"no complete reply in {self.timeout_s:g}s")
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise OllamaError(chunk["error"])
                    text = (chunk.get("message") or {}).get("content", "")
                    if text:
                        if first is None:
                            first = time.perf_counter() - start
                        parts.append(text)
                    if chunk.get("done"):
                        final = chunk
        except httpx.ConnectError as exc:
            raise OllamaUnavailable(f"cannot reach Ollama at {self.host}: {exc}") from exc
        except httpx.TimeoutException as exc:
            raise GenerationTimeout(f"no complete reply in {self.timeout_s:g}s") from exc
        except httpx.TransportError as exc:
            raise OllamaError(f"connection lost: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise OllamaError(f"unreadable reply from Ollama: {exc}") from exc
        if final is None:
            raise OllamaError("the reply ended early")
        total = time.perf_counter() - start
        load = final.get("load_duration", 0) / 1e9
        tokens = final.get("eval_count", 0)
        seconds = final.get("eval_duration", 0) / 1e9
        return Generation(
            text="".join(parts),
            truncated=final.get("done_reason") == "length",
            timing=Timing(
                ttft_s=None if first is None else round(max(first - load, 0), 4),
                total_s=round(max(total - load, 0), 4), load_s=round(load, 4),
                prompt_tokens=final.get("prompt_eval_count", 0), output_tokens=tokens,
                tokens_per_s=round(tokens / seconds, 2) if seconds > 0 else None,
            ),
        )
