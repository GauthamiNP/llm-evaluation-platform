from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from llm_eval.client import OllamaClient
from llm_eval.dataset import load_cases
from llm_eval.models import (
    AnswerCheck,
    BenchmarkConfig,
    Case,
    CodeCheck,
    JsonCheck,
    SummaryCheck,
    TextCheck,
)

ROOT = Path(__file__).parent.parent
DATASETS = ROOT / "datasets"


def perfect_reply(case: Case) -> str:
    check = case.check
    if isinstance(check, AnswerCheck):
        return f"Some working.\nANSWER: {check.expected}"
    if isinstance(check, CodeCheck):
        return f"```python\n{check.solution}```"
    if isinstance(check, JsonCheck):
        return json.dumps(check.expected, ensure_ascii=False)
    assert isinstance(check, SummaryCheck | TextCheck)
    return check.reference


class FakeOllama:
    """Speaks Ollama's HTTP API, so tests exercise the real client."""

    def __init__(
        self, reply: Callable[[str, str], str], models: tuple[str, ...] = ("a:1b", "b:1b")
    ):
        self.reply, self.models, self.requests = reply, models, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.0-test"})
        if path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": m,
                            "digest": f"digest-{m}",
                            "size": 1,
                            "details": {
                                "parameter_size": "1B",
                                "quantization_level": "Q4",
                                "family": "x",
                            },
                        }
                        for m in self.models
                    ]
                },
            )
        body = json.loads(request.content)
        if path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        self.requests.append(body)
        text = self.reply(body["model"], body["messages"][-1]["content"])
        half = len(text) // 2
        chunks = [
            {"message": {"content": part}, "done": False} for part in (text[:half], text[half:])
        ]
        chunks.append(
            {
                "message": {"content": ""},
                "done": True,
                "done_reason": "stop",
                "load_duration": 0,
                "prompt_eval_count": 10,
                "eval_count": 20,
                "eval_duration": 1_000_000_000,
            }
        )
        return httpx.Response(200, content="\n".join(map(json.dumps, chunks)))

    def client(self) -> OllamaClient:
        return OllamaClient("http://test", transport=httpx.MockTransport(self))


@pytest.fixture(scope="session")
def cases() -> list[Case]:
    return load_cases(DATASETS)


@pytest.fixture
def config() -> BenchmarkConfig:
    return BenchmarkConfig(models=["a:1b", "b:1b"], dataset_dir=str(DATASETS), limit=2)
