import json

import httpx
import pytest
from conftest import FakeOllama, perfect_reply

from llm_eval.analysis import analyze
from llm_eval.client import OllamaClient, OllamaUnavailable, resolve_host
from llm_eval.dataset import select_cases
from llm_eval.models import GenerationOptions
from llm_eval.prompting import render
from llm_eval.report import csv_report, markdown_report, write_reports
from llm_eval.runner import RunError, expected_results, load_run, rescore, run_benchmark


@pytest.fixture
def server(cases):
    """Model a:1b is always right and b:1b never is."""
    book = {
        render(c): perfect_reply(c) for c in select_cases(cases, limit=None, perturbations=True)
    }
    return FakeOllama(lambda model, prompt: book.get(prompt, "OK") if model == "a:1b" else "dunno")


def test_full_run(server, config, tmp_path):
    folder = run_benchmark(config, server.client(), tmp_path)
    run = load_run(folder)
    assert len(run.results) == expected_results(run) == 2 * (5 * 2 + 2 * 5)
    a = analyze(run)
    assert [m.model for m in a.models] == ["a:1b", "b:1b"]
    assert a.models[0].overall == 1 and a.models[1].overall == 0
    assert all(p.model == "a:1b" for p in a.picks)
    # Two cases per task cannot prove a difference, however large it looks.
    assert all(p.tied_with == ["b:1b"] for p in a.picks)
    assert a.models[0].retention_total.value == 1
    assert a.models[1].retention_total.total == 0
    assert a.models[0].speed.tokens_per_s == 20


def test_reports_are_reproducible(server, config, tmp_path):
    run = load_run(run_benchmark(config, server.client(), tmp_path))
    first = [p.read_bytes() for p in write_reports(run, tmp_path)]
    assert first == [p.read_bytes() for p in write_reports(run, tmp_path)]
    report = markdown_report(run)
    assert run.manifest.dataset_sha256 in report and "Incomplete" not in report
    assert csv_report(run).count("\n") == len(run.results) + 1


def test_options_and_system_prompt_are_sent(server, config, tmp_path):
    config = config.model_copy(
        update={"limit": None, "categories": ["robustness"], "structured_output": True}
    )
    run_benchmark(config, server.client(), tmp_path)
    assert all(r["options"]["seed"] == 42 for r in server.requests)
    assert any(r["messages"][0]["role"] == "system" for r in server.requests)
    assert any("format" in r for r in server.requests)


def test_resume_continues_where_it_stopped(server, config, tmp_path):
    whole = load_run(run_benchmark(config, server.client(), tmp_path))
    folder = tmp_path / whole.manifest.run_id
    path = folder / "results.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:7]) + "\n" + lines[7][:40])
    assert "Incomplete run" in markdown_report(load_run(folder))
    server.requests.clear()
    run_benchmark(config, server.client(), tmp_path, resume=folder.name)
    run = load_run(folder)
    assert {r.key for r in run.results} == {r.key for r in whole.results}
    assert len(run.results) == len(whole.results)
    assert len(server.requests) == len(whole.results) - 7 + 2  # plus one warm-up per model


def test_rescore(server, config, tmp_path):
    folder = run_benchmark(config, server.client(), tmp_path)
    run = load_run(folder)
    wrong = [
        r.model_copy(update={"score": r.score.model_copy(update={"passed": False})})
        for r in run.results
    ]
    fixed = rescore(run.model_copy(update={"results": wrong}), config.dataset_dir)
    assert fixed == run
    other = [run.results[0].model_copy(update={"prompt": "something else"})]
    with pytest.raises(RunError, match="has changed"):
        rescore(run.model_copy(update={"results": other}), config.dataset_dir)


def test_resume_refuses_a_changed_config(server, config, tmp_path):
    folder = run_benchmark(config, server.client(), tmp_path)
    changed = config.model_copy(update={"prompt_version": "v2"})
    with pytest.raises(RunError, match="cannot resume"):
        run_benchmark(changed, server.client(), tmp_path, resume=folder.name)


def test_missing_model_names_the_fix(server, config, tmp_path):
    config = config.model_copy(update={"models": ["a:1b", "zzz"]})
    with pytest.raises(RunError, match="ollama pull zzz"):
        run_benchmark(config, server.client(), tmp_path)
    assert not list(tmp_path.iterdir())


def test_one_failed_request_does_not_stop_the_run(config, tmp_path):
    fake = FakeOllama(lambda m, p: "x")

    def flaky(request):
        if request.url.path == "/api/chat" and "muffins" in request.content.decode():
            return httpx.Response(500, text="boom")
        return fake(request)

    client = OllamaClient("http://test", transport=httpx.MockTransport(flaky))
    run = load_run(run_benchmark(config, client, tmp_path))
    failed = [r for r in run.results if r.status == "error"]
    assert failed and "boom" in failed[0].error
    assert len(run.results) == expected_results(run)


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ('{"error": "out of memory"}', "out of memory"),
        ('{"message": {"content": "hi"}, "done": false}', "ended early"),
        ("<html>", "unreadable"),
    ],
)
def test_bad_streams_raise(body, error):
    transport = httpx.MockTransport(lambda r: httpx.Response(200, content=body))
    with pytest.raises(Exception, match=error):
        OllamaClient("http://t", transport=transport).generate("m", "p", GenerationOptions())


def test_unreachable_server():
    def refuse(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(OllamaUnavailable, match="cannot reach"):
        OllamaClient("http://t", transport=httpx.MockTransport(refuse)).version()


def test_host_forms(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11434")
    assert resolve_host() == "http://localhost:11434"
    assert resolve_host("https://x.example/") == "https://x.example"


def test_load_time_is_not_counted():
    lines = [{"message": {"content": "hi"}}, {"done": True, "load_duration": int(5e9)}]
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, content="\n".join(map(json.dumps, lines)))
    )
    timing = (
        OllamaClient("http://t", transport=transport).generate("m", "p", GenerationOptions()).timing
    )
    assert timing.load_s == 5 and timing.total_s == 0 and timing.tokens_per_s is None
