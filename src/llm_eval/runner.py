"""Runs a benchmark and saves every result as soon as it is known."""

from __future__ import annotations

import datetime as dt
import os
import platform
import secrets
from collections.abc import Callable
from pathlib import Path

from . import __version__
from .client import GenerationTimeout, OllamaClient, OllamaError, OllamaUnavailable
from .dataset import dataset_sha256, load_cases, select_cases
from .models import BenchmarkConfig, Case, JsonCheck, Manifest, ModelInfo, Result, Run, Score
from .prompting import prompt_sha256, render
from .schemas import SCHEMAS
from .scoring import score_output

Progress = Callable[[int, int, Result], None]


class RunError(RuntimeError):
    pass


def _environment() -> dict[str, str]:
    # Hardware matters for the speed numbers. No host or user names: reports get shared.
    return {"python": platform.python_version(), "os": platform.system(),
            "machine": platform.machine(), "cpu_count": str(os.cpu_count())}


def resolve_models(client: OllamaClient, names: list[str]) -> list[ModelInfo]:
    installed = {m.name: m for m in client.models()}
    chosen, missing = [], []
    for name in names:
        info = installed.get(name) or installed.get(f"{name}:latest")
        if info:
            chosen.append(info.model_copy(update={"name": name}))
        else:
            missing.append(name)
    if missing:
        pulls = "\n".join(f"  ollama pull {name}" for name in missing)
        raise RunError(f"these models are not installed. Run:\n{pulls}")
    return chosen


def run_case(client: OllamaClient, model: str, case: Case, config: BenchmarkConfig,
             repeat: int = 0) -> Result:
    prompt = render(case, config.prompt_version)
    schema = None
    if config.structured_output and isinstance(case.check, JsonCheck):
        schema = SCHEMAS[case.check.schema_name].model_json_schema()
    base = {
        "model": model, "case_id": case.id, "category": case.category,
        "subcategory": case.subcategory, "difficulty": case.difficulty, "repeat": repeat,
        "base_id": case.base_id, "perturbation": case.perturbation, "prompt": prompt,
    }
    failed = Score(passed=False, score=0, format_ok=False,
                   schema_valid=False if isinstance(case.check, JsonCheck) else None)
    try:
        reply = client.generate(model, prompt, config.options, system=case.system, schema=schema)
    except OllamaUnavailable:
        raise
    except GenerationTimeout as exc:
        return Result(**base, status="timeout", error=str(exc), score=failed)
    except OllamaError as exc:
        return Result(**base, status="error", error=str(exc), score=failed)
    return Result(**base, output=reply.text, truncated=reply.truncated, timing=reply.timing,
                  score=score_output(case, reply.text))


def run_benchmark(config: BenchmarkConfig, client: OllamaClient, runs_dir: str | Path = "runs",
                  *, resume: str | None = None, progress: Progress | None = None) -> Path:
    """Run every (model, case, repeat) and return the run's folder."""
    cases = select_cases(load_cases(config.dataset_dir, config.categories),
                         limit=config.limit, perturbations=config.perturbations)
    models = resolve_models(client, config.models)
    fingerprint, prompts = dataset_sha256(cases), prompt_sha256(config.prompt_version)
    done: dict[tuple[str, str, int], Result] = {}
    if resume:
        folder = Path(runs_dir) / resume
        previous = load_run(folder)
        old = previous.manifest
        same = (old.config == config and old.dataset_sha256 == fingerprint
                and old.prompt_sha256 == prompts and old.models == models)
        if not same:
            raise RunError("cannot resume: the config, dataset, prompts or models have changed")
        done = {r.key: r for r in previous.results if r.status == "ok"}
        # Failed cases are tried again, and a half-written last line is dropped.
        _write_results(folder, list(done.values()))
    else:
        now = dt.datetime.now(dt.timezone.utc)
        run_id = f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
        folder = Path(runs_dir) / run_id
        folder.mkdir(parents=True)
        manifest = Manifest(
            run_id=run_id, created_at=now.isoformat(timespec="seconds"),
            platform_version=__version__, config=config, dataset_sha256=fingerprint,
            prompt_sha256=prompts, case_count=len(cases), models=models,
            ollama_version=client.version(), environment=_environment(),
        )
        (folder / "manifest.json").write_text(manifest.model_dump_json(indent=2) + "\n", "utf-8")

    total = len(models) * len(cases) * config.repeats
    count = len(done)
    with (folder / "results.jsonl").open("a", encoding="utf-8") as out:
        # One model at a time, so that models never compete for memory.
        for model in config.models:
            todo = [(c, n) for n in range(config.repeats) for c in cases
                    if (model, c.id, n) not in done]
            if not todo:
                continue
            client.load(model, config.options)
            for case, repeat in todo:
                result = run_case(client, model, case, config, repeat)
                out.write(result.model_dump_json() + "\n")
                out.flush()
                count += 1
                if progress:
                    progress(count, total, result)
            client.unload(model)
    return folder


def _write_results(folder: Path, results: list[Result]) -> None:
    temporary = folder / "results.jsonl.tmp"
    temporary.write_text("".join(r.model_dump_json() + "\n" for r in results), "utf-8")
    temporary.replace(folder / "results.jsonl")


def load_run(folder: str | Path) -> Run:
    folder = Path(folder)
    try:
        manifest = Manifest.model_validate_json((folder / "manifest.json").read_text("utf-8"))
    except FileNotFoundError as exc:
        raise RunError(f"no run found in {folder}") from exc
    path = folder / "results.jsonl"
    lines = path.read_text("utf-8").split("\n") if path.is_file() else []
    results = []
    for number, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            results.append(Result.model_validate_json(line))
        except ValueError as exc:
            if number == len(lines) - 1:
                break  # The run was interrupted while writing this line.
            raise RunError(f"{path}:{number + 1} is damaged: {exc}") from exc
    return Run(manifest=manifest, results=results)


def rescore(run: Run, dataset_dir: str | Path) -> Run:
    """Score saved replies again with the current rules and dataset. No model is called.

    Refuses if a prompt has changed, because the saved reply would answer another question.
    """
    config = run.manifest.config
    cases = select_cases(load_cases(dataset_dir, config.categories), limit=config.limit,
                         perturbations=config.perturbations)
    by_id = {c.id: c for c in cases}
    if len(by_id) != run.manifest.case_count:
        raise RunError("cannot rescore: cases were added or removed")
    results = []
    for r in run.results:
        case = by_id.get(r.case_id)
        if case is None or render(case, config.prompt_version) != r.prompt:
            raise RunError(f"cannot rescore: the prompt of {r.case_id} has changed")
        score = score_output(case, r.output) if r.status == "ok" else r.score
        results.append(r.model_copy(update={"score": score}))
    manifest = run.manifest.model_copy(update={"dataset_sha256": dataset_sha256(cases)})
    return Run(manifest=manifest, results=results)


def save_run(run: Run, folder: str | Path) -> None:
    folder = Path(folder)
    _write_results(folder, run.results)
    (folder / "manifest.json").write_text(run.manifest.model_dump_json(indent=2) + "\n", "utf-8")


def expected_results(run: Run) -> int:
    m = run.manifest
    return len(m.models) * m.case_count * m.config.repeats


def list_runs(*folders: str | Path) -> list[Path]:
    """Run folders, newest first."""
    found = [p.parent for f in folders for p in Path(f).glob("*/manifest.json")]
    return sorted(found, key=lambda p: p.name, reverse=True)
