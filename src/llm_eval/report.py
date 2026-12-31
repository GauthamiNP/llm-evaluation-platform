"""Benchmark reports. The same run always produces byte-identical files."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path

from .analysis import Analysis, Rate, analyze
from .models import Run
from .regression import Comparison
from .runner import expected_results


def pct(value: float) -> str:
    # Halves round up. Python's own formatting would turn 92.5 into 92.
    return f"{math.floor(value * 100 + 0.5 + 1e-9)}%"


def cell(r: Rate) -> str:
    return f"{pct(r.value)} ({r.passed}/{r.total})" if r.total else "n/a"


def num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    lines += ["| " + " | ".join(c.replace("|", "\\|") for c in row) + " |" for row in rows]
    return "\n".join(lines)


def markdown_report(run: Run, analysis: Analysis | None = None) -> str:
    a = analysis or analyze(run)
    m = run.manifest
    names = list(dict.fromkeys(c for s in a.models for c in s.categories))
    parts = [f"# Benchmark report: {m.run_id}", ""]
    missing = expected_results(run) - len(run.results)
    if missing:
        parts += [f"> **Incomplete run.** {missing} of {expected_results(run)} results are "
                  "missing, so models may not have seen the same cases.", ""]

    parts += ["## Best model per task", ""]
    rows = []
    for p in a.picks:
        low, high = p.rate.interval
        rows.append([p.category.capitalize(), p.model, cell(p.rate), f"{pct(low)} to {pct(high)}",
                     ", ".join(p.tied_with) or "none"])
    parts += [table(["Task", "Best model", "Pass rate", "95% interval", "Not clearly worse"], rows),
              "", "\"Not clearly worse\" lists models whose gap to the best could be chance "
              "(exact McNemar test, p >= 0.05). With this few cases, treat those as ties.", ""]
    if a.fastest:
        parts += [f"Fastest model: **{a.fastest}**.", ""]

    parts += ["## Correctness", "", table(
        ["Model", "Overall", *[c.capitalize() for c in names]],
        [[s.model, pct(s.overall), *[cell(s.categories[c]) if c in s.categories else "n/a"
                                     for c in names]] for s in a.models]),
        "", "Overall is the mean of the task pass rates, so every task counts equally.", ""]

    parts += ["## Schema validation", "", table(
        ["Model", "Valid against schema", "Bare JSON, no extra text", "Followed reply format"],
        [[s.model, cell(s.schema_validity), cell(s.strict_json), cell(s.format_followed)]
         for s in a.models]), ""]

    parts += ["## Robustness", "", table(
        ["Model", "Malformed input", "Adversarial input"],
        [[s.model, cell(s.malformed), cell(s.adversarial)] for s in a.models]), ""]
    kinds = sorted({k for s in a.models for k in s.retention})
    if kinds:
        parts += ["Of the tagged reasoning cases a model solved, the share it still solved after "
                  "the input was disturbed:", "", table(
            ["Model", "All", *[k.replace("_", " ").capitalize() for k in kinds]],
            [[s.model, cell(s.retention_total),
              *[cell(s.retention.get(k, Rate(passed=0, total=0))) for k in kinds]]
             for s in a.models]), ""]

    parts += ["## Speed", "", table(
        ["Model", "Tokens/s (median)", "First token p50 (s)", "First token p95 (s)",
         "Full reply p50 (s)", "Full reply p95 (s)", "Failed requests", "Cut off"],
        [[s.model, num(s.speed.tokens_per_s, 1), num(s.speed.ttft_p50_s), num(s.speed.ttft_p95_s),
          num(s.speed.latency_p50_s), num(s.speed.latency_p95_s), str(s.failures),
          str(s.truncated)] for s in a.models]),
        "", "Model load time is excluded. Speed depends on the machine, so compare it only "
        "within one run.", ""]
    if m.config.repeats > 1:
        parts += ["Identical output across repeats: " + ", ".join(
            f"{s.model} {pct(s.repeat_agreement)}" for s in a.models
            if s.repeat_agreement is not None) + ".", ""]

    o = m.config.options
    parts += ["## How to reproduce", "", table(["Setting", "Value"], [
        ["Created", m.created_at],
        ["Dataset", f"{m.case_count} cases, sha256 `{m.dataset_sha256}`"],
        ["Prompts", f"{m.config.prompt_version}, sha256 `{m.prompt_sha256}`"],
        ["Generation", f"temperature {o.temperature:g}, seed {o.seed}, context {o.num_ctx}, "
                       f"max output {o.num_predict}"],
        ["Structured output", "on" if m.config.structured_output else "off"],
        ["Repeats", str(m.config.repeats)],
        ["Ollama", m.ollama_version or "unknown"],
        ["Platform", m.platform_version],
        ["Machine", ", ".join(f"{k} {v}" for k, v in m.environment.items())],
    ]), "", table(["Model", "Size", "Quantization", "Digest"], [
        [i.name, i.parameter_size or "n/a", i.quantization or "n/a", f"`{i.digest}`"]
        for i in m.models]), ""]
    return "\n".join(parts)


def csv_report(run: Run) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["model", "case_id", "repeat", "category", "subcategory", "difficulty",
                     "perturbation", "status", "passed", "score", "format_ok", "schema_valid",
                     "ttft_s", "total_s", "output_tokens", "tokens_per_s"])
    for r in sorted(run.results, key=lambda r: r.key):
        t = r.timing
        writer.writerow([
            r.model, r.case_id, r.repeat, r.category, r.subcategory, r.difficulty,
            r.perturbation or "", r.status, r.score.passed, r.score.score, r.score.format_ok,
            "" if r.score.schema_valid is None else r.score.schema_valid,
            *([t.ttft_s, t.total_s, t.output_tokens, t.tokens_per_s] if t else [""] * 4)])
    return buffer.getvalue()


def write_reports(run: Run, folder: str | Path) -> list[Path]:
    folder = Path(folder)
    analysis = analyze(run)
    files = {
        "report.md": markdown_report(run, analysis),
        "results.csv": csv_report(run),
        "summary.json": analysis.model_dump_json(indent=2) + "\n",
    }
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    return [folder / name for name in files]


def comparison_report(c: Comparison) -> str:
    parts = [f"Note: {n}" for n in c.notes]
    if parts:
        parts.append("")
    parts.append(table(
        ["Model", "Task", "Before", "After", "Change", "p", "Verdict"],
        [[x.model, x.category, cell(x.before), cell(x.after), f"{x.delta * 100:+.0f} pts",
          f"{x.p_value:.2f}", "REGRESSED" if x.regressed else "ok"] for x in c.changes]))
    for title, items in (("Newly failing", c.newly_failing), ("Newly passing", c.newly_passing)):
        if items:
            parts += ["", f"{title}:", *[f"  {model}  {case}" for model, case in items]]
    return "\n".join(parts)
