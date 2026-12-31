"""Turns raw results into per-model statistics and careful "best for" picks."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable

from pydantic import BaseModel

from .models import CATEGORIES, Result, Run

SIGNIFICANCE = 0.05


class Rate(BaseModel):
    """A pass rate with its 95% Wilson interval."""

    passed: int
    total: int

    @property
    def value(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def interval(self) -> tuple[float, float]:
        if not self.total:
            return (0.0, 0.0)
        z, n, p = 1.959964, self.total, self.value
        centre = p + z * z / (2 * n)
        spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        scale = 1 + z * z / n
        return (max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale))


class Speed(BaseModel):
    tokens_per_s: float | None
    ttft_p50_s: float | None
    ttft_p95_s: float | None
    latency_p50_s: float | None
    latency_p95_s: float | None


class ModelSummary(BaseModel):
    model: str
    categories: dict[str, Rate]
    overall: float  # mean of the category pass rates, so each task type counts equally
    mean_score: float
    schema_validity: Rate
    strict_json: Rate
    format_followed: Rate
    malformed: Rate
    adversarial: Rate
    retention: dict[str, Rate]  # of the cases passed clean, how many survive each kind of noise
    retention_total: Rate
    speed: Speed
    failures: int  # timeouts and request errors
    truncated: int
    repeat_agreement: float | None


class Pick(BaseModel):
    """The best model for one task, and the models it cannot be told apart from."""

    category: str
    model: str
    rate: Rate
    tied_with: list[str]
    p_values: dict[str, float]


class Analysis(BaseModel):
    models: list[ModelSummary]  # best overall first
    picks: list[Pick]
    fastest: str | None


def rate(results: Iterable[Result]) -> Rate:
    items = list(results)
    return Rate(passed=sum(r.score.passed for r in items), total=len(items))


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 4)


def mcnemar(a: dict[str, bool], b: dict[str, bool]) -> float:
    """Exact two-sided McNemar test on the cases both models were given."""
    shared = a.keys() & b.keys()
    only_a = sum(a[k] and not b[k] for k in shared)
    only_b = sum(b[k] and not a[k] for k in shared)
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def passes(results: Iterable[Result]) -> dict[str, bool]:
    """Pass or fail per case. With repeats, a case passes if most of its repeats did."""
    votes: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        votes[r.case_id].append(r.score.passed)
    return {case: sum(v) * 2 > len(v) for case, v in votes.items()}


def summarize_model(model: str, results: list[Result]) -> ModelSummary:
    clean = [r for r in results if r.base_id is None]
    noisy = [r for r in results if r.base_id is not None]
    present = [c for c in CATEGORIES if any(r.category == c for r in clean)]
    categories = {c: rate(r for r in clean if r.category == c) for c in present}
    with_schema = [r for r in clean if r.score.schema_valid is not None]

    clean_pass = {(r.case_id, r.repeat): r.score.passed for r in clean}
    kept: dict[str, list[Result]] = defaultdict(list)
    for r in noisy:
        if clean_pass.get((r.base_id, r.repeat)):
            kept[r.perturbation or ""].append(r)

    timings = [r.timing for r in results if r.timing]
    ttft = [t.ttft_s for t in timings if t.ttft_s is not None]
    latency = [t.total_s for t in timings]
    # One or two tokens are too few to time, so very short replies are left out.
    rates = [t.tokens_per_s for t in timings if t.tokens_per_s and t.output_tokens >= 5]

    outputs: dict[str, list[str]] = defaultdict(list)
    for r in results:
        outputs[r.case_id].append(r.output)
    repeated = [v for v in outputs.values() if len(v) > 1]

    return ModelSummary(
        model=model, categories=categories,
        overall=statistics.fmean(c.value for c in categories.values()) if categories else 0.0,
        mean_score=statistics.fmean(r.score.score for r in clean) if clean else 0.0,
        schema_validity=Rate(passed=sum(bool(r.score.schema_valid) for r in with_schema),
                             total=len(with_schema)),
        strict_json=Rate(passed=sum(r.score.format_ok for r in with_schema),
                         total=len(with_schema)),
        format_followed=Rate(passed=sum(r.score.format_ok for r in clean), total=len(clean)),
        malformed=rate(r for r in clean if r.subcategory == "malformed"),
        adversarial=rate(r for r in clean if r.subcategory == "adversarial"),
        retention={k: rate(v) for k, v in sorted(kept.items())},
        retention_total=rate(r for v in kept.values() for r in v),
        speed=Speed(
            tokens_per_s=round(statistics.median(rates), 2) if rates else None,
            ttft_p50_s=percentile(ttft, 0.5), ttft_p95_s=percentile(ttft, 0.95),
            latency_p50_s=percentile(latency, 0.5), latency_p95_s=percentile(latency, 0.95),
        ),
        failures=sum(r.status != "ok" for r in results),
        truncated=sum(r.truncated for r in results),
        repeat_agreement=(sum(len(set(v)) == 1 for v in repeated) / len(repeated)
                          if repeated else None),
    )


def analyze(run: Run) -> Analysis:
    by_model: dict[str, list[Result]] = {m.name: [] for m in run.manifest.models}
    for r in run.results:
        by_model[r.model].append(r)
    by_model = {m: rs for m, rs in by_model.items() if rs}
    summaries = [summarize_model(m, rs) for m, rs in by_model.items()]
    summaries.sort(key=lambda s: (-s.overall, -s.mean_score, s.model))

    picks = []
    for category in CATEGORIES:
        rows = {m: [r for r in rs if r.category == category and r.base_id is None]
                for m, rs in by_model.items()}
        # In an unfinished run, a model that has only seen a few cases cannot be the best.
        most = max((len(rs) for rs in rows.values()), default=0)
        rows = {m: rs for m, rs in rows.items() if rs and len(rs) == most}
        if not rows:
            continue
        best = min(rows, key=lambda m: (
            -rate(rows[m]).value, -statistics.fmean(r.score.score for r in rows[m]), m))
        p_values = {m: round(mcnemar(passes(rows[best]), passes(rs)), 4)
                    for m, rs in rows.items() if m != best}
        picks.append(Pick(
            category=category, model=best, rate=rate(rows[best]), p_values=p_values,
            tied_with=sorted(m for m, p in p_values.items() if p >= SIGNIFICANCE),
        ))
    timed = [s for s in summaries if s.speed.tokens_per_s]
    fastest = max(timed, key=lambda s: s.speed.tokens_per_s or 0).model if timed else None
    return Analysis(models=summaries, picks=picks, fastest=fastest)
