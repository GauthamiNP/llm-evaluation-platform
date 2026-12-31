"""Compares two runs, to catch a model, prompt or setting change that made things worse."""

from __future__ import annotations

from pydantic import BaseModel

from .analysis import Rate, mcnemar, passes, rate
from .models import CATEGORIES, Run


class Change(BaseModel):
    model: str
    category: str
    before: Rate
    after: Rate
    p_value: float
    regressed: bool

    @property
    def delta(self) -> float:
        return self.after.value - self.before.value


class Comparison(BaseModel):
    changes: list[Change]
    newly_failing: list[tuple[str, str]]
    newly_passing: list[tuple[str, str]]
    notes: list[str]

    @property
    def regressed(self) -> bool:
        return any(c.regressed for c in self.changes)


def compare_runs(before: Run, after: Run, max_drop: float = 0.05) -> Comparison:
    """Only cases and models present in both runs are compared."""
    old, new = before.manifest, after.manifest
    notes = []
    if old.dataset_sha256 != new.dataset_sha256:
        notes.append("The datasets differ. Only cases with the same id are compared.")
    if old.prompt_sha256 != new.prompt_sha256:
        notes.append(f"Prompts differ: {old.config.prompt_version} to {new.config.prompt_version}.")
    if old.config.options != new.config.options:
        notes.append("Generation options differ.")
    if old.config.structured_output != new.config.structured_output:
        notes.append("Structured output is on in only one of the runs.")
    digests = {m.name: m.digest for m in old.models}
    shared = [m.name for m in new.models if m.name in digests]
    if not shared:
        raise ValueError("the runs have no model in common")
    for m in new.models:
        if m.name in digests and digests[m.name] != m.digest:
            notes.append(f"The weights of {m.name} have changed.")

    changes, failing, passing = [], [], []
    for model in shared:
        for category in CATEGORIES:
            a, b = ([r for r in run.results
                     if r.model == model and r.category == category and r.base_id is None]
                    for run in (before, after))
            ids = {r.case_id for r in a} & {r.case_id for r in b}
            if not ids:
                continue
            a = [r for r in a if r.case_id in ids]
            b = [r for r in b if r.case_id in ids]
            was, now = passes(a), passes(b)
            failing += [(model, i) for i in sorted(ids) if was[i] and not now[i]]
            passing += [(model, i) for i in sorted(ids) if now[i] and not was[i]]
            change = Change(model=model, category=category, before=rate(a), after=rate(b),
                            p_value=round(mcnemar(was, now), 4), regressed=False)
            change.regressed = change.delta < -max_drop - 1e-9
            changes.append(change)
    if not changes:
        raise ValueError("the runs have no case in common")
    return Comparison(changes=changes, newly_failing=failing, newly_passing=passing, notes=notes)
