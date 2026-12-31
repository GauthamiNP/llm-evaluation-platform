"""Loading, validating and fingerprinting the evaluation dataset."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from .models import CATEGORIES, Case, JsonCheck
from .perturbations import PERTURBATIONS, perturb
from .schemas import SCHEMAS


class DatasetError(ValueError):
    pass


def load_cases(dataset_dir: str | Path, categories: Iterable[str] = CATEGORIES) -> list[Case]:
    cases: list[Case] = []
    seen: set[str] = set()
    for category in categories:
        path = Path(dataset_dir) / f"{category}.jsonl"
        if not path.is_file():
            raise DatasetError(f"missing dataset file: {path}")
        for number, line in enumerate(path.read_text("utf-8").split("\n"), 1):
            if not line.strip():
                continue
            where = f"{path}:{number}"
            try:
                case = Case.model_validate_json(line)
            except ValidationError as exc:
                raise DatasetError(f"{where}: {exc}") from exc
            if case.category != category:
                raise DatasetError(f"{where}: category {case.category!r} is in the wrong file")
            if case.id in seen:
                raise DatasetError(f"{where}: duplicate id {case.id!r}")
            seen.add(case.id)
            if isinstance(case.check, JsonCheck):
                _check_expected(case.check, where)
            cases.append(case)
    return cases


def _check_expected(check: JsonCheck, where: str) -> None:
    schema = SCHEMAS.get(check.schema_name)
    if schema is None:
        raise DatasetError(f"{where}: unknown schema {check.schema_name!r}")
    try:
        schema.model_validate(check.expected)
    except ValidationError as exc:
        raise DatasetError(f"{where}: expected value breaks its own schema: {exc}") from exc


def select_cases(cases: list[Case], *, limit: int | None, perturbations: bool) -> list[Case]:
    """Apply the per-category limit, then add noisy variants of the tagged cases kept."""
    if limit is not None:
        counts: dict[str, int] = {}
        kept = []
        for case in cases:
            counts[case.category] = counts.get(case.category, 0) + 1
            if counts[case.category] <= limit:
                kept.append(case)
        cases = kept
    if not perturbations:
        return cases
    variants = [perturb(c, kind) for c in cases if c.perturb for kind in PERTURBATIONS]
    return cases + variants


def dataset_sha256(cases: Iterable[Case]) -> str:
    """Fingerprint of the exact cases that were run, variants included."""
    digest = hashlib.sha256()
    for case in sorted(cases, key=lambda c: c.id):
        digest.update(case.model_dump_json().encode())
        digest.update(b"\n")
    return digest.hexdigest()
