"""JSON extraction scoring: does it parse, does it validate, is it right?"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from ..models import JsonCheck, Score
from ..schemas import SCHEMAS
from .text import normalize

_FENCE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def _loads(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def find_json(output: str) -> tuple[dict | None, bool]:
    """Return (object, strict). `strict` means the reply was the bare object and nothing else."""
    whole = _loads(output.strip())
    if isinstance(whole, dict):
        return whole, True
    for block in _FENCE.findall(output):
        value = _loads(block.strip())
        if isinstance(value, dict):
            return value, False
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", output):
        try:
            value, _ = decoder.raw_decode(output, match.start())
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict):
            return value, False
    return None, False


def values_match(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, int | float) and isinstance(actual, int | float):
        return abs(expected - actual) < 0.005
    if isinstance(expected, str) and isinstance(actual, str):
        return normalize(expected).rstrip(".") == normalize(actual).rstrip(".")
    if isinstance(expected, list) and isinstance(actual, list):
        # Order carries no meaning in any of our list fields.
        if not all(isinstance(v, str) for v in expected + actual):
            return expected == actual
        return sorted(map(normalize, expected)) == sorted(map(normalize, actual))
    return type(expected) is type(actual) and expected == actual


def score_json(check: JsonCheck, output: str) -> Score:
    value, strict = find_json(output)
    if value is None:
        return Score(passed=False, score=0, format_ok=False, schema_valid=False,
                     detail={"error": "no JSON object in the reply"})
    errors: list[str] = []
    try:
        SCHEMAS[check.schema_name].model_validate(value)
    except ValidationError as exc:
        errors = [f"{'.'.join(map(str, e['loc'])) or 'object'}: {e['msg']}" for e in exc.errors()]
    missing = object()
    wrong = {
        field: {"expected": want, "got": value.get(field, "<missing>")}
        for field, want in check.expected.items()
        if not any(values_match(ok, value.get(field, missing))
                   for ok in (want, *check.aliases.get(field, [])))
    }
    return Score(
        passed=not errors and not wrong,
        score=round(1 - len(wrong) / len(check.expected), 4),
        format_ok=strict, schema_valid=not errors,
        detail={"schema_errors": errors, "wrong_fields": wrong},
    )
