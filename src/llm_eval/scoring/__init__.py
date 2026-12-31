"""Deterministic scoring: the same output always gets the same score."""

from __future__ import annotations

from ..models import AnswerCheck, Case, CodeCheck, JsonCheck, Score, SummaryCheck, TextCheck
from .code import score_code
from .structured import score_json
from .text import score_answer, score_summary, score_text

__all__ = ["score_output"]


def score_output(case: Case, output: str) -> Score:
    match case.check:
        case AnswerCheck():
            return score_answer(case.check, output, question=case.input)
        case CodeCheck():
            return score_code(case.check, output)
        case JsonCheck():
            return score_json(case.check, output)
        case SummaryCheck():
            return score_summary(case.check, output, source=case.input)
        case TextCheck():
            return score_text(case.check, output)
