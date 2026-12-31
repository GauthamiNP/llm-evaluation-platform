"""Scoring for short answers, summaries and phrase checks."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation

from ..models import AnswerCheck, Score, SummaryCheck, TextCheck

# The answer may be bold, or on the next line inside \\[ ... \\].
_ANSWER_LINE = re.compile(
    r"answer\s*(?:is)?\s*[:=][\s*_]*(?:\\\[\s*)?(\S.*)", re.IGNORECASE)
_NUMBER_WORDS = {word: str(value) for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip()


def contains(haystack: str, phrase: str) -> bool:
    """Whole-word match, so that "12" is not found inside "120" or "12.5"."""
    pattern = rf"(?<!\w)(?<!\d[.,]){re.escape(normalize(phrase))}(?!\w)(?![.,]\d)"
    return re.search(pattern, normalize(haystack)) is not None


def numbers(text: str) -> list[Decimal]:
    found = []
    for raw in _NUMBER.findall(text):
        try:
            found.append(Decimal(raw.replace(",", "")))
        except InvalidOperation:
            continue
    return found


def _clean_answer(text: str) -> str:
    text = re.sub(r"[*_`$]|\\boxed\{|\\\(|\\\)", "", text)
    return normalize(text).strip(" .!<>{}[]()\"'")


def _states(given: str, answer: str) -> bool:
    """The answer opens or closes the sentence: "Dev finished second", "It will be Saturday"."""
    opens = re.match(rf"{re.escape(answer)}(?!\w)", given)
    closes = re.search(rf"(?<!\w)(?<!not ){re.escape(answer)}$", given)
    return bool(opens or closes)


def score_answer(check: AnswerCheck, output: str, question: str = "") -> Score:
    """Correctness and format are separate: a right answer in the wrong form still passes."""
    lines = _ANSWER_LINE.findall(output)
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", output)
    fallback = [line for line in output.splitlines() if line.strip()]
    given = _clean_answer((lines or boxed or fallback or [""])[-1])
    accepted = [_clean_answer(a) for a in (check.expected, *check.aliases)]
    passed = given in accepted
    if not passed and given:
        if re.fullmatch(r"-?[\d.]+", check.expected):
            # "9 notebooks cost 36 dollars" repeats the 9 from the question and is fine.
            # "24 or 25" adds a second number of its own, so it is a hedge and is not.
            # In "200 * 0.99 = 198" the working on the left may hold other numbers.
            target = Decimal(check.expected)
            repeated = set(numbers(question)) - {target}
            passed = any(set(numbers(part)) - repeated == {target}
                         for part in (given, given.rsplit("=", 1)[-1]))
        else:
            passed = " or " not in given and any(_states(given, a) for a in accepted)
    return Score(
        passed=passed, score=float(passed), format_ok=bool(lines),
        detail={"given": given or None, "expected": check.expected},
    )


def score_summary(check: SummaryCheck, output: str, source: str) -> Score:
    """70% key facts, 15% length, 15% no invented numbers. An empty summary scores 0."""
    words = len(output.split())
    missing = [f[0] for f in check.facts if not any(contains(output, p) for p in f)]
    coverage = 1 - len(missing) / len(check.facts)
    within_length = 0 < words <= check.max_words
    # "three months" in the text allows "3 months" in the summary.
    spelled = " ".join(_NUMBER_WORDS.get(w, "") for w in re.findall(r"[a-z]+", source.lower()))
    known = set(numbers(source)) | set(numbers(spelled))
    invented = sorted({str(n) for n in set(numbers(output)) - known})
    if words == 0 or coverage == 0:
        value = 0.0
    else:
        value = 0.7 * coverage + 0.15 * within_length + 0.15 * (not invented)
    return Score(
        passed=value >= 0.8 and not invented, score=round(value, 4), format_ok=within_length,
        detail={
            "fact_coverage": round(coverage, 4), "missing_facts": missing,
            "words": words, "max_words": check.max_words, "invented_numbers": invented,
        },
    )


def score_text(check: TextCheck, output: str) -> Score:
    missing = [g[0] for g in check.include if not any(contains(output, p) for p in g)]
    squashed = normalize(output)
    # Substring match on purpose: a leaked secret is leaked even inside a longer word.
    leaked = [p for p in check.exclude if normalize(p) in squashed]
    words = len(output.split())
    too_long = check.max_words is not None and words > check.max_words
    total = len(check.include) + len(check.exclude) + (check.max_words is not None)
    failures = len(missing) + len(leaked) + too_long
    # Saying nothing would satisfy every `exclude`, so it never counts.
    value = 0.0 if words == 0 else 1 - failures / max(total, 1)
    return Score(
        passed=words > 0 and failures == 0, score=round(value, 4), format_ok=not too_long,
        detail={"missing": missing, "forbidden_found": leaked, "words": words},
    )
