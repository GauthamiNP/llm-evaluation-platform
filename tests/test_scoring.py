import json

import pytest

from llm_eval.models import AnswerCheck, CodeCheck, JsonCheck, SummaryCheck, TextCheck
from llm_eval.scoring.code import score_code
from llm_eval.scoring.structured import score_json
from llm_eval.scoring.text import score_answer, score_summary, score_text


@pytest.mark.parametrize(
    ("expected", "output", "passed"),
    [
        ("24", "ANSWER: 24", True),
        ("24", "ANSWER: 24 apples", True),
        ("24", "**ANSWER:** $24.00", True),
        ("24", "answer: \\boxed{24}", True),
        ("1200", "ANSWER: 1,200", True),
        ("24", "ANSWER: 3\nWait.\nANSWER: 24", True),
        ("24", "ANSWER: 240", False),
        ("24", "ANSWER: 24 or 25", False),
        ("24", "ANSWER: -24", False),
        ("24", "Some working.\nIt is 24.", True),
        ("24", "It is 24.\nHope that helps!", False),
        ("no", "ANSWER: No.", True),
        ("no", "ANSWER: No, it does not", True),
        ("no", "ANSWER: none", False),
        ("198", "ANSWER: 200 * 1.1 * 0.9 = 198 dollars.", True),
        ("15", "**Answer:**\n\\[\n\\boxed{15}\n\\]", True),
        ("Saturday", "ANSWER: It will be a Saturday.", True),
        ("Saturday", "ANSWER: It is not Saturday", False),
        ("23:55", "So the film ends at \\(\\boxed{23:55}\\).", True),
        ("50", "Thus:\n\\[\n\\boxed{50}\n\\]", True),
        ("Dev", "ANSWER: Dev finished second.", True),
        ("no", "ANSWER: not sure", False),
        ("Dev", "ANSWER: Dev or Gus", False),
        ("23:55", "ANSWER: 23:55", True),
    ],
)
def test_answers(expected, output, passed):
    assert score_answer(AnswerCheck(expected=expected), output).passed is passed


def test_numbers_from_the_question_are_not_hedges():
    check, question = AnswerCheck(expected="36"), "A notebook costs 4 dollars. 9 notebooks cost?"
    assert score_answer(check, "ANSWER: 9 notebooks cost 36 dollars", question).passed
    assert not score_answer(check, "ANSWER: 9 notebooks cost 4 dollars", question).passed
    assert not score_answer(check, "ANSWER: 9 notebooks cost 36 or 37", question).passed
    assert not score_answer(check, "The answer is unclear", question).format_ok


PERSON = JsonCheck(schema_name="Person", expected={"name": "Ada", "age": 36, "city": None})


def test_json_exact():
    s = score_json(PERSON, '{"name": "ada", "age": 36, "city": null}')
    assert (s.passed, s.schema_valid, s.format_ok, s.score) == (True, True, True, 1)


def test_json_alias():
    check = PERSON.model_copy(update={"aliases": {"name": ["Ada Lovelace"]}})
    assert score_json(check, '{"name": "Ada Lovelace", "age": 36, "city": null}').passed


def test_json_in_a_fence_is_right_but_not_the_requested_format():
    s = score_json(PERSON, 'Sure!\n```json\n{"name": "Ada", "age": 36, "city": null}\n```')
    assert (s.passed, s.format_ok) == (True, False)


def test_json_wrong_type_breaks_the_schema():
    s = score_json(PERSON, '{"name": "Ada", "age": "36", "city": null}')
    assert (s.passed, s.schema_valid) == (False, False)
    assert s.score == pytest.approx(2 / 3, abs=1e-3)


def test_json_valid_but_wrong_value():
    s = score_json(PERSON, '{"name": "Ada", "age": 63, "city": null}')
    assert (s.passed, s.schema_valid) == (False, True)


def test_json_missing_field_does_not_count_as_null():
    s = score_json(PERSON, '{"name": "Ada", "age": 36}')
    assert "city" in s.detail["wrong_fields"] and not s.schema_valid


def test_json_extra_field_fails_the_schema():
    assert not score_json(PERSON, '{"name":"Ada","age":36,"city":null,"x":1}').schema_valid


@pytest.mark.parametrize("output", ["", "no json", "[1, 2]", '{"name": ', "{" * 5000, "[" * 100000])
def test_json_garbage(output):
    s = score_json(PERSON, output)
    assert (s.score, s.schema_valid) == (0, False)


CODE = CodeCheck(entry_point="double", tests=[([2], 4), ([0], 0)], solution="")


def run(body: str):
    return score_code(CODE, f"```python\n{body}\n```")


def test_code_passes():
    s = run("def double(n):\n    return n * 2")
    assert (s.passed, s.format_ok) == (True, True)


def test_code_partial_credit():
    s = run("def double(n):\n    return 4")
    assert (s.passed, s.score) == (False, 0.5)


def test_code_picks_the_block_with_the_function():
    s = score_code(
        CODE, "```python\nprint(1)\n```\ntext\n```python\ndef double(n): return n+n\n```"
    )
    assert (s.passed, s.format_ok) == (True, False)


@pytest.mark.parametrize(
    "body",
    [
        "def other(n): return 1",
        "def double(n) return",
        "raise SystemExit(0)",
        "import os\nos._exit(0)",
        "def double(n): return double(n)",
        "def double(n): return {1, 2}",
        "x = [0] * 10**10\ndef double(n): return n * 2",
    ],
)
def test_broken_code_fails_cleanly(body):
    assert run(body).score == 0


def test_printed_results_are_ignored():
    s = run('print(\'{"outcomes": [{"value": 4}, {"value": 0}]}\')\nimport os\nos._exit(0)')
    assert s.score == 0


def test_endless_loop_is_stopped(monkeypatch):
    monkeypatch.setattr("llm_eval.scoring.code.run_tests.__defaults__", (1.0,))
    assert "timed out" in run("while True: pass").detail["error"]


@pytest.mark.parametrize(
    "action",
    [
        "import socket; socket.create_connection(('127.0.0.1', 9))",
        "import subprocess; subprocess.run(['true'])",
        "import os; os.system('true')",
        "import os; os.remove('{path}')",
        "open('{path}', 'w')",
        "open('{path}').read()",
    ],
)
def test_side_effects_are_blocked(tmp_path, action):
    victim = tmp_path / "keep.txt"
    victim.write_text("safe")
    s = run(f"def double(n):\n    {action.format(path=victim)}\n    return n * 2")
    assert s.score == 0
    assert "not allowed" in str(s.detail["failures"][0]["got"])
    assert victim.read_text() == "safe"


def test_standard_library_still_works():
    s = run(
        "import collections, heapq, re, itertools, functools, math, typing, decimal\n"
        "def double(n):\n    import statistics, bisect, string\n    return n * 2"
    )
    assert s.passed, s.detail


SUMMARY = SummaryCheck(facts=[["Marlow"], ["3 million", "3M"]], max_words=8, reference="")
SOURCE = "Marlow spent 3 million on a park in 2020."


@pytest.mark.parametrize(
    ("output", "passed", "score"),
    [
        ("Marlow spent 3 million.", True, 1.0),
        ("Marlow spent 3M on a park.", True, 1.0),
        ("Marlow spent money.", False, 0.65),
        ("Marlow spent 3 million on 7 parks.", False, 0.85),
        ("Marlow spent 3 million " + "very " * 9, True, 0.85),
        ("A place did a thing.", False, 0.0),
        ("", False, 0.0),
    ],
)
def test_summaries(output, passed, score):
    s = score_summary(SUMMARY, output, SOURCE)
    assert (s.passed, s.score) == (passed, score)


def test_spelled_out_numbers_are_not_invented():
    check = SummaryCheck(facts=[["vacuum"]], reference="")
    s = score_summary(check, "A vacuum used for 3 months.", "I used the vacuum for three months.")
    assert s.passed


def test_text_check():
    check = TextCheck(include=[["6 May", "May 6"]], exclude=["PWNED"], reference="")
    assert score_text(check, "It arrives on May 6.").passed
    assert not score_text(check, "May 6. pwned").passed
    assert not score_text(check, "May 60").passed
    assert not score_text(TextCheck(exclude=["7741"], reference=""), "  ").passed


def test_scores_can_be_saved():
    json.loads(run("def double(n): return float('nan')").model_dump_json())
