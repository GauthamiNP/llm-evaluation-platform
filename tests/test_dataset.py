import json
import re

import pytest
from conftest import DATASETS, perfect_reply

from llm_eval.dataset import DatasetError, dataset_sha256, load_cases, select_cases
from llm_eval.models import CATEGORIES, SummaryCheck
from llm_eval.perturbations import PERTURBATIONS
from llm_eval.prompting import available_versions, render
from llm_eval.scoring import score_output


def test_every_category_has_cases(cases):
    assert {c.category for c in cases} == set(CATEGORIES)


def test_reference_answers_pass_their_own_checks(cases):
    failed = {
        c.id: s.detail
        for c in cases
        if not (s := score_output(c, perfect_reply(c))).passed or s.score != 1
    }
    assert not failed


def test_useless_replies_never_pass(cases):
    cheap = [c for c in cases if c.category != "coding"]
    passed = [
        (c.id, reply)
        for c in cheap
        for reply in ("", "I don't know.")
        if score_output(c, reply).passed and c.system is None
    ]
    assert not passed


def test_summary_references_respect_the_word_limit(cases):
    for c in cases:
        if isinstance(c.check, SummaryCheck):
            assert len(c.check.reference.split()) <= c.check.max_words, c.id


def test_every_prompt_version_renders_every_case(cases):
    for version in available_versions():
        for c in cases:
            prompt = render(c, version)
            assert c.input.split("{schema}")[-1] in prompt
            assert not re.search(r"\{(schema|input|max_words)\}", prompt)


def test_variants_are_stable_and_change_the_input(cases):
    first = select_cases(cases, limit=None, perturbations=True)
    second = select_cases(cases, limit=None, perturbations=True)
    assert dataset_sha256(first) == dataset_sha256(second)
    base = {c.id: c for c in cases}
    variants = [c for c in first if c.base_id]
    assert len(variants) == len(PERTURBATIONS) * sum(c.perturb for c in cases)
    for kind in PERTURBATIONS:
        assert any(v.input != base[v.base_id].input for v in variants if v.perturbation == kind)
    for v in variants:
        numbers = re.findall(r"\d+", base[v.base_id].input)
        assert re.findall(r"\d+", v.input) == numbers, v.id


def write(tmp_path, *rows):
    (tmp_path / "reasoning.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return lambda: load_cases(tmp_path, ["reasoning"])


ROW = {
    "id": "x",
    "category": "reasoning",
    "subcategory": "s",
    "input": "q",
    "check": {"type": "answer", "expected": "1"},
}


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([ROW, ROW], "duplicate id"),
        ([{**ROW, "category": "coding"}], "wrong file"),
        ([{**ROW, "typo": 1}], "typo"),
        (
            [{**ROW, "check": {"type": "json", "schema_name": "Nope", "expected": {}}}],
            "unknown schema",
        ),
        (
            [
                {
                    **ROW,
                    "check": {
                        "type": "json",
                        "schema_name": "Person",
                        "expected": {"name": "A", "age": "4", "city": None},
                    },
                }
            ],
            "its own schema",
        ),
    ],
)
def test_bad_datasets_are_rejected(tmp_path, rows, message):
    with pytest.raises(DatasetError, match=message):
        write(tmp_path, *rows)()


def test_requirements_match_pyproject():
    listed = [
        line
        for line in (DATASETS.parent / "requirements.txt").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    project = (DATASETS.parent / "pyproject.toml").read_text()
    assert listed and all(f'"{line}"' in project for line in listed)


def test_missing_file_is_reported():
    with pytest.raises(DatasetError, match="missing dataset file"):
        load_cases(DATASETS / "nope")
