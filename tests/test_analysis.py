import pytest
from conftest import FakeOllama

from llm_eval import cli
from llm_eval.analysis import Rate, analyze, mcnemar, percentile
from llm_eval.regression import compare_runs
from llm_eval.runner import load_run, run_benchmark


def test_wilson_interval():
    low, high = Rate(passed=8, total=10).interval
    assert (round(low, 3), round(high, 3)) == (0.490, 0.943)
    assert Rate(passed=0, total=0).interval == (0, 0)
    assert Rate(passed=5, total=5).interval[1] == pytest.approx(1)


def test_mcnemar():
    a = {str(i): True for i in range(10)}
    assert mcnemar(a, a) == 1
    assert mcnemar(a, {**a, **{str(i): False for i in range(6)}}) == pytest.approx(0.03125)
    assert mcnemar(a, {**a, **{str(i): False for i in range(5)}}) == pytest.approx(0.0625)


def test_percentile():
    assert percentile([4, 1, 3, 2], 0.5) == 2.5
    assert percentile([], 0.5) is None
    assert percentile([7], 0.95) == 7


@pytest.fixture
def two_runs(config, tmp_path):
    config = config.model_copy(update={"categories": ["reasoning"], "perturbations": False})
    good = FakeOllama(lambda m, p: "ANSWER: 27" if "muffins" in p else "ANSWER: 36")
    bad = FakeOllama(lambda m, p: "ANSWER: 27" if "muffins" in p else "ANSWER: 1")
    return [run_benchmark(config, s.client(), tmp_path / n) for n, s in (("x", good), ("y", bad))]


def test_regression_is_found(two_runs):
    before, after = map(load_run, two_runs)
    worse = compare_runs(before, after)
    assert worse.regressed and worse.newly_failing == [
        ("a:1b", "reason-002"),
        ("b:1b", "reason-002"),
    ]
    better = compare_runs(after, before)
    assert not better.regressed and len(better.newly_passing) == 2
    assert not compare_runs(before, after, max_drop=0.5).regressed


def test_a_half_tested_model_is_never_the_best(two_runs):
    run = load_run(two_runs[0])
    partial = [r for r in run.results if r.model == "b:1b" or r.case_id == "reason-001"]
    failing = [
        r.model_copy(update={"score": r.score.model_copy(update={"passed": False})})
        if r.model == "b:1b"
        else r
        for r in partial
    ]
    picks = analyze(run.model_copy(update={"results": failing})).picks
    assert [p.model for p in picks] == ["b:1b"]


def test_cli_exit_codes(two_runs, capsys, tmp_path):
    before, after = map(str, two_runs)
    assert cli.main(["compare", before, after]) == 3
    assert "REGRESSED" in capsys.readouterr().out
    assert cli.main(["compare", before, before]) == 0
    assert cli.main(["report", before, "--stdout"]) == 0
    assert cli.main(["report", str(tmp_path / "nope")]) == 1
    assert "error:" in capsys.readouterr().err
