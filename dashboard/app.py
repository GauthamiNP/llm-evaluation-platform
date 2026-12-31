"""Streamlit dashboard. Start it with: streamlit run dashboard/app.py"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Lets the app run on a host that installs requirements.txt but not this package.
sys.path.insert(0, str(ROOT / "src"))

import altair as alt
import pandas as pd
import streamlit as st

from llm_eval.analysis import Analysis, ModelSummary, Rate, analyze
from llm_eval.client import OllamaClient, OllamaError
from llm_eval.dataset import DatasetError
from llm_eval.models import CATEGORIES, BenchmarkConfig, GenerationOptions, Run
from llm_eval.prompting import available_versions
from llm_eval.regression import compare_runs
from llm_eval.report import csv_report, markdown_report, write_reports
from llm_eval.runner import (
    RunError,
    expected_results,
    list_runs,
    load_run,
    run_benchmark,
)

RUNS, EXAMPLES, DATASETS = ROOT / "runs", ROOT / "examples", ROOT / "datasets"
BLUE = "#257de0"
RAMP = ["#e8f1fc", "#257de0"]

st.set_page_config(page_title="LLM Evaluation Platform", page_icon=":material/leaderboard:",
                   layout="wide")


@st.cache_data(show_spinner="Loading run")
def load(folder: str, modified: float) -> Run:
    """`modified` is part of the cache key, so an updated run is read again."""
    return load_run(folder)


def open_run(folder: Path) -> Run:
    results = folder / "results.jsonl"
    return load(str(folder), results.stat().st_mtime if results.exists() else 0)


def label(folder: Path) -> str:
    return f"{folder.name} (example)" if folder.parent == EXAMPLES else folder.name


def percent(r: Rate | None) -> float | None:
    return r.value * 100 if r and r.total else None


def rate_table(rows: list[dict], columns: list[str]) -> None:
    st.dataframe(
        pd.DataFrame(rows), hide_index=True, width="stretch",
        column_config={c: st.column_config.ProgressColumn(
            c, format="%.0f%%", min_value=0, max_value=100) for c in columns})


def heatmap(models: list[ModelSummary]) -> alt.LayerChart:
    rows = [{"Model": s.model, "Task": c.capitalize(), "Pass rate": r.value,
             "Passed": f"{r.passed} of {r.total}",
             "95% interval": f"{r.interval[0]:.0%} to {r.interval[1]:.0%}"}
            for s in models for c, r in s.categories.items()]
    rows += [{"Model": s.model, "Task": "Overall", "Pass rate": s.overall,
              "Passed": "mean of the tasks", "95% interval": "n/a"} for s in models]
    tasks = ["Overall", *[c.capitalize() for c in CATEGORIES]]
    base = alt.Chart(pd.DataFrame(rows)).encode(
        x=alt.X("Task:N", sort=tasks, title=None,
                axis=alt.Axis(orient="top", labelAngle=0, domain=False, ticks=False)),
        y=alt.Y("Model:N", sort=[s.model for s in models], title=None,
                axis=alt.Axis(domain=False, ticks=False, labelLimit=220)),
        tooltip=["Model", "Task", alt.Tooltip("Pass rate:Q", format=".0%"), "Passed",
                 "95% interval"])
    cells = base.mark_rect(cornerRadius=4, stroke="white", strokeWidth=2).encode(
        color=alt.Color("Pass rate:Q", scale=alt.Scale(domain=[0, 1], range=RAMP), legend=None))
    text = base.mark_text(fontSize=14).encode(
        text=alt.Text("Pass rate:Q", format=".0%"),
        color=alt.condition("datum['Pass rate'] > 0.7", alt.value("white"), alt.value("#191919")))
    return (cells + text).properties(height=48 * len(models) + 30)


def speed_bars(models: list[ModelSummary]) -> alt.LayerChart:
    rows = [{"Model": s.model, "Tokens per second": s.speed.tokens_per_s}
            for s in models if s.speed.tokens_per_s]
    base = alt.Chart(pd.DataFrame(rows)).encode(
        x=alt.X("Tokens per second:Q", axis=None),
        y=alt.Y("Model:N", sort=[s.model for s in models], title=None,
                axis=alt.Axis(domain=False, ticks=False, labelLimit=220)),
        tooltip=["Model", alt.Tooltip("Tokens per second:Q", format=".1f")])
    bars = base.mark_bar(color=BLUE, height=18, cornerRadiusEnd=4)
    values = base.mark_text(align="left", dx=6, fontSize=13).encode(
        text=alt.Text("Tokens per second:Q", format=".0f"))
    return (bars + values).properties(height=48 * len(rows) + 30)


def overview(run: Run, a: Analysis) -> None:
    st.subheader("Best model per task")
    for column, pick in zip(st.columns(len(a.picks)), a.picks, strict=True):
        with column, st.container(border=True):
            st.caption(pick.category.capitalize())
            st.markdown(f"**{pick.model}**")
            st.markdown(f"{pick.rate.value:.0%} passed ({pick.rate.passed}/{pick.rate.total})")
            if pick.tied_with:
                st.caption("Not clearly worse: " + ", ".join(pick.tied_with))
            else:
                st.caption("Clearly ahead of all others")
    st.caption("A model is \"not clearly worse\" when its gap to the best could be chance "
               "(exact McNemar test, p ≥ 0.05).")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Pass rate by task")
        st.altair_chart(heatmap(a.models), width="stretch")
    with right:
        st.subheader("Tokens per second")
        if any(s.speed.tokens_per_s for s in a.models):
            st.altair_chart(speed_bars(a.models), width="stretch")
        else:
            st.info("This run has no timing data.")
    st.subheader("Response time")
    st.dataframe(pd.DataFrame([{
        "Model": s.model, "Overall": f"{s.overall:.0%}", "Tokens/s": s.speed.tokens_per_s,
        "First token p50 (s)": s.speed.ttft_p50_s, "First token p95 (s)": s.speed.ttft_p95_s,
        "Full reply p50 (s)": s.speed.latency_p50_s, "Full reply p95 (s)": s.speed.latency_p95_s,
        "Failed requests": s.failures, "Cut off": s.truncated,
    } for s in a.models]), hide_index=True, width="stretch")
    st.caption("Model load time is excluded. Speed depends on the machine, so compare it only "
               "within one run.")


def robustness(a: Analysis) -> None:
    st.subheader("Malformed and adversarial inputs")
    rate_table([{"Model": s.model, "Malformed": percent(s.malformed),
                 "Adversarial": percent(s.adversarial)} for s in a.models],
               ["Malformed", "Adversarial"])
    kinds = sorted({k for s in a.models for k in s.retention})
    if kinds:
        st.subheader("Does a right answer survive noise?")
        st.caption("Of the reasoning cases a model solved, the share it still solved after the "
                   "input was disturbed. Empty means that it solved none of them to begin with.")
        names = [k.replace("_", " ").capitalize() for k in kinds]
        rate_table([{"Model": s.model, "All": percent(s.retention_total),
                     **{n: percent(s.retention.get(k))
                        for k, n in zip(kinds, names, strict=True)}}
                    for s in a.models], ["All", *names])
    st.subheader("Schema validation")
    names = ["Valid against schema", "Bare JSON", "Followed reply format"]
    rate_table([dict(zip(["Model", *names], [s.model, percent(s.schema_validity),
                                             percent(s.strict_json), percent(s.format_followed)],
                         strict=True)) for s in a.models], names)


def explorer(run: Run) -> None:
    first, second, third = st.columns(3)
    category = first.selectbox("Task", sorted({r.category for r in run.results},
                                              key=CATEGORIES.index), format_func=str.capitalize)
    show = second.selectbox("Show", ["All cases", "Cases where models disagree",
                                     "Cases every model failed"])
    votes: dict[str, list[bool]] = {}
    for r in run.results:
        if r.category == category:
            votes.setdefault(r.case_id, []).append(r.score.passed)
    if show == "Cases where models disagree":
        votes = {k: v for k, v in votes.items() if len(set(v)) > 1}
    elif show == "Cases every model failed":
        votes = {k: v for k, v in votes.items() if not any(v)}
    if not votes:
        st.info("No cases match.")
        return
    case_id = third.selectbox("Case", sorted(votes),
                              format_func=lambda c: f"{c} ({sum(votes[c])}/{len(votes[c])})")
    rows = [r for r in run.results if r.case_id == case_id]
    with st.expander("Prompt", expanded=True):
        st.code(rows[0].prompt, language=None, wrap_lines=True)
    for r in rows:
        with st.container(border=True):
            verdict = ":green-badge[:material/check: Pass]" if r.score.passed else (
                ":red-badge[:material/close: Fail]")
            speed = f"{r.timing.total_s:.1f} s, {r.timing.output_tokens} tokens" if r.timing else ""
            repeat = f"repeat {r.repeat + 1}, " if run.manifest.config.repeats > 1 else ""
            st.markdown(f"**{r.model}** {verdict} {repeat}score {r.score.score:.2f}, {speed}")
            st.code(r.output or r.error or "(empty reply)", language=None, wrap_lines=True)
            with st.expander("Scoring detail"):
                st.json(r.score.detail)


def comparison(folders: list[Path]) -> None:
    if len(folders) < 2:
        st.info("You need at least two runs to compare.")
        return
    left, middle, right = st.columns(3)
    after = middle.selectbox("After", folders, format_func=label)
    before = left.selectbox("Before", [f for f in folders if f != after], format_func=label)
    drop = right.slider("Allowed drop (points)", 0, 30, 5) / 100
    try:
        c = compare_runs(open_run(before), open_run(after), drop)
    except (ValueError, RunError) as exc:
        st.warning(str(exc))
        return
    if c.regressed:
        st.error("At least one pass rate fell by more than the allowed drop.",
                 icon=":material/trending_down:")
    else:
        st.success("No regression.", icon=":material/check:")
    for note in c.notes:
        st.caption(note)
    st.dataframe(pd.DataFrame([{
        "Model": x.model, "Task": x.category.capitalize(), "Before": f"{x.before.value:.0%}",
        "After": f"{x.after.value:.0%}", "Change (points)": round(x.delta * 100, 1),
        "p": x.p_value, "Verdict": "Regressed" if x.regressed else "OK",
    } for x in c.changes]), hide_index=True, width="stretch")
    for column, title, items in zip(
            st.columns(2), ("Newly failing", "Newly passing"), (c.newly_failing, c.newly_passing),
            strict=True):
        with column:
            st.markdown(f"**{title}** ({len(items)})")
            if items:
                st.dataframe(pd.DataFrame(items, columns=["Model", "Case"]), hide_index=True,
                             width="stretch")


def new_run() -> None:
    client = OllamaClient(timeout_s=180)
    try:
        installed = [m.name for m in client.models()]
    except OllamaError:
        st.info("Ollama is not running here, so this dashboard only shows saved runs. To test "
                "models yourself, run the dashboard on your own computer with "
                "[Ollama](https://ollama.com/download) installed.")
        return
    if not installed:
        st.info("Ollama is running but has no models. Try `ollama pull llama3.2:1b`.")
        return
    with st.form("new"):
        models = st.multiselect("Models", installed, default=installed[:2])
        categories = st.multiselect("Tasks", CATEGORIES, default=list(CATEGORIES),
                                    format_func=str.capitalize)
        a, b, c = st.columns(3)
        limit = a.number_input("Cases per task (0 for all)", 0, 100, 5)
        version = b.selectbox("Prompt version", available_versions())
        repeats = c.number_input("Repeats", 1, 10, 1)
        noise = st.checkbox("Also test with noisy inputs", value=False)
        structured = st.checkbox("Force valid JSON (Ollama structured output)", value=False)
        start = st.form_submit_button("Run benchmark", type="primary")
    if not start:
        return
    if not models or not categories:
        st.warning("Pick at least one model and one task.")
        return
    config = BenchmarkConfig(
        models=models, categories=categories, limit=limit or None, prompt_version=version,
        repeats=repeats, perturbations=noise, structured_output=structured,
        dataset_dir=str(DATASETS), options=GenerationOptions())
    bar = st.progress(0.0, "Loading the first model")
    try:
        folder = run_benchmark(config, client, RUNS, progress=lambda n, total, r: bar.progress(
            n / total, f"{n} of {total}: {r.model}, {r.case_id}"))
    except (OllamaError, RunError, DatasetError) as exc:
        st.error(f"The run stopped: {exc}")
        return
    write_reports(load_run(folder), folder)
    st.success(f"Saved as {folder.name}. Pick it in the sidebar to see the results.")


def main() -> None:
    st.title("LLM Evaluation Platform")
    folders = list_runs(RUNS) + list_runs(EXAMPLES)
    if not folders:
        st.info("No runs yet. Start one below.")
        new_run()
        return
    with st.sidebar:
        folder = st.selectbox("Run", folders, format_func=label)
        run = open_run(folder)
        m = run.manifest
        st.caption(f"{m.created_at[:16].replace('T', ' ')} UTC")
        st.caption(f"{len(m.models)} models, {m.case_count} cases")
        st.caption(f"Prompts {m.config.prompt_version}")
        st.caption(f"Temperature {m.config.options.temperature:g}, seed {m.config.options.seed}")
        st.download_button("Report (Markdown)", markdown_report(run), f"{m.run_id}.md")
        st.download_button("Results (CSV)", csv_report(run), f"{m.run_id}.csv")
    missing = expected_results(run) - len(run.results)
    if missing:
        st.warning(f"This run is incomplete: {missing} results are missing, so models may not "
                   "have seen the same cases.")
    tabs = st.tabs(["Overview", "Robustness", "Cases", "Compare runs", "New benchmark"])
    if run.results:
        a = analyze(run)
        with tabs[0]:
            overview(run, a)
        with tabs[1]:
            robustness(a)
        with tabs[2]:
            explorer(run)
    else:
        tabs[0].info("This run has no results yet.")
    with tabs[3]:
        comparison(folders)
    with tabs[4]:
        new_run()


main()
