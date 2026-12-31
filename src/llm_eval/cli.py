"""Command line entry point: `llm-eval`."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml
from pydantic import ValidationError

from .analysis import analyze
from .client import OllamaClient, OllamaError
from .dataset import DatasetError, load_cases, select_cases
from .models import CATEGORIES, BenchmarkConfig, Result
from .prompting import available_versions
from .regression import compare_runs
from .report import comparison_report, markdown_report, write_reports
from .runner import RunError, load_run, rescore, run_benchmark, save_run


def load_config(path: str, args: argparse.Namespace) -> BenchmarkConfig:
    data = yaml.safe_load(Path(path).read_text("utf-8")) or {}
    for name in ("models", "categories", "prompt_version", "repeats", "limit",
                 "structured_output", "perturbations"):
        value = getattr(args, name, None)
        if value is not None:
            data[name] = value
    return BenchmarkConfig.model_validate(data)


def show_progress(done: int, total: int, result: Result) -> None:
    mark = "pass" if result.score.passed else ("FAIL" if result.status == "ok" else result.status)
    seconds = f"{result.timing.total_s:6.1f}s" if result.timing else "      -"
    print(f"[{done:>4}/{total}] {result.model:<22} {result.case_id:<28} {mark:<8}{seconds}",
          flush=True)


def cmd_models(args: argparse.Namespace) -> int:
    models = OllamaClient(args.host).models()
    if not models:
        print("No models installed. Try: ollama pull llama3.2:1b")
    for m in models:
        size = f"{(m.size_bytes or 0) / 1e9:.1f} GB"
        print(f"{m.name:<28} {m.parameter_size or '?':>8} {m.quantization or '?':>8} {size:>8}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    cases = load_cases(args.dataset)
    counts = Counter(c.category for c in cases)
    for category in CATEGORIES:
        print(f"{category:<16}{counts[category]:>4}")
    variants = len(select_cases(cases, limit=None, perturbations=True)) - len(cases)
    print(f"{'noisy variants':<16}{variants:>4}\nDataset is valid.")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if args.resume:
        config = load_run(Path(args.runs_dir) / args.resume).manifest.config
    else:
        config = load_config(args.config, args)
    client = OllamaClient(args.host, timeout_s=config.timeout_s)
    try:
        folder = run_benchmark(config, client, args.runs_dir, resume=args.resume,
                               progress=None if args.quiet else show_progress)
    except (KeyboardInterrupt, OllamaError) as exc:
        print(f"\nStopped: {exc or 'interrupted'}. Finished results are saved. Continue with:\n"
              f"  llm-eval run --resume <run id from {args.runs_dir}/>", file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
    run = load_run(folder)
    write_reports(run, folder)
    print()
    for pick in analyze(run).picks:
        ties = f"  (not clearly worse: {', '.join(pick.tied_with)})" if pick.tied_with else ""
        print(f"{pick.category:<16}{pick.model:<22}{pick.rate.value:>5.0%}{ties}")
    print(f"\nReport: {folder / 'report.md'}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    run = load_run(args.run)
    if args.stdout:
        print(markdown_report(run))
    else:
        for path in write_reports(run, args.run):
            print(path)
    return 0


def cmd_rescore(args: argparse.Namespace) -> int:
    before = load_run(args.run)
    after = rescore(before, args.dataset)
    save_run(after, args.run)
    write_reports(after, args.run)
    changed = [(a, b) for a, b in zip(before.results, after.results, strict=True)
               if a.score.passed != b.score.passed]
    for a, b in changed:
        print(f"{a.model:<22} {a.case_id:<28} {'pass' if b.score.passed else 'FAIL'}")
    print(f"{len(changed)} of {len(after.results)} verdicts changed.")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    result = compare_runs(load_run(args.before), load_run(args.after), args.max_drop)
    print(comparison_report(result))
    return 3 if result.regressed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-eval", description=__doc__)
    parser.add_argument("--host", help="Ollama address (default: OLLAMA_HOST or localhost:11434)")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("models", help="list installed models").set_defaults(handler=cmd_models)

    p = commands.add_parser("validate", help="check the dataset")
    p.add_argument("--dataset", default="datasets")
    p.set_defaults(handler=cmd_validate)

    p = commands.add_parser("run", help="run a benchmark")
    p.add_argument("--config", default="config/benchmark.yaml")
    p.add_argument("--models", nargs="+")
    p.add_argument("--categories", nargs="+", choices=CATEGORIES)
    p.add_argument("--prompt-version", choices=available_versions())
    p.add_argument("--repeats", type=int)
    p.add_argument("--limit", type=int, help="use only the first N cases of each category")
    p.add_argument("--structured-output", action=argparse.BooleanOptionalAction)
    p.add_argument("--perturbations", action=argparse.BooleanOptionalAction)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--resume", metavar="RUN_ID", help="continue a stopped run with its own config")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(handler=cmd_run)

    p = commands.add_parser("report", help="rebuild the report files of a run")
    p.add_argument("run", metavar="RUN_FOLDER")
    p.add_argument("--stdout", action="store_true", help="print the Markdown instead")
    p.set_defaults(handler=cmd_report)

    p = commands.add_parser("rescore", help="score saved replies again, without calling a model")
    p.add_argument("run", metavar="RUN_FOLDER")
    p.add_argument("--dataset", default="datasets")
    p.set_defaults(handler=cmd_rescore)

    p = commands.add_parser("compare", help="compare two runs; exits with 3 on a regression")
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--max-drop", type=float, default=0.05,
                   help="largest allowed fall in pass rate, as a fraction (default 0.05)")
    p.set_defaults(handler=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (RunError, DatasetError, OllamaError, ValidationError, ValueError, OSError,
            yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
