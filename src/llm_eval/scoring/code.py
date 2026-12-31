"""Runs model-written Python against test cases in a separate, restricted process.

This guards against buggy or careless model output: endless loops, runaway memory, file
writes, network calls. It is not a security boundary against a determined attacker. Run the
benchmark in a container or VM if you evaluate models you do not trust.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from ..models import CodeCheck, Score

TIMEOUT_S = 10
_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)
_HARNESS = Path(__file__).with_name("_harness.py")


def extract_code(output: str, entry_point: str) -> tuple[str, bool]:
    """Return (code, clean). `clean` means the reply was exactly one code block."""
    blocks = _FENCE.findall(output)
    if not blocks:
        return output, False
    defining = [b for b in blocks if re.search(rf"def\s+{re.escape(entry_point)}\b", b)]
    stripped = output.strip()
    clean = len(blocks) == 1 and stripped.startswith("```") and stripped.endswith("```")
    return (defining or blocks)[0], clean


def run_tests(code: str, check: CodeCheck, timeout_s: float = TIMEOUT_S) -> dict:
    # Results are tagged with a one-time token, so printed text cannot pass for a result.
    token = secrets.token_hex(16)
    payload = json.dumps({
        "token": token, "code": code, "entry_point": check.entry_point,
        "args": [args for args, _ in check.tests],
    })
    with tempfile.TemporaryDirectory(prefix="llm-eval-") as workdir:
        env = {"PATH": os.defpath, "PYTHONHASHSEED": "0", "LANG": "C.UTF-8"}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", str(_HARNESS)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=workdir, env=env, text=True, encoding="utf-8", errors="replace",
            start_new_session=os.name != "nt",
        )
        try:
            stdout, _ = process.communicate(payload, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill(process)
            return {"error": f"timed out after {timeout_s:g}s", "outcomes": []}
    for line in stdout.splitlines():
        if line.startswith(token):
            return json.loads(line[len(token):])
    return {"error": "the process ended before reporting results", "outcomes": []}


def _kill(process: subprocess.Popen) -> None:
    if os.name == "nt":
        process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.communicate()


def score_code(check: CodeCheck, output: str) -> Score:
    code, clean = extract_code(output, check.entry_point)
    report = run_tests(code, check)
    failures, passed = [], 0
    for (args, expected), outcome in zip(check.tests, report["outcomes"], strict=False):
        if "value" in outcome and _same(expected, outcome["value"]):
            passed += 1
        else:
            got = outcome.get("value", outcome.get("error"))
            failures.append({"args": args, "expected": expected, "got": got})
    total = len(check.tests)
    detail = {"tests_passed": passed, "tests_total": total, "failures": failures[:3]}
    if report.get("error"):
        detail["error"] = report["error"]
    return Score(passed=passed == total, score=round(passed / total, 4), format_ok=clean,
                 detail=detail)


def _same(expected: object, actual: object) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, float) and isinstance(actual, int | float):
        return abs(expected - actual) < 1e-6
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(map(_same, expected, actual))
    return expected == actual
