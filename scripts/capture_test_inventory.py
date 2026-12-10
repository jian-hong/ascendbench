#!/usr/bin/env python3
"""Record collected pytest count and coverage percent for README claims.

python scripts/capture_test_inventory.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "benchmarks" / "results" / "pytest_inventory.json"
COV_JSON = REPO_ROOT / "benchmarks" / "results" / "coverage.json"


def main() -> int:
    collect = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    collected = 0
    blob = collect.stdout + "\n" + collect.stderr
    for line in blob.splitlines():
        stripped = line.strip()
        if stripped.startswith("collected "):
            collected = int(stripped.split()[1])
            break
        if "tests collected" in stripped:
            collected = int(stripped.split()[0])
            break
    if collected == 0:
        raise SystemExit(
            f"Could not parse collected count from:\n{collect.stdout}\n{collect.stderr}"
        )

    cov = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--cov=ascendbench",
            "--cov-report=json:" + str(COV_JSON),
            "--cov-fail-under=80",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    cov_data = json.loads(COV_JSON.read_text(encoding="utf-8"))
    percent = float(cov_data["totals"]["percent_covered"])
    payload = {
        "captured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command_collect": [sys.executable, "-m", "pytest", "--collect-only"],
        "command_coverage": [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--cov=ascendbench",
            "--cov-report=json:benchmarks/results/coverage.json",
            "--cov-fail-under=80",
        ],
        "collected_tests": collected,
        "coverage_percent": round(percent, 2),
        "collect_stdout_tail": "\n".join(collect.stdout.strip().splitlines()[-5:]),
        "pytest_stdout_tail": "\n".join(cov.stdout.strip().splitlines()[-8:]),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"collected_tests": collected, "coverage_percent": round(percent, 2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
