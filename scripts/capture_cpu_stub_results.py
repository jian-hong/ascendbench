#!/usr/bin/env python3
"""Capture the committed cpu-stub baseline used by README tables and charts.

Exact command (from the repository root, after ``pip install -e .``):

    python scripts/capture_cpu_stub_results.py

This script is deterministic: the cpu-stub backend uses a fixed seed and a
synthetic timing model, so the CSV numbers are independent of host CPU speed.
Hardware metadata is still recorded so readers know where the capture ran.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
ASSETS_DIR = REPO_ROOT / "docs" / "images"
CONFIG = REPO_ROOT / "configs" / "qwen-tiny.yaml"


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    work_dir = RESULTS_DIR / "cpu_stub_workdir"
    if work_dir.exists():
        shutil.rmtree(work_dir)

    cmd = [
        sys.executable,
        "-m",
        "ascendbench",
        "run",
        str(CONFIG),
        "-o",
        str(work_dir),
        "--save-outputs",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=True, capture_output=True, text=True)

    stdout_path = RESULTS_DIR / "cpu_stub_cli.stdout.txt"
    stdout_path.write_text(proc.stdout, encoding="utf-8")
    (RESULTS_DIR / "cpu_stub_cli.stderr.txt").write_text(proc.stderr, encoding="utf-8")

    shutil.copy2(work_dir / "summary.csv", RESULTS_DIR / "cpu_stub_summary.csv")
    shutil.copy2(work_dir / "raw_samples.csv", RESULTS_DIR / "cpu_stub_raw_samples.csv")
    shutil.copy2(work_dir / "run_manifest.json", RESULTS_DIR / "cpu_stub_run_manifest.json")
    shutil.copy2(work_dir / "report.md", RESULTS_DIR / "cpu_stub_report.md")
    shutil.copy2(work_dir / "completions.jsonl", RESULTS_DIR / "cpu_stub_completions.jsonl")
    shutil.copy2(work_dir / "throughput_vs_batch.png", ASSETS_DIR / "cpu_stub_throughput.png")

    meta = {
        "captured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": cmd,
        "cwd": str(REPO_ROOT),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "note": (
            "cpu-stub is a deterministic synthetic backend. Throughput and latency "
            "values come from the timing model, not from wall-clock CPU speed. "
            "No GPU or NPU was used. Not an official Huawei or vLLM benchmark."
        ),
        "artifacts": {
            "summary_csv": "benchmarks/results/cpu_stub_summary.csv",
            "raw_csv": "benchmarks/results/cpu_stub_raw_samples.csv",
            "manifest": "benchmarks/results/cpu_stub_run_manifest.json",
            "stdout": "benchmarks/results/cpu_stub_cli.stdout.txt",
            "chart": "docs/images/cpu_stub_throughput.png",
        },
    }
    (RESULTS_DIR / "cpu_stub_capture.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(proc.stdout)
    print(f"Wrote committed results under {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
