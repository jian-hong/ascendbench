"""Guard: every numeric claim in the README benchmark table matches committed results."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY = REPO_ROOT / "benchmarks" / "results" / "cpu_stub_summary.csv"


def _extract_quickstart_commands() -> list[str]:
    import importlib.util

    script = REPO_ROOT / "scripts" / "smoke_readme_quickstart.py"
    spec = importlib.util.spec_from_file_location("smoke_readme_quickstart", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.extract_quickstart_commands((REPO_ROOT / "README.md").read_text(encoding="utf-8"))


def test_readme_quickstart_fence_exists() -> None:
    commands = _extract_quickstart_commands()
    assert any("pip install -e ." in cmd or "pip install -e '.[dev]'" in cmd for cmd in commands)
    assert any("ascendbench run configs/qwen-tiny.yaml" in cmd for cmd in commands)

    import importlib.util

    script = REPO_ROOT / "scripts" / "smoke_readme_quickstart.py"
    spec = importlib.util.spec_from_file_location("smoke_readme_quickstart_meta", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.command_to_argv("ascendbench run configs/qwen-tiny.yaml") == [
        "ascendbench",
        "run",
        "configs/qwen-tiny.yaml",
    ]
    with pytest.raises(SystemExit, match="metacharacters"):
        mod.command_to_argv("ascendbench run configs/qwen-tiny.yaml; true")


def test_readme_benchmark_table_matches_committed_csv() -> None:
    assert SUMMARY.is_file(), "Run python scripts/capture_cpu_stub_results.py and commit the CSV."
    df = pd.read_csv(SUMMARY)
    overall = df[df["category"] == "all"].sort_values("batch_size")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    bench_idx = readme.find("## Benchmarks")
    assert bench_idx >= 0
    section = readme[bench_idx:]
    for _, row in overall.iterrows():
        batch = int(row["batch_size"])
        tps = f"{float(row['tokens_per_sec']):.2f}"
        ttft = f"{float(row['ttft_p50_ms']):.2f}"
        lat_p50 = f"{float(row['latency_p50_ms']):.2f}"
        lat_p95 = f"{float(row['latency_p95_ms']):.2f}"
        pattern = rf"\|\s*{batch}\s*\|\s*{re.escape(tps)}\s*\|\s*{re.escape(ttft)}\s*\|"
        assert re.search(pattern, section), (
            f"README ## Benchmarks is missing batch {batch} tokens/s={tps} ttft_p50={ttft}"
        )
        assert lat_p50 in section
        assert lat_p95 in section


def test_readme_prompt_count_matches_builtin_suite() -> None:
    from ascendbench.prompts import BUILTIN_PROMPTS

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert f"{len(BUILTIN_PROMPTS)} prompts" in readme
    assert len(BUILTIN_PROMPTS) == 16


def test_readme_test_count_and_coverage_match_inventory() -> None:
    inventory_path = REPO_ROOT / "benchmarks" / "results" / "pytest_inventory.json"
    assert inventory_path.is_file(), "Run python scripts/capture_test_inventory.py"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    collected = int(inventory["collected_tests"])
    coverage = float(inventory["coverage_percent"])
    match = re.search(r"(\d+) pytest tests", readme)
    assert match, "README must state the collected pytest test count as '<N> pytest tests'."
    assert int(match.group(1)) == collected
    cov_match = re.search(r"([0-9]+\.[0-9]+)% coverage", readme)
    assert cov_match, "README must state coverage as '<N.N>% coverage'."
    assert float(cov_match.group(1)) == coverage
