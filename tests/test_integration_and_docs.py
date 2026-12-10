"""End-to-end integration tests for CLI, reporting, plotting, and repository hygiene."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

from ascendbench.cli import main
from ascendbench.config import BenchmarkConfig
from ascendbench.runner import run_benchmark

REPO_ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_cpu_stub_runner_end_to_end_generates_csv_markdown_and_png(tmp_path: Path) -> None:
    cfg = BenchmarkConfig.from_dict(
        {
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "backend": "cpu-stub",
            "batch": [1, 2, 4],
            "max_tokens": 32,
            "warmup_iters": 1,
            "repeat": 2,
            "output_dir": str(tmp_path / "run-out"),
        }
    )
    artifacts = run_benchmark(cfg)

    assert artifacts.raw_csv_path.is_file()
    assert artifacts.summary_csv_path.is_file()
    assert artifacts.markdown_path.is_file()
    assert artifacts.plot_path.is_file()
    assert artifacts.plot_path.read_bytes().startswith(PNG_MAGIC)

    summary_df = pd.read_csv(artifacts.summary_csv_path)
    overall = summary_df[summary_df["category"] == "all"].sort_values("batch_size")
    assert list(overall["batch_size"]) == [1, 2, 4]
    assert list(overall["tokens_per_sec"]) == sorted(overall["tokens_per_sec"])

    md_text = artifacts.markdown_path.read_text(encoding="utf-8")
    assert "Summary by Batch Size" in md_text
    assert "Breakdown by Prompt Category" in md_text
    assert "not an official Huawei" in md_text
    assert "\u2014" not in md_text


def test_cli_run_and_compare_workflow(tmp_path: Path) -> None:
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    cfg_path = REPO_ROOT / "configs" / "qwen-tiny.yaml"

    rc_a = main(["run", str(cfg_path), "-o", str(out_a), "--batch", "1,2,4", "--max-tokens", "24"])
    rc_b = main(["run", str(cfg_path), "-o", str(out_b), "--batch", "1,2,4", "--max-tokens", "48"])
    assert rc_a == 0
    assert rc_b == 0

    cmp_png = tmp_path / "compare" / "vs.png"
    cmp_md = tmp_path / "compare" / "vs.md"
    rc_cmp = main(
        [
            "compare",
            str(out_a / "summary.csv"),
            str(out_b / "summary.csv"),
            "-o",
            str(cmp_png),
            "--labels",
            "Stub 24 tok,Stub 48 tok",
            "--markdown",
            str(cmp_md),
        ]
    )
    assert rc_cmp == 0
    assert cmp_png.read_bytes().startswith(PNG_MAGIC)
    md_content = cmp_md.read_text(encoding="utf-8")
    assert "Stub 24 tok" in md_content
    assert "Stub 48 tok" in md_content


def test_cli_prompts_and_error_exit_codes(tmp_path: Path) -> None:
    assert main(["prompts", "--categories", "short,code"]) == 0
    assert main(["run", str(tmp_path / "does-not-exist.yaml")]) == 2


def test_python_module_version_entrypoint() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "ascendbench", "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    assert "0.1.0" in completed.stdout


def test_docs_and_configs_contain_no_em_dashes() -> None:
    doc_candidates = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "CONTRIBUTING.md",
        REPO_ROOT / "ROADMAP.md",
        REPO_ROOT / "CHANGELOG.md",
        REPO_ROOT / "CODE_OF_CONDUCT.md",
        REPO_ROOT / "SECURITY.md",
        *sorted((REPO_ROOT / "configs").rglob("*.yaml")),
        *sorted((REPO_ROOT / "docs").rglob("*.md")),
    ]
    checked = 0
    for path in doc_candidates:
        if not path.is_file():
            continue
        checked += 1
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Found forbidden em dash in {path}"
        assert "\u2013" not in text, f"Found forbidden en dash in {path}"
    assert checked >= 4


def test_roadmap_backlog_script_has_all_15_enhancement_items() -> None:
    import importlib.util

    script_path = REPO_ROOT / "scripts" / "sync_roadmap_issues.py"
    spec = importlib.util.spec_from_file_location("sync_roadmap_issues", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["sync_roadmap_issues"] = mod
    spec.loader.exec_module(mod)

    issues = mod.BACKLOG_ISSUES
    assert len(issues) == 15
    titles = {i.title for i in issues}
    assert len(titles) == 15
    for item in issues:
        assert item.labels == ("enhancement",)
        assert "\u2014" not in item.title and "\u2014" not in item.body
    assert mod.main(["--dry-run"]) == 0
