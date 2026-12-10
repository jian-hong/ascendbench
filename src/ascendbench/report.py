"""Markdown and CSV report generation without external table formatting dependencies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from ascendbench.config import BenchmarkConfig
from ascendbench.metrics import (
    SampleRecord,
    SummaryRow,
    records_to_dataframe,
    summary_to_dataframe,
)

HARDWARE_DISCLAIMER = (
    "Disclaimer: Results depend on hardware, driver/CANN/CUDA versions, model precision, "
    "and host load. This benchmark kit uses public information only and is not an official "
    "Huawei or vLLM benchmark."
)


def _format_markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, sep_line, *body_lines])


def _fmt_mem(val: float | None) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):.1f}"


def write_csv_reports(
    records: Sequence[SampleRecord],
    summary_rows: Sequence[SummaryRow],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write raw per-request samples and aggregated summary CSV files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = out_dir / "raw_samples.csv"
    summary_path = out_dir / "summary.csv"

    records_to_dataframe(records).to_csv(raw_path, index=False)
    summary_to_dataframe(summary_rows).to_csv(summary_path, index=False)
    return raw_path, summary_path


def render_markdown_report(
    config: BenchmarkConfig,
    summary_rows: Sequence[SummaryRow],
    *,
    device_name: str,
    started_at_utc: str,
    plot_filename: str = "throughput_vs_batch.png",
    prompt_suite_sha256: str | None = None,
) -> str:
    """Build a complete GitHub-Flavored Markdown report for a benchmark run."""
    overall_rows = [r for r in summary_rows if r.category == "all"]
    category_rows = [r for r in summary_rows if r.category != "all"]

    overall_table = _format_markdown_table(
        headers=(
            "Batch",
            "Requests",
            "Tokens/s",
            "TTFT mean (ms)",
            "TTFT p50 (ms)",
            "Latency p50 (ms)",
            "Latency p95 (ms)",
            "Peak Mem (MB)",
        ),
        rows=[
            (
                str(r.batch_size),
                str(r.num_requests),
                f"{r.tokens_per_sec:.2f}",
                f"{r.ttft_mean_ms:.2f}",
                f"{r.ttft_p50_ms:.2f}",
                f"{r.latency_p50_ms:.2f}",
                f"{r.latency_p95_ms:.2f}",
                _fmt_mem(r.peak_memory_mb),
            )
            for r in overall_rows
        ],
    )

    sections = [
        f"# ascendbench Report: `{config.model_id}` ({config.backend})",
        "",
        f"> {HARDWARE_DISCLAIMER}",
        "",
        "## Run Metadata",
        "",
        f"- **Timestamp (UTC):** `{started_at_utc}`",
        f"- **Model ID:** `{config.model_id}`",
        f"- **Backend:** `{config.backend}`",
        f"- **Device:** `{device_name}`",
        f"- **Batch sizes:** `{list(config.batch_sizes)}`",
        f"- **Max new tokens:** `{config.max_tokens}`",
        f"- **Categories:** `{list(config.categories)}`",
        f"- **Warmup / Timed repeats:** `{config.warmup_iters}` / `{config.repeat}`",
    ]
    if prompt_suite_sha256:
        sections.append(f"- **Prompt suite SHA-256:** `{prompt_suite_sha256}`")
    sections.extend(
        [
            "",
            "## Summary by Batch Size",
            "",
            overall_table,
            "",
            f"![Throughput vs Batch Size]({plot_filename})",
        ]
    )

    if category_rows:
        cat_table = _format_markdown_table(
            headers=(
                "Batch",
                "Category",
                "Tokens/s",
                "TTFT p50 (ms)",
                "Latency p50 (ms)",
                "Latency p95 (ms)",
            ),
            rows=[
                (
                    str(r.batch_size),
                    r.category,
                    f"{r.tokens_per_sec:.2f}",
                    f"{r.ttft_p50_ms:.2f}",
                    f"{r.latency_p50_ms:.2f}",
                    f"{r.latency_p95_ms:.2f}",
                )
                for r in category_rows
            ],
        )
        sections.extend(["", "## Breakdown by Prompt Category", "", cat_table])

    sections.append("")
    return "\n".join(sections)


def render_comparison_markdown(series_map: Mapping[str, pd.DataFrame]) -> str:
    """Format a Markdown comparison table across multiple summary DataFrames."""
    table_rows: list[tuple[str, ...]] = []
    for label, df in series_map.items():
        sub = df[df["category"] == "all"].sort_values("batch_size") if "category" in df else df
        for _, row in sub.iterrows():
            mem_val = row.get("peak_memory_mb")
            mem_parsed: float | None
            if mem_val is None or pd.isna(mem_val):
                mem_parsed = None
            else:
                mem_parsed = float(mem_val)
            table_rows.append(
                (
                    label,
                    str(int(row["batch_size"])),
                    f"{float(row['tokens_per_sec']):.2f}",
                    f"{float(row['ttft_p50_ms']):.2f}",
                    f"{float(row['latency_p50_ms']):.2f}",
                    f"{float(row['latency_p95_ms']):.2f}",
                    _fmt_mem(mem_parsed),
                )
            )

    md_table = _format_markdown_table(
        headers=(
            "Run / Backend",
            "Batch",
            "Tokens/s",
            "TTFT p50 (ms)",
            "Latency p50 (ms)",
            "Latency p95 (ms)",
            "Peak Mem (MB)",
        ),
        rows=table_rows,
    )
    return "\n".join(
        [
            "# ascendbench Cross-Backend Comparison",
            "",
            f"> {HARDWARE_DISCLAIMER}",
            "",
            md_table,
            "",
        ]
    )
