"""Metric records and statistical aggregators (tokens/s, TTFT, p50/p95 latency, peak memory)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class SampleRecord:
    """Per-request measurement captured from a timed benchmark batch."""

    batch_call_id: int
    model_id: str
    backend: str
    device_name: str
    batch_size: int
    iteration: int
    category: str
    prompt_id: str
    prompt_tokens: int
    output_tokens: int
    batch_elapsed_s: float
    ttft_ms: float
    latency_ms: float
    peak_memory_mb: float | None = None


@dataclass(frozen=True)
class SummaryRow:
    """Aggregated benchmark metrics across a batch size (overall or per prompt category)."""

    model_id: str
    backend: str
    device_name: str
    batch_size: int
    category: str
    num_requests: int
    num_batches: int
    prompt_tokens_total: int
    output_tokens_total: int
    tokens_per_sec: float
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    peak_memory_mb: float | None


def _validate_records(records: Sequence[SampleRecord]) -> None:
    if not records:
        raise ValueError("Cannot aggregate an empty sequence of SampleRecord entries.")
    for rec in records:
        if rec.batch_size < 1:
            raise ValueError(f"Invalid batch_size {rec.batch_size}: must be >= 1.")
        if rec.output_tokens < 0 or rec.prompt_tokens < 0:
            raise ValueError("Token counts must be non-negative.")
        if rec.batch_elapsed_s <= 0:
            raise ValueError(f"batch_elapsed_s must be > 0, got {rec.batch_elapsed_s}.")
        if rec.ttft_ms < 0 or rec.latency_ms < 0:
            raise ValueError("Latency and TTFT values must be non-negative.")


def records_to_dataframe(records: Sequence[SampleRecord]) -> pd.DataFrame:
    """Convert raw SampleRecord entries into a tidy pandas DataFrame."""
    _validate_records(records)
    return pd.DataFrame([asdict(r) for r in records])


def _summarize_group(df: pd.DataFrame, *, category_label: str) -> SummaryRow:
    first = df.iloc[0]
    batch_size = int(first["batch_size"])

    def _effective_batch_seconds(group: pd.DataFrame) -> float:
        elapsed = float(group["batch_elapsed_s"].iloc[0])
        share = min(1.0, len(group) / float(batch_size))
        return elapsed * share

    batch_timings = [
        _effective_batch_seconds(grp) for _, grp in df.groupby("batch_call_id", sort=False)
    ]
    total_elapsed_s = float(sum(batch_timings))
    if total_elapsed_s <= 0.0:
        raise ValueError("Aggregated batch_elapsed_s must be strictly positive.")

    output_tokens_total = int(df["output_tokens"].sum())
    prompt_tokens_total = int(df["prompt_tokens"].sum())
    tokens_per_sec = output_tokens_total / total_elapsed_s

    ttft_series = df["ttft_ms"].astype(float)
    lat_series = df["latency_ms"].astype(float)

    mem_valid = df["peak_memory_mb"].dropna()
    peak_memory_mb: float | None
    if mem_valid.empty:
        peak_memory_mb = None
    else:
        peak_memory_mb = round(float(mem_valid.max()), 2)

    return SummaryRow(
        model_id=str(first["model_id"]),
        backend=str(first["backend"]),
        device_name=str(first["device_name"]),
        batch_size=int(first["batch_size"]),
        category=category_label,
        num_requests=int(len(df)),
        num_batches=int(len(batch_timings)),
        prompt_tokens_total=prompt_tokens_total,
        output_tokens_total=output_tokens_total,
        tokens_per_sec=round(tokens_per_sec, 2),
        ttft_mean_ms=round(float(ttft_series.mean()), 2),
        ttft_p50_ms=round(float(ttft_series.quantile(0.50)), 2),
        ttft_p95_ms=round(float(ttft_series.quantile(0.95)), 2),
        latency_p50_ms=round(float(lat_series.quantile(0.50)), 2),
        latency_p95_ms=round(float(lat_series.quantile(0.95)), 2),
        peak_memory_mb=peak_memory_mb,
    )


def aggregate_records(
    records: Sequence[SampleRecord],
    *,
    include_categories: bool = True,
) -> list[SummaryRow]:
    """Compute overall ('all') and optional per-category SummaryRow entries sorted by batch."""
    df = records_to_dataframe(records)
    rows: list[SummaryRow] = []

    for _batch_size, batch_df in df.groupby("batch_size", sort=True):
        rows.append(_summarize_group(batch_df, category_label="all"))
        if include_categories:
            for category, cat_df in batch_df.groupby("category", sort=True):
                rows.append(_summarize_group(cat_df, category_label=str(category)))

    return rows


def summary_to_dataframe(rows: Sequence[SummaryRow]) -> pd.DataFrame:
    """Convert SummaryRow entries into a pandas DataFrame suitable for CSV export."""
    if not rows:
        raise ValueError("SummaryRow sequence cannot be empty.")
    return pd.DataFrame([asdict(r) for r in rows])
