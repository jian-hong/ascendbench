"""Headless matplotlib charts for single-run scaling and multi-backend comparisons."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ascendbench.metrics import SummaryRow, summary_to_dataframe

_PALETTE = ("#1f6feb", "#d97706", "#059669", "#dc2626", "#7c3aed")


def plot_throughput_vs_batch(
    summary_rows: Sequence[SummaryRow],
    output_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Render a two-panel PNG showing throughput (tokens/s) and latency (ms) vs batch size."""
    df = summary_to_dataframe(summary_rows)
    overall = df[df["category"] == "all"].sort_values("batch_size")
    if overall.empty:
        overall = (
            df.groupby("batch_size", as_index=False)
            .agg(
                {
                    "model_id": "first",
                    "backend": "first",
                    "device_name": "first",
                    "tokens_per_sec": "mean",
                    "ttft_p50_ms": "mean",
                    "latency_p50_ms": "mean",
                    "latency_p95_ms": "mean",
                }
            )
            .sort_values("batch_size")
        )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    batches = [int(b) for b in overall["batch_size"].tolist()]
    x_pos = list(range(len(batches)))
    tps = [float(v) for v in overall["tokens_per_sec"].tolist()]
    ttft_p50 = [float(v) for v in overall["ttft_p50_ms"].tolist()]
    lat_p50 = [float(v) for v in overall["latency_p50_ms"].tolist()]
    lat_p95 = [float(v) for v in overall["latency_p95_ms"].tolist()]

    model_id = str(overall["model_id"].iloc[0])
    backend = str(overall["backend"].iloc[0])
    device = str(overall["device_name"].iloc[0])

    fig = Figure(figsize=(11.0, 4.8), dpi=160)
    FigureCanvasAgg(fig)
    ax_tps, ax_lat = fig.subplots(1, 2)

    ax_tps.plot(
        x_pos,
        tps,
        marker="o",
        linewidth=2.2,
        markersize=7,
        color=_PALETTE[0],
        label="Output throughput (tokens/s)",
    )
    ax_tps.fill_between(x_pos, tps, color=_PALETTE[0], alpha=0.10)
    for x, y in zip(x_pos, tps, strict=True):
        ax_tps.annotate(
            f"{y:.1f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_tps.set_xticks(x_pos, [str(b) for b in batches])
    ax_tps.set_xlabel("Batch size")
    ax_tps.set_ylabel("Throughput (tokens/s)")
    ax_tps.set_title("Throughput vs Batch Size", fontsize=11, fontweight="bold")
    ax_tps.set_ylim(bottom=0.0, top=max(tps) * 1.22 if max(tps) > 0 else 1.0)
    ax_tps.grid(True, linestyle="--", alpha=0.35)
    ax_tps.legend(loc="lower right", frameon=True, fontsize=8.5)

    ax_lat.plot(
        x_pos,
        lat_p95,
        marker="s",
        linewidth=2.0,
        color=_PALETTE[3],
        label="Latency p95 (ms)",
    )
    ax_lat.plot(
        x_pos,
        lat_p50,
        marker="o",
        linewidth=2.0,
        color=_PALETTE[1],
        label="Latency p50 (ms)",
    )
    ax_lat.plot(
        x_pos,
        ttft_p50,
        marker="^",
        linewidth=1.8,
        linestyle="--",
        color=_PALETTE[2],
        label="TTFT p50 (ms)",
    )
    ax_lat.set_xticks(x_pos, [str(b) for b in batches])
    ax_lat.set_xlabel("Batch size")
    ax_lat.set_ylabel("Time (ms)")
    ax_lat.set_title("Latency and TTFT vs Batch Size", fontsize=11, fontweight="bold")
    ax_lat.set_ylim(bottom=0.0, top=max(lat_p95) * 1.18 if max(lat_p95) > 0 else 1.0)
    ax_lat.grid(True, linestyle="--", alpha=0.35)
    ax_lat.legend(loc="upper left", frameon=True, fontsize=8.5)

    heading = title or f"ascendbench: {model_id} | {backend} ({device})"
    fig.suptitle(heading, fontsize=12, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.01,
        "Hardware-dependent results (public info only; not an official Huawei or vLLM benchmark).",
        ha="center",
        fontsize=8,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.93))
    fig.savefig(out_path, format="png")
    return out_path


def plot_backend_comparison(
    series_map: Mapping[str, pd.DataFrame],
    output_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Render a multi-backend throughput and p95 latency comparison chart from summary CSVs."""
    if not series_map:
        raise ValueError("series_map cannot be empty.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_batches_set: set[int] = set()
    cleaned: dict[str, pd.DataFrame] = {}
    model_name = ""

    for label, raw_df in series_map.items():
        sub = raw_df[raw_df["category"] == "all"].copy() if "category" in raw_df else raw_df.copy()
        if sub.empty:
            raise ValueError(f"Summary DataFrame for {label!r} contains no 'all' summary rows.")
        sub = sub.sort_values("batch_size")
        cleaned[label] = sub
        all_batches_set.update(int(b) for b in sub["batch_size"].tolist())
        if not model_name and "model_id" in sub:
            model_name = str(sub["model_id"].iloc[0])

    sorted_batches = sorted(all_batches_set)
    batch_to_x = {b: idx for idx, b in enumerate(sorted_batches)}

    fig = Figure(figsize=(11.4, 5.0), dpi=160)
    FigureCanvasAgg(fig)
    ax_tps, ax_ttft = fig.subplots(1, 2)

    max_tps = 1.0
    max_ttft = 1.0

    for idx, (label, sub) in enumerate(cleaned.items()):
        color = _PALETTE[idx % len(_PALETTE)]
        xs = [batch_to_x[int(b)] for b in sub["batch_size"].tolist()]
        tps_vals = [float(v) for v in sub["tokens_per_sec"].tolist()]
        ttft_vals = [float(v) for v in sub["ttft_p50_ms"].tolist()]
        max_tps = max(max_tps, max(tps_vals))
        max_ttft = max(max_ttft, max(ttft_vals))

        ax_tps.plot(
            xs,
            tps_vals,
            marker="o",
            linewidth=2.3,
            markersize=7,
            color=color,
            label=label,
        )
        for x, y in zip(xs, tps_vals, strict=True):
            ax_tps.annotate(
                f"{y:.0f}" if y >= 100 else f"{y:.1f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8,
                color=color,
                fontweight="bold",
            )

        ax_ttft.plot(
            xs,
            ttft_vals,
            marker="s",
            linewidth=2.1,
            markersize=6.5,
            color=color,
            label=f"{label} (TTFT p50)",
        )

    ax_tps.set_xticks(range(len(sorted_batches)), [str(b) for b in sorted_batches])
    ax_tps.set_xlabel("Batch size")
    ax_tps.set_ylabel("Output throughput (tokens/s)")
    ax_tps.set_title("Throughput Scaling vs Batch Size", fontsize=11, fontweight="bold")
    ax_tps.set_ylim(bottom=0.0, top=max_tps * 1.22)
    ax_tps.grid(True, linestyle="--", alpha=0.35)
    ax_tps.legend(loc="upper left", frameon=True, fontsize=8.5)

    ax_ttft.set_xticks(range(len(sorted_batches)), [str(b) for b in sorted_batches])
    ax_ttft.set_xlabel("Batch size")
    ax_ttft.set_ylabel("TTFT p50 (ms)")
    ax_ttft.set_title("Time-to-First-Token (p50) vs Batch Size", fontsize=11, fontweight="bold")
    ax_ttft.set_ylim(bottom=0.0, top=max_ttft * 1.25)
    ax_ttft.grid(True, linestyle="--", alpha=0.35)
    ax_ttft.legend(loc="upper left", frameon=True, fontsize=8.5)

    heading = title or f"ascendbench Demo: {model_name} Across Backends"
    fig.suptitle(heading, fontsize=12, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.01,
        "Disclaimer: Results depend on hardware, runtime versions, and prompt mix; "
        "not an official Huawei benchmark.",
        ha="center",
        fontsize=8,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.93))
    fig.savefig(out_path, format="png")
    return out_path
