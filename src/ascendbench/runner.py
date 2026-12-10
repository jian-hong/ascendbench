"""End-to-end benchmark runner orchestrating warmup, timed sweeps, and report output."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ascendbench.backends import InferenceBackend, create_backend
from ascendbench.config import BenchmarkConfig
from ascendbench.manifest import build_run_manifest
from ascendbench.metrics import SampleRecord, SummaryRow, aggregate_records
from ascendbench.plots import plot_throughput_vs_batch
from ascendbench.prompts import PromptCase, build_batch, get_prompt_suite
from ascendbench.report import render_markdown_report, write_csv_reports


@dataclass(frozen=True)
class BenchmarkArtifacts:
    """Paths and in-memory records produced by a completed benchmark run."""

    config: BenchmarkConfig
    device_name: str
    started_at_utc: str
    records: list[SampleRecord]
    summary_rows: list[SummaryRow]
    raw_csv_path: Path
    summary_csv_path: Path
    markdown_path: Path
    plot_path: Path
    manifest_path: Path
    outputs_jsonl_path: Path | None


def run_benchmark(
    config: BenchmarkConfig,
    *,
    backend: InferenceBackend | None = None,
    save_outputs: bool = False,
) -> BenchmarkArtifacts:
    """Execute configured prompt suite across all batch sizes and write reports."""
    prompts = get_prompt_suite(config.categories, config.prompts_file)
    by_category: dict[str, list[PromptCase]] = {}
    for cat in config.categories:
        cat_cases = [p for p in prompts if p.category == cat]
        if cat_cases:
            by_category[cat] = cat_cases

    owns_backend = backend is None
    active_backend = create_backend(config) if backend is None else backend
    started_at_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    records: list[SampleRecord] = []
    completion_rows: list[dict[str, object]] = []
    batch_call_id = 0

    try:
        for batch_size in config.batch_sizes:
            warmup_batch = build_batch(prompts, batch_size, iteration=0)
            for warm_idx in range(config.warmup_iters):
                active_backend.generate_batch(
                    [p.text for p in warmup_batch],
                    max_tokens=min(16, config.max_tokens),
                    temperature=config.temperature,
                    seed=config.seed + warm_idx,
                )

            for category, cat_prompts in by_category.items():
                for rep_idx in range(config.repeat):
                    batch_call_id += 1
                    batch_cases = build_batch(cat_prompts, batch_size, iteration=rep_idx)
                    exec_result = active_backend.generate_batch(
                        [p.text for p in batch_cases],
                        max_tokens=config.max_tokens,
                        temperature=config.temperature,
                        seed=config.seed + rep_idx,
                    )
                    for case, item in zip(batch_cases, exec_result.items, strict=True):
                        records.append(
                            SampleRecord(
                                batch_call_id=batch_call_id,
                                model_id=config.model_id,
                                backend=config.backend,
                                device_name=exec_result.device_name,
                                batch_size=batch_size,
                                iteration=rep_idx,
                                category=category,
                                prompt_id=case.id,
                                prompt_tokens=item.prompt_tokens,
                                output_tokens=item.output_tokens,
                                batch_elapsed_s=exec_result.batch_elapsed_s,
                                ttft_ms=item.ttft_ms,
                                latency_ms=item.latency_ms,
                                peak_memory_mb=exec_result.peak_memory_mb,
                            )
                        )
                        if save_outputs:
                            completion_rows.append(
                                {
                                    "prompt_id": case.id,
                                    "category": category,
                                    "iteration": rep_idx,
                                    "batch_size": batch_size,
                                    "output_text": item.output_text,
                                    "output_tokens": item.output_tokens,
                                }
                            )
        device_name = active_backend.device_name
    finally:
        if owns_backend:
            active_backend.close()

    summary_rows = aggregate_records(records, include_categories=True)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_csv_path, summary_csv_path = write_csv_reports(records, summary_rows, out_dir)
    plot_path = plot_throughput_vs_batch(summary_rows, out_dir / "throughput_vs_batch.png")

    manifest = build_run_manifest(
        config,
        prompts,
        device_name=device_name,
        generated_at_utc=started_at_utc,
    )
    manifest_path = manifest.write(out_dir / "run_manifest.json")

    outputs_jsonl_path: Path | None = None
    if save_outputs:
        outputs_jsonl_path = out_dir / "completions.jsonl"
        with outputs_jsonl_path.open("w", encoding="utf-8") as handle:
            for row in completion_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    markdown_text = render_markdown_report(
        config,
        summary_rows,
        device_name=device_name,
        started_at_utc=started_at_utc,
        plot_filename=plot_path.name,
        prompt_suite_sha256=manifest.prompt_suite_sha256,
    )
    markdown_path = out_dir / "report.md"
    markdown_path.write_text(markdown_text, encoding="utf-8")

    return BenchmarkArtifacts(
        config=config,
        device_name=device_name,
        started_at_utc=started_at_utc,
        records=records,
        summary_rows=summary_rows,
        raw_csv_path=raw_csv_path,
        summary_csv_path=summary_csv_path,
        markdown_path=markdown_path,
        plot_path=plot_path,
        manifest_path=manifest_path,
        outputs_jsonl_path=outputs_jsonl_path,
    )
