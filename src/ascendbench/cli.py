"""Command-line interface for ascendbench."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ascendbench._version import __version__
from ascendbench.accuracy import AccuracyError, compare_completions, load_completions
from ascendbench.backends import BackendUnavailableError
from ascendbench.backends.cpu_stub import estimate_tokens
from ascendbench.config import VALID_BACKENDS, ConfigError, load_config
from ascendbench.manifest import RunManifest, compare_manifests
from ascendbench.plots import plot_backend_comparison
from ascendbench.prompts import get_prompt_suite
from ascendbench.report import render_comparison_markdown
from ascendbench.runner import run_benchmark


def _parse_batch_arg(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ConfigError("Invalid --batch flag: provide comma-separated positive integers.")
    out: list[int] = []
    for item in parts:
        try:
            val = int(item)
        except ValueError as exc:
            raise ConfigError(f"Invalid batch integer {item!r} in --batch.") from exc
        if val < 1:
            raise ConfigError(f"Batch size must be >= 1, got {val}.")
        out.append(val)
    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ascendbench",
        description=(
            "Public-info LLM inference benchmark kit comparing vLLM on CUDA, "
            "Ascend (vLLM-Ascend), and offline CPU stub."
        ),
    )
    parser.add_argument("--version", action="version", version=f"ascendbench {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Run benchmark from a YAML configuration file.")
    run_p.add_argument("config", help="Path to YAML runner config (e.g. configs/qwen-tiny.yaml).")
    run_p.add_argument("-o", "--output-dir", help="Override output directory for reports/plots.")
    run_p.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        help="Override backend in YAML config.",
    )
    run_p.add_argument(
        "--batch",
        help="Override batch sizes as comma-separated ints (e.g. '1,2,4,8').",
    )
    run_p.add_argument("--max-tokens", type=int, help="Override max_tokens per request.")
    run_p.add_argument(
        "--save-outputs",
        action="store_true",
        help="Write completions.jsonl for later greedy-decode agreement checks.",
    )

    cmp_p = subparsers.add_parser(
        "compare",
        help="Plot throughput and TTFT comparison from two or more summary.csv files.",
    )
    cmp_p.add_argument("csv_files", nargs="+", help="Paths to summary.csv files.")
    cmp_p.add_argument(
        "-o",
        "--output",
        default="outputs/comparison.png",
        help="Output PNG path for comparison chart.",
    )
    cmp_p.add_argument(
        "--labels",
        help="Comma-separated legend labels matching csv_files order.",
    )
    cmp_p.add_argument(
        "--markdown",
        help="Optional path to write a Markdown comparison table.",
    )
    cmp_p.add_argument("--title", help="Optional custom plot title.")

    acc_p = subparsers.add_parser(
        "check-accuracy",
        help="Compare greedy-decode completions.jsonl dumps from two runs.",
    )
    acc_p.add_argument("left", help="Path to the first completions.jsonl file.")
    acc_p.add_argument("right", help="Path to the second completions.jsonl file.")

    pr_p = subparsers.add_parser("prompts", help="Inspect the built-in public prompt suite.")
    pr_p.add_argument(
        "--categories",
        help="Optional comma-separated category filter (short,long,code,multilingual).",
    )

    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    batch_override = _parse_batch_arg(args.batch) if args.batch is not None else None
    cfg = cfg.with_overrides(
        backend=args.backend,
        batch_sizes=batch_override,
        max_tokens=args.max_tokens,
        output_dir=args.output_dir,
    )
    artifacts = run_benchmark(cfg, save_outputs=bool(args.save_outputs))

    print(f"Model:   {cfg.model_id}")
    print(f"Backend: {cfg.backend} ({artifacts.device_name})")
    print("-" * 74)
    print(
        f"{'Batch':>5}  {'Tok/s':>10}  {'TTFT p50':>10}  "
        f"{'Lat p50':>10}  {'Lat p95':>10}  {'Peak MB':>10}"
    )
    print("-" * 74)
    for row in artifacts.summary_rows:
        if row.category != "all":
            continue
        mem_str = f"{row.peak_memory_mb:.1f}" if row.peak_memory_mb is not None else "N/A"
        print(
            f"{row.batch_size:>5}  {row.tokens_per_sec:>10.2f}  {row.ttft_p50_ms:>9.2f}ms  "
            f"{row.latency_p50_ms:>9.2f}ms  {row.latency_p95_ms:>9.2f}ms  {mem_str:>10}"
        )
    print("-" * 74)
    print(f"Markdown report: {artifacts.markdown_path}")
    print(f"Summary CSV:     {artifacts.summary_csv_path}")
    print(f"Raw samples CSV: {artifacts.raw_csv_path}")
    print(f"Throughput plot: {artifacts.plot_path}")
    print(f"Run manifest:    {artifacts.manifest_path}")
    if artifacts.outputs_jsonl_path is not None:
        print(f"Completions:     {artifacts.outputs_jsonl_path}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    csv_paths = [Path(p) for p in args.csv_files]
    for p in csv_paths:
        if not p.is_file():
            raise ConfigError(f"Summary CSV file not found: {p}")

    if args.labels:
        labels = [lbl.strip() for lbl in args.labels.split(",") if lbl.strip()]
        if len(labels) != len(csv_paths):
            raise ConfigError(
                f"Received {len(labels)} --labels for {len(csv_paths)} CSV files; "
                "counts must match."
            )
    else:
        labels = [p.parent.name or p.stem for p in csv_paths]

    series_map: dict[str, pd.DataFrame] = {}
    for label, path in zip(labels, csv_paths, strict=True):
        series_map[label] = pd.read_csv(path)

    left_manifest = csv_paths[0].with_name("run_manifest.json")
    for extra in csv_paths[1:]:
        extra_manifest = extra.with_name("run_manifest.json")
        if left_manifest.is_file() and extra_manifest.is_file():
            notes = compare_manifests(
                RunManifest.load(left_manifest),
                RunManifest.load(extra_manifest),
            )
            for note in notes:
                print(f"Compare warning: {note}", file=sys.stderr)

    plot_path = plot_backend_comparison(series_map, args.output, title=args.title)
    print(f"Comparison plot: {plot_path}")

    if args.markdown:
        md_path = Path(args.markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_comparison_markdown(series_map), encoding="utf-8")
        print(f"Comparison Markdown: {md_path}")
    return 0


def _cmd_check_accuracy(args: argparse.Namespace) -> int:
    left_path = Path(args.left)
    right_path = Path(args.right)
    report = compare_completions(
        load_completions(left_path),
        load_completions(right_path),
        left_path=str(left_path),
        right_path=str(right_path),
    )
    print(f"Paired prompts:        {report.paired_prompts}")
    print(f"Exact match rate:      {report.exact_match_rate:.4f}")
    print(f"Mean prefix chars:     {report.mean_prefix_match_chars:.2f}")
    print(f"Mean sequence ratio:   {report.mean_sequence_ratio:.4f}")
    return 0


def _cmd_prompts(args: argparse.Namespace) -> int:
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    cases = get_prompt_suite(categories=cats)
    print(f"{'ID':<10} {'Category':<14} {'Lang':<6} {'~Tokens':>8}")
    print("-" * 42)
    for case in cases:
        print(
            f"{case.id:<10} {case.category:<14} {case.language:<6} {estimate_tokens(case.text):>8}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "compare":
            return _cmd_compare(args)
        if args.command == "prompts":
            return _cmd_prompts(args)
        if args.command == "check-accuracy":
            return _cmd_check_accuracy(args)
        parser.error(f"Unknown command: {args.command}")
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except AccuracyError as exc:
        print(f"Accuracy check error: {exc}", file=sys.stderr)
        return 2
    except BackendUnavailableError as exc:
        print(f"Backend unavailable: {exc}", file=sys.stderr)
        return 3
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
