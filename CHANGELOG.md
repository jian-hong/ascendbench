# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-10

### Added

- Unified YAML runner for `cpu-stub`, `cuda-vllm`, and `ascend-vllm` with public Hugging Face model IDs.
- Built-in public prompt suite covering `short`, `long`, `code`, and `multilingual` categories.
- Metrics: output `tokens/s`, TTFT mean/p50/p95, latency p50/p95, and peak memory when the runtime exposes it.
- Markdown, CSV, run-manifest (`run_manifest.json`), and Matplotlib report artifacts.
- `ascendbench compare` for side-by-side summary CSV files, with prompt-hash mismatch warnings.
- `ascendbench check-accuracy` for greedy-decode agreement on saved `completions.jsonl` dumps.
- Public model zoo YAML under `configs/zoo/`.
- Offline GitHub Actions CI (ruff, mypy, pytest coverage gate, README quickstart smoke).

[0.1.0]: https://github.com/jian-hong/ascendbench/releases/tag/v0.1.0
