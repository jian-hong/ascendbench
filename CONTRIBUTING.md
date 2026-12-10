# Contributing to ascendbench

Thank you for your interest in contributing to `ascendbench`. This project aims to keep LLM inference benchmarking across NVIDIA CUDA (`vllm`), Ascend NPU (`vllm-ascend`), and offline CI (`cpu-stub`) clean, reproducible, and grounded strictly in public documentation.

## Ground Rules

1. **Public information only:** Every code change, configuration file, prompt, and documentation note must rely solely on public open-source documentation (such as `vllm-project/vllm`, `vllm-project/vllm-ascend`, PyTorch, and Hugging Face) and public model weights. Never submit proprietary benchmarks, customer workloads, credentials, or vendor-internal numbers.
2. **Offline CI must stay green:** Pull requests must pass on standard Ubuntu runners using the `cpu-stub` path with zero GPU, NPU, or API key requirements.
3. **Plain ASCII prose in docs:** Use standard hyphens (`-` or `--`) rather than typographic em dashes in Markdown files.
4. **Tests for behavior changes:** Add unit or integration tests under `tests/` whenever changing config validation, metric aggregation, backend adapters, or CLI commands.

## Local Development Setup

```bash
git clone https://github.com/jian-hong/ascendbench.git
cd ascendbench
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Run the linter, type checker, test suite, and offline CLI smoke run before opening a pull request:

```bash
ruff check src tests scripts
ruff format --check src tests scripts
mypy src/ascendbench
pytest -v --cov=ascendbench --cov-fail-under=80
python scripts/smoke_readme_quickstart.py
```

## Project Layout

- `src/ascendbench/config.py`: Unified `BenchmarkConfig` schema and YAML validation.
- `src/ascendbench/prompts.py`: Built-in `short`, `long`, `code`, and `multilingual` prompt suite plus JSONL loader.
- `src/ascendbench/backends/`: `InferenceBackend` protocol (`base.py`), deterministic `CpuStubBackend` (`cpu_stub.py`), and `CudaVllmBackend` / `AscendVllmBackend` (`vllm_backends.py`).
- `src/ascendbench/metrics.py`: Per-sample records and `SummaryRow` statistical aggregators (`tokens/s`, `TTFT`, `latency p50/p95`, `peak_memory_mb`).
- `src/ascendbench/report.py` and `src/ascendbench/plots.py`: CSV, GitHub-Flavored Markdown, and headless Matplotlib PNG outputs.
- `src/ascendbench/cli.py`: `ascendbench run`, `ascendbench compare`, and `ascendbench prompts`.

## Adding or Extending a Backend

1. Implement the `InferenceBackend` protocol from `src/ascendbench/backends/base.py`:
   - `name: str`
   - `device_name: str`
   - `generate_batch(prompts, *, max_tokens, temperature, seed) -> BatchExecutionResult`
   - `close() -> None`
2. Lazy-import optional hardware packages inside `__init__` or helper methods, and raise `BackendUnavailableError` with a clear `Cause` and `Fix` message when the runtime or device is absent.
3. Register the backend name in `VALID_BACKENDS` (`config.py`) and `create_backend` (`backends/__init__.py`).
4. Add mock-runtime unit tests in `tests/test_backends.py` so Ubuntu CI verifies token counting, timing extraction, and peak memory reporting without physical accelerators.

### Contract tests a new backend must pass

- `generate_batch` rejects an empty prompt list and `max_tokens < 1`.
- Returned `GenerationItem` counts are `>= 1` and `ttft_ms <= latency_ms`.
- Missing hardware raises `BackendUnavailableError` whose message includes `Cause:` and `Fix:`.
- CI stays green without importing `torch` or `vllm` at module import time (lazy import inside constructors).

Look for issues labeled [`good first issue`](https://github.com/jian-hong/ascendbench/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
and [`help wanted`](https://github.com/jian-hong/ascendbench/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22).

## Author

Maintainer: Jian Hong (Gerald) Oo. Commit with name `Jian Hong` and
`112492415+jian-hong@users.noreply.github.com`.
