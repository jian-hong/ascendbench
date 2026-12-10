# ascendbench

Public-info LLM inference benchmark kit comparing vLLM on CUDA and Ascend (vLLM-Ascend) with the same prompts and metrics.

![cpu-stub quickstart](docs/images/quickstart.gif)

[![CI](https://github.com/jian-hong/ascendbench/actions/workflows/ci.yml/badge.svg)](https://github.com/jian-hong/ascendbench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

Author: Jian Hong (Gerald) Oo

> Results depend on hardware, drivers, and runtime versions. This kit uses public docs and public Hugging Face weights only. It is not an official Huawei or vLLM benchmark.

## Why

Serving the same LLM on NVIDIA GPUs and Ascend NPUs usually means two scripts, two prompt files, and two definitions of tokens per second. Cross-backend comparisons then mix tokenizer differences with hardware differences. `ascendbench` runs one YAML config and one public prompt suite through `cuda-vllm`, `ascend-vllm`, or an offline `cpu-stub`, and writes the same CSV, Markdown, and PNG artifacts every time.

## 60-second quickstart

```bash
python3 -m pip install -e .
ascendbench run configs/qwen-tiny.yaml
```

The default config uses `backend: cpu-stub`. No GPU, NPU, Hugging Face token, or API key is required. Re-run the same YAML on CUDA or Ascend by passing `--backend cuda-vllm` or `--backend ascend-vllm` after installing those extras.

## Features

- Unified runner: public `model_id`, backend, batch list, `max_tokens`, warmup, repeats
- Metrics: output tokens/s, TTFT mean/p50/p95, latency p50/p95, peak memory when the runtime exposes it
- Public prompt suite: 16 prompts in `short`, `long`, `code`, and `multilingual` (zh, es, fr, ja)
- Reports: `summary.csv`, `raw_samples.csv`, `report.md`, `run_manifest.json` (SHA-256 prompt lock), PNG charts
- `ascendbench compare` for side-by-side CSVs, with lockfile mismatch warnings
- `ascendbench check-accuracy` for greedy-decode agreement on saved completions
- Model zoo YAML under `configs/zoo/` for small public instruction models
- Offline CI path: ruff, mypy, pytest coverage gate, README smoke

## Architecture

```mermaid
flowchart LR
  YAML["YAML config"] --> CLI["ascendbench CLI"]
  Prompts["Public prompt suite"] --> Runner
  CLI --> Runner["Runner"]
  Runner --> Stub["cpu-stub"]
  Runner --> CUDA["cuda-vllm"]
  Runner --> Ascend["ascend-vllm"]
  Stub --> Metrics["Metrics aggregator"]
  CUDA --> Metrics
  Ascend --> Metrics
  Metrics --> CSV["CSV + Markdown"]
  Metrics --> PNG["Matplotlib PNG"]
  Metrics --> Lock["run_manifest.json"]
```

## Benchmarks

Committed `cpu-stub` baseline for `Qwen/Qwen2.5-0.5B-Instruct`, `max_tokens=64`, batches `1,2,4,8`, captured on 2026-12-10.

Reproduce:

```bash
python scripts/capture_cpu_stub_results.py
```

Raw files: [`benchmarks/results/cpu_stub_summary.csv`](benchmarks/results/cpu_stub_summary.csv), [`cpu_stub_cli.stdout.txt`](benchmarks/results/cpu_stub_cli.stdout.txt), [`cpu_stub_capture.json`](benchmarks/results/cpu_stub_capture.json), [`cpu_stub_run_manifest.json`](benchmarks/results/cpu_stub_run_manifest.json).

`cpu-stub` is a deterministic synthetic timing model. These numbers do not measure host CPU speed, CUDA, or Ascend. This repository has no GPU/NPU, so no CUDA or Ascend scores are claimed.

| Batch | Tokens/s | TTFT p50 (ms) | Latency p50 (ms) | Latency p95 (ms) | Requests |
| --- | --- | --- | --- | --- | --- |
| 1 | 54.70 | 21.48 | 1169.97 | 1192.58 | 8 |
| 2 | 89.56 | 27.67 | 1408.37 | 1456.15 | 16 |
| 4 | 135.40 | 40.15 | 1855.41 | 1923.03 | 32 |
| 8 | 180.51 | 64.47 | 2753.62 | 2910.66 | 64 |

![cpu-stub throughput vs batch](docs/images/cpu_stub_throughput.png)

Hardware backends locally (not in CI):

```bash
pip install -e ".[cuda]"
CUDA_VISIBLE_DEVICES=0 ascendbench run configs/qwen-tiny-cuda.yaml -o outputs/cuda-run
```

```bash
# Public vllm-ascend + CANN environment. See https://github.com/vllm-project/vllm-ascend
ASCEND_RT_VISIBLE_DEVICES=0 ascendbench run configs/qwen-tiny-ascend.yaml -o outputs/ascend-run
```

Test inventory (from `python scripts/capture_test_inventory.py`): 48 pytest tests, 87.15% coverage. CI fails below 80% coverage.

## Comparison

| Tool | What it measures | Offline CI | CUDA and Ascend in one config |
| --- | --- | --- | --- |
| **ascendbench** | Static batch sweeps, TTFT, latency percentiles, optional greedy agreement | Yes (`cpu-stub`) | Yes (public vLLM + vLLM-Ascend adapters) |
| [vLLM `bench_serving`](https://docs.vllm.ai/en/latest/contributing/profiling_and_benchmarking.html) | OpenAI-compatible serving QPS, TTFT, ITL | Needs a live vLLM server | CUDA first; Ascend via vLLM-Ascend separately |
| [NVIDIA GenAI-Perf](https://github.com/triton-inference-server/perf_analyzer) | Triton / NIM / OpenAI endpoint load | Needs a server | NVIDIA-focused |
| Hugging Face `generate` | Single-process model.generate latency | Possible on CPU, slow | No Ascend serving path in this kit yet ([#5](https://github.com/jian-hong/ascendbench/issues/5)) |

Honest gaps: ascendbench does not yet sweep continuous-batching arrival rates, measure board power, or publish a live GPU report from this repository.

## Roadmap

See [`ROADMAP.md`](ROADMAP.md) and open [`enhancement` issues](https://github.com/jian-hong/ascendbench/issues?q=is%3Aissue+is%3Aopen+label%3Aenhancement).

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and the [`Code of Conduct`](CODE_OF_CONDUCT.md). Small tasks are marked [`good first issue`](https://github.com/jian-hong/ascendbench/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) and [`help wanted`](https://github.com/jian-hong/ascendbench/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22). Security reports: [`SECURITY.md`](SECURITY.md).

## License

[MIT](LICENSE). Maintainer: Jian Hong (Gerald) Oo.
