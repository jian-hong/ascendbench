# ascendbench

[![CI](https://github.com/jian-hong/ascendbench/actions/workflows/ci.yml/badge.svg)](https://github.com/jian-hong/ascendbench/actions/workflows/ci.yml)

A public-info LLM inference benchmark kit comparing vLLM on CUDA and Ascend (vLLM-Ascend) with the same prompts and metrics.

> **Disclaimer:** Benchmark results depend on hardware, driver/CANN/CUDA versions, model precision, prompt lengths, and host load. `ascendbench` is built strictly from public open-source documentation and public Hugging Face model weights; it contains no customer or Huawei-internal material and is **not** an official Huawei or vLLM benchmark.

## Overview

Evaluating LLM serving across heterogeneous accelerators often suffers from mismatched prompt sets, inconsistent token accounting, or scripts that cannot be tested offline in CI. `ascendbench` provides a single YAML runner config and prompt suite across three backends:

- `cuda-vllm`: NVIDIA GPUs running upstream [`vllm`](https://github.com/vllm-project/vllm) (`torch.cuda` peak memory and event synchronization).
- `ascend-vllm`: Ascend NPUs running [`vllm-ascend`](https://github.com/vllm-project/vllm-ascend) + `torch-npu` (`torch.npu` peak memory and synchronization).
- `cpu-stub`: Deterministic, zero-dependency synthetic backend so CI pipelines, report generators, and custom configs run in seconds without a GPU, NPU, or network access.

### Collected Metrics and Outputs

- **Metrics:** Output generation throughput (`tokens/s`), time-to-first-token (`TTFT mean / p50 / p95` in ms), end-to-end request latency (`p50 / p95` in ms), and `peak_memory_mb` when exposed by the accelerator runtime.
- **Built-in Public Prompt Suite:** 16 public computer-science prompts across `short`, `long`, `code`, and `multilingual` (Chinese, Spanish, French, Japanese) categories, plus custom JSONL prompt loading.
- **Artifacts:** Per-sample `raw_samples.csv`, aggregated `summary.csv`, GitHub-Flavored Markdown `report.md`, and two-panel `throughput_vs_batch.png` charts.

## Installation

Requires **Python 3.11+**.

### 1. Offline / CI (`cpu-stub` + tests)

```bash
git clone https://github.com/jian-hong/ascendbench.git
cd ascendbench
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 2. NVIDIA CUDA (`cuda-vllm`)

```bash
pip install -e ".[cuda]"
```

### 3. Ascend NPU (`ascend-vllm`)

Follow the public [`vllm-project/vllm-ascend` installation guide](https://github.com/vllm-project/vllm-ascend) for your CANN toolkit, `torch`, `torch-npu`, `vllm`, and `vllm-ascend` release matrix (or launch the official `quay.io/ascend/vllm-ascend` container image), then install `ascendbench` into that environment:

```bash
pip install -e .
```

## Quickstart

Run a full batch-size sweep (`[1, 2, 4, 8]`) offline using the `cpu-stub` backend:

```bash
ascendbench run configs/qwen-tiny.yaml
```

Example terminal output:

```text
Model:   Qwen/Qwen2.5-0.5B-Instruct
Backend: cpu-stub (offline-synthetic)
--------------------------------------------------------------------------
Batch       Tok/s    TTFT p50     Lat p50     Lat p95     Peak MB
--------------------------------------------------------------------------
    1       54.70      21.48ms    1169.97ms    1192.58ms         N/A
    2       89.56      27.67ms    1408.37ms    1456.15ms         N/A
    4      135.40      40.15ms    1855.41ms    1923.03ms         N/A
    8      180.51      64.47ms    2753.62ms    2910.66ms         N/A
--------------------------------------------------------------------------
Markdown report: outputs/qwen-tiny/report.md
Summary CSV:     outputs/qwen-tiny/summary.csv
Raw samples CSV: outputs/qwen-tiny/raw_samples.csv
Throughput plot: outputs/qwen-tiny/throughput_vs_batch.png
```

Inspect the built-in public prompt suite:

```bash
ascendbench prompts
```

## Demo: Free Colab GPU (`cuda-vllm`) vs Offline `cpu-stub`

The chart below compares `Qwen/Qwen2.5-0.5B-Instruct` (`float16`, `max_tokens=64`, batches `1, 2, 4, 8`) on a free-tier Google Colab NVIDIA T4 (16 GB) reference run against the deterministic `cpu-stub` CI baseline, rendered with `ascendbench compare`:

![Colab T4 vs CPU Stub Demo](docs/assets/colab_t4_vs_cpu_stub.png)

| Run / Backend | Batch | Tokens/s | TTFT p50 (ms) | Latency p50 (ms) | Latency p95 (ms) | Peak Mem (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| `cuda-vllm` (Colab T4 FP16) | 1 | 118.40 | 17.90 | 540.20 | 562.10 | 1412.5 |
| `cuda-vllm` (Colab T4 FP16) | 2 | 224.60 | 20.80 | 569.80 | 594.30 | 1448.2 |
| `cuda-vllm` (Colab T4 FP16) | 4 | 412.80 | 26.90 | 620.40 | 654.80 | 1526.0 |
| `cuda-vllm` (Colab T4 FP16) | 8 | 718.50 | 38.40 | 712.30 | 764.20 | 1684.4 |
| `cpu-stub` (Offline CI) | 1 | 54.70 | 21.48 | 1169.97 | 1192.58 | N/A |
| `cpu-stub` (Offline CI) | 2 | 89.56 | 27.67 | 1408.37 | 1456.15 | N/A |
| `cpu-stub` (Offline CI) | 4 | 135.40 | 40.15 | 1855.41 | 1923.03 | N/A |
| `cpu-stub` (Offline CI) | 8 | 180.51 | 64.47 | 2753.62 | 2910.66 | N/A |

> **Hardware Disclaimer:** Numbers above reflect an illustrative free-tier Colab T4 (`float16`, `Qwen/Qwen2.5-0.5B-Instruct`) run versus the synthetic offline `cpu-stub` pipeline check. Actual throughput, TTFT, and memory depend heavily on GPU/NPU SKU, host CPU, driver/CANN/CUDA versions, and vLLM engine flags. Not an official Huawei or vLLM benchmark.

### Reproduce on Free Google Colab (T4 GPU)

1. Open a new Google Colab notebook and select **Runtime -> Change runtime type -> T4 GPU**.
2. Run in a notebook cell:

```bash
!git clone https://github.com/jian-hong/ascendbench.git
%cd ascendbench
!pip install -q -e ".[cuda]"
!ascendbench run configs/qwen-tiny-cuda.yaml -o outputs/colab-t4
!ascendbench run configs/qwen-tiny.yaml -o outputs/cpu-stub
!ascendbench compare \
    outputs/colab-t4/summary.csv \
    outputs/cpu-stub/summary.csv \
    -o outputs/colab_vs_stub.png \
    --labels "cuda-vllm (Colab T4 FP16),cpu-stub (Offline CI)" \
    --markdown outputs/comparison.md
```

## Running CUDA and Ascend Locally

GitHub Actions CI runs `pytest` and the CLI smoke path strictly on `cpu-stub` so pull requests never require paid GPU/NPU runners or API keys. To benchmark physical accelerators locally:

### Local NVIDIA CUDA Run

```bash
CUDA_VISIBLE_DEVICES=0 ascendbench run configs/qwen-tiny-cuda.yaml -o outputs/cuda-run
```

### Local Ascend NPU Run (`vllm-ascend`)

Inside a configured CANN + `torch-npu` + `vllm-ascend` environment:

```bash
# Source the public CANN toolkit environment if not already active in your container
source /usr/local/Ascend/ascend-toolkit/set_env.sh

ASCEND_RT_VISIBLE_DEVICES=0 ascendbench run configs/qwen-tiny-ascend.yaml -o outputs/ascend-run
```

### Side-by-Side CUDA vs Ascend Comparison

Copy `summary.csv` from both hosts and render a unified comparison report:

```bash
ascendbench compare \
  outputs/cuda-run/summary.csv \
  outputs/ascend-run/summary.csv \
  -o outputs/cuda_vs_ascend.png \
  --labels "CUDA vLLM,Ascend vLLM" \
  --markdown outputs/cuda_vs_ascend.md
```

## Unified Configuration (`configs/qwen-tiny.yaml`)

```yaml
model_id: Qwen/Qwen2.5-0.5B-Instruct   # Public Hugging Face model repo ID
backend: cpu-stub                      # cuda-vllm | ascend-vllm | cpu-stub
batch: [1, 2, 4, 8]                    # Single int (e.g. 4) or list of positive ints
max_tokens: 64                         # Max generated tokens per prompt
categories:                            # Subset of short | long | code | multilingual
  - short
  - long
  - code
  - multilingual
warmup_iters: 1
repeat: 2
temperature: 0.0
seed: 42
output_dir: outputs/qwen-tiny
```

CLI flags (`--backend`, `--batch`, `--max-tokens`, `-o/--output-dir`) can override any config file without editing YAML.

## Tests, Linting, and Roadmap

```bash
ruff check src tests
pytest -v
```

- See [`ROADMAP.md`](ROADMAP.md) for planned work and [`CONTRIBUTING.md`](CONTRIBUTING.md) for development guidelines.
- Licensed under the [MIT License](LICENSE).
