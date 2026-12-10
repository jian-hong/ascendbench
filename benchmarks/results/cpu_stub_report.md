# ascendbench Report: `Qwen/Qwen2.5-0.5B-Instruct` (cpu-stub)

> Disclaimer: Results depend on hardware, driver/CANN/CUDA versions, model precision, and host load. This benchmark kit uses public information only and is not an official Huawei or vLLM benchmark.

## Run Metadata

- **Timestamp (UTC):** `2026-12-10T08:40:28Z`
- **Model ID:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Backend:** `cpu-stub`
- **Device:** `offline-synthetic`
- **Batch sizes:** `[1, 2, 4, 8]`
- **Max new tokens:** `64`
- **Categories:** `['short', 'long', 'code', 'multilingual']`
- **Warmup / Timed repeats:** `1` / `2`
- **Prompt suite SHA-256:** `30a9c6709016fe77403da4831480a1c27b849680c06ca0ffe1097b76bc6c6e7b`

## Summary by Batch Size

| Batch | Requests | Tokens/s | TTFT mean (ms) | TTFT p50 (ms) | Latency p50 (ms) | Latency p95 (ms) | Peak Mem (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 54.70 | 26.32 | 21.48 | 1169.97 | 1192.58 | N/A |
| 2 | 16 | 89.56 | 35.74 | 27.67 | 1408.37 | 1456.15 | N/A |
| 4 | 32 | 135.40 | 54.49 | 40.15 | 1855.41 | 1923.03 | N/A |
| 8 | 64 | 180.51 | 92.43 | 64.47 | 2753.62 | 2910.66 | N/A |

![Throughput vs Batch Size](throughput_vs_batch.png)

## Breakdown by Prompt Category

| Batch | Category | Tokens/s | TTFT p50 (ms) | Latency p50 (ms) | Latency p95 (ms) |
| --- | --- | --- | --- | --- | --- |
| 1 | code | 54.07 | 22.01 | 1183.73 | 1195.14 |
| 1 | long | 54.48 | 43.08 | 1174.82 | 1184.41 |
| 1 | multilingual | 55.07 | 20.62 | 1162.14 | 1179.65 |
| 1 | short | 55.22 | 19.59 | 1159.06 | 1167.91 |
| 2 | code | 89.78 | 29.72 | 1399.72 | 1427.38 |
| 2 | long | 87.76 | 64.73 | 1432.16 | 1461.83 |
| 2 | multilingual | 90.36 | 26.35 | 1410.68 | 1432.26 |
| 2 | short | 90.38 | 21.84 | 1405.22 | 1423.24 |
| 4 | code | 135.06 | 43.08 | 1843.07 | 1901.51 |
| 4 | long | 132.37 | 108.53 | 1907.13 | 1940.94 |
| 4 | multilingual | 138.29 | 37.09 | 1822.75 | 1856.29 |
| 4 | short | 136.01 | 28.77 | 1823.64 | 1883.88 |
| 8 | code | 181.29 | 70.93 | 2775.90 | 2823.88 |
| 8 | long | 174.60 | 198.03 | 2869.97 | 2946.03 |
| 8 | multilingual | 182.99 | 58.29 | 2717.99 | 2791.01 |
| 8 | short | 183.43 | 42.19 | 2693.99 | 2790.59 |
