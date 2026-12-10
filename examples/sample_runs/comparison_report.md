# ascendbench Cross-Backend Comparison

> Disclaimer: Results depend on hardware, driver/CANN/CUDA versions, model precision, and host load. This benchmark kit uses public information only and is not an official Huawei or vLLM benchmark.

| Run / Backend | Batch | Tokens/s | TTFT p50 (ms) | Latency p50 (ms) | Latency p95 (ms) | Peak Mem (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| cuda-vllm (Colab T4 FP16) | 1 | 118.40 | 17.90 | 540.20 | 562.10 | 1412.5 |
| cuda-vllm (Colab T4 FP16) | 2 | 224.60 | 20.80 | 569.80 | 594.30 | 1448.2 |
| cuda-vllm (Colab T4 FP16) | 4 | 412.80 | 26.90 | 620.40 | 654.80 | 1526.0 |
| cuda-vllm (Colab T4 FP16) | 8 | 718.50 | 38.40 | 712.30 | 764.20 | 1684.4 |
| cpu-stub (Offline CI) | 1 | 54.70 | 21.48 | 1169.97 | 1192.58 | N/A |
| cpu-stub (Offline CI) | 2 | 89.56 | 27.67 | 1408.37 | 1456.15 | N/A |
| cpu-stub (Offline CI) | 4 | 135.40 | 40.15 | 1855.41 | 1923.03 | N/A |
| cpu-stub (Offline CI) | 8 | 180.51 | 64.47 | 2753.62 | 2910.66 | N/A |
