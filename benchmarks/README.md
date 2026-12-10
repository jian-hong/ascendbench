# Benchmark captures

Committed, reproducible `cpu-stub` artifacts for README tables and charts.

## Capture commands

```bash
python scripts/capture_cpu_stub_results.py
python scripts/capture_test_inventory.py
bash scripts/record_quickstart_gif.sh
```

## Hardware note

`cpu-stub` uses a seeded synthetic timing model. Throughput and latency in
`results/cpu_stub_summary.csv` do not measure host CPU, CUDA, or Ascend
performance. Capture metadata is in `results/cpu_stub_capture.json`.
