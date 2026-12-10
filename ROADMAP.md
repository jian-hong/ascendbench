# Roadmap

This roadmap tracks planned post-MVP improvements for `ascendbench`. All items rely strictly on public documentation, open-source runtimes, and public Hugging Face models.

Open issues live under [`enhancement`](https://github.com/jian-hong/ascendbench/issues?q=is%3Aissue+is%3Aopen+label%3Aenhancement).
Please also tag small isolated tasks with [`good first issue`](https://github.com/jian-hong/ascendbench/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
and [`help wanted`](https://github.com/jian-hong/ascendbench/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22).

Shipped in 0.1.0 (still listed as follow-up polish on the original issues):

- Prompt suite SHA-256 lockfile (`run_manifest.json`) -- [#8](https://github.com/jian-hong/ascendbench/issues/8)
- Model zoo YAML under `configs/zoo/` -- [#11](https://github.com/jian-hong/ascendbench/issues/11)
- Greedy-decode `check-accuracy` CLI -- [#12](https://github.com/jian-hong/ascendbench/issues/12)
- Hardware bug / feature issue templates -- [#14](https://github.com/jian-hong/ascendbench/issues/14)

## Workloads and Engine Modes

1. **MindSpeed training-side smoke (optional, skip if unavailable):** Add an optional smoke check for public MindSpeed training environments that cleanly skips when unavailable.
2. **Continuous batching sweep:** Add an async request-arrival rate sweep (`req/s` Poisson or uniform arrival) using vLLM's `AsyncLLMEngine` / OpenAI-compatible server mode alongside static batch sweeps.
3. **Quantization configs (AWQ/GPTQ) where backends support them:** Add optional `quantization` runner fields and public AWQ/GPTQ example configs gated on backend capability checks.
4. **Multi-node notes (public docs only):** Document tensor and pipeline parallel multi-node launch topology from public `vllm` and `vllm-ascend` Ray/hccl/nccl guides.
5. **Compare Hugging Face `generate` vs vLLM:** Add an optional `hf-transformers` baseline backend to quantify vLLM continuous batching and paged KV-cache speedups on identical prompts.
6. **Power/energy metric hook if the platform exposes it:** Add an optional telemetry hook for NVML (`nvidia-smi`) or public Ascend `npu-smi` power draw when exposed by the host OS, reporting `tokens/joule` when available.

## Reporting, Accuracy, and Reproducibility

7. **HTML report with Plotly:** Export an optional standalone interactive HTML report alongside the existing Markdown, CSV, and Matplotlib PNG artifacts.
8. **Repro lockfile for prompt suite hashes:** Emit SHA-256 digests of the resolved prompt suite and runner parameters so cross-host runs verify identical inputs before comparison.
9. **Model zoo YAML for small public models:** Provide ready-to-run configs for small public instruction models (`Qwen2.5-0.5B/1.5B`, `TinyLlama-1.1B`, `SmolLM2-360M`).
10. **Accuracy check - greedy decode match across backends:** Add a greedy (`temperature=0.0`) token/prefix agreement check comparing `cuda-vllm` and `ascend-vllm` outputs on deterministic prompts.

## CI, Documentation, and Community

11. **GitHub Action matrix for stub + optional self-hosted runners:** Keep `ubuntu-latest` stub CI required while supporting optional `workflow_dispatch` or label-gated self-hosted CUDA/Ascend jobs.
12. **Docs - Ascend bring-up checklist from public docs:** Document step-by-step environment verification (`npu-smi info`, CANN toolkit env script, `torch_npu`, `vllm-ascend` version matrix) from public docs.
13. **Issue templates for hardware-specific failures:** Add `.github/ISSUE_TEMPLATE/` forms capturing Python, PyTorch, vLLM, driver/CANN versions, and config YAML.
14. **Badge that links to latest public report:** Publish a reproducible sample benchmark artifact from CI/releases and link to it from the README.
15. **Contribution guide for adding a backend:** Expand `CONTRIBUTING.md` with a worked minimal backend walkthrough and contract test checklist.
