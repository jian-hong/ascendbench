#!/usr/bin/env python3
"""Idempotently sync ROADMAP.md backlog items to GitHub Issues with label 'enhancement'."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BacklogIssue:
    """Structured definition for a single roadmap enhancement issue."""

    title: str
    body: str
    labels: tuple[str, ...] = ("enhancement",)


BACKLOG_ISSUES: tuple[BacklogIssue, ...] = (
    BacklogIssue(
        title="MindSpeed training-side smoke (optional, skip if unavailable)",
        body=(
            "## Summary\n\n"
            "Add an optional training-side smoke check targeting public MindSpeed environments "
            "that skips cleanly when MindSpeed or NPU hardware is not installed.\n\n"
            "## Scope\n\n"
            "- Detect public MindSpeed + `torch_npu` availability at runtime without adding "
            "mandatory dependencies.\n"
            "- Run a minimal synthetic forward/backward step on tiny public config dimensions "
            "and emit step time and peak memory.\n"
            "- Ensure Ubuntu `cpu-stub` CI skips cleanly with zero failures when unavailable.\n"
            "- Rely strictly on public MindSpeed open-source documentation."
        ),
    ),
    BacklogIssue(
        title="Continuous batching sweep",
        body=(
            "## Summary\n\n"
            "Complement static batch-size sweeps with an asynchronous request-arrival sweep "
            "exercising vLLM continuous batching.\n\n"
            "## Scope\n\n"
            "- Support configurable arrival rates (`req/s`) with deterministic seeded Poisson "
            "and uniform inter-arrival schedules.\n"
            "- Drive `AsyncLLMEngine` or an OpenAI-compatible vLLM endpoint plus `cpu-stub` "
            "simulation.\n"
            "- Record TTFT p50/p95, inter-token latency (ITL), end-to-end p50/p95 latency, "
            "and achieved `tokens/s` vs offered load."
        ),
    ),
    BacklogIssue(
        title="Quantization configs (AWQ/GPTQ) where backends support them",
        body=(
            "## Summary\n\n"
            "Add optional `quantization` configuration support for public AWQ and GPTQ "
            "checkpoints on backends that implement those kernels.\n\n"
            "## Scope\n\n"
            "- Extend `BenchmarkConfig` with an optional `quantization` field (`None`, `awq`, "
            "`gptq`).\n"
            "- Validate backend compatibility before engine startup and surface actionable "
            "error messages when a backend/dtype combination is unsupported.\n"
            "- Add public quantized Qwen example configs under `configs/`."
        ),
    ),
    BacklogIssue(
        title="Multi-node notes (public docs only)",
        body=(
            "## Summary\n\n"
            "Document multi-node tensor and pipeline parallel inference setup from public "
            "`vllm` and `vllm-ascend` documentation.\n\n"
            "## Scope\n\n"
            "- Summarize Ray cluster initialization, NCCL vs HCCL environment variables, and "
            "`tensor_parallel_size` / `pipeline_parallel_size` flags from public upstream docs.\n"
            "- Include no customer topologies or vendor-internal material.\n"
            "- Add `pipeline_parallel_size` passthrough support in `BenchmarkConfig`."
        ),
    ),
    BacklogIssue(
        title="Compare Hugging Face generate vs vLLM",
        body=(
            "## Summary\n\n"
            "Add an optional `hf-transformers` backend using `AutoModelForCausalLM.generate` "
            "to quantify vLLM paged KV-cache and batching gains on identical prompts.\n\n"
            "## Scope\n\n"
            "- Add optional `[hf]` extra (`transformers`, `accelerate`) in `pyproject.toml`.\n"
            "- Implement `HfTransformersBackend` conforming to `InferenceBackend`.\n"
            "- Verify compatibility with `ascendbench compare` against `cuda-vllm` and "
            "`ascend-vllm`."
        ),
    ),
    BacklogIssue(
        title="Power/energy metric hook if the platform exposes it",
        body=(
            "## Summary\n\n"
            "Add an optional telemetry sampler for board power draw when exposed by standard "
            "host tools (`nvidia-smi` / NVML on CUDA or public `npu-smi` on Ascend).\n\n"
            "## Scope\n\n"
            "- Poll power draw safely when telemetry tools exist; record `None` when absent.\n"
            "- Report average watts and `tokens_per_joule` in `summary.csv` and `report.md` "
            "when available.\n"
            "- Add mock-telemetry unit tests so CI remains hardware-free."
        ),
    ),
    BacklogIssue(
        title="HTML report with Plotly",
        body=(
            "## Summary\n\n"
            "Generate a self-contained HTML benchmark report with interactive Plotly charts "
            "alongside existing Markdown, CSV, and Matplotlib PNG outputs.\n\n"
            "## Scope\n\n"
            "- Render interactive throughput, TTFT, and p50/p95 latency charts per batch size "
            "and prompt category.\n"
            "- Embed summary metadata and hardware disclaimers in a single portable `.html` "
            "file.\n"
            "- Gate behind `--html` or an optional `[plotly]` extra."
        ),
    ),
    BacklogIssue(
        title="Repro lockfile for prompt suite hashes",
        body=(
            "## Summary\n\n"
            "Emit a deterministic JSON lockfile recording SHA-256 hashes of the prompt suite "
            "and generation parameters for each run.\n\n"
            "## Scope\n\n"
            "- Write `run_manifest.json` containing prompt suite digest, per-category counts, "
            "`model_id`, `max_tokens`, `temperature`, `seed`, and package versions.\n"
            "- Have `ascendbench compare` warn when compared runs used different prompt "
            "digests or `max_tokens`."
        ),
    ),
    BacklogIssue(
        title="GitHub Action matrix for stub + optional self-hosted runners",
        body=(
            "## Summary\n\n"
            "Keep the Ubuntu `cpu-stub` workflow required on all PRs while adding an optional "
            "`workflow_dispatch` workflow for self-hosted CUDA or Ascend runners.\n\n"
            "## Scope\n\n"
            "- Ensure standard fork and branch PRs never block on missing self-hosted runners.\n"
            "- Provide an opt-in manual workflow accepting runner labels and config paths.\n"
            "- Upload `summary.csv`, `report.md`, and `throughput_vs_batch.png` as workflow "
            "artifacts."
        ),
    ),
    BacklogIssue(
        title="Model zoo YAML for small public models",
        body=(
            "## Summary\n\n"
            "Add curated runner configs for small, openly licensed Hugging Face instruction "
            "models that fit on 16 GB accelerators.\n\n"
            "## Scope\n\n"
            "- Add YAML configs for `Qwen/Qwen2.5-1.5B-Instruct`, "
            "`TinyLlama/TinyLlama-1.1B-Chat-v1.0`, and `HuggingFaceTB/SmolLM2-360M-Instruct`.\n"
            "- Validate all model zoo YAML files in unit tests using `load_config`."
        ),
    ),
    BacklogIssue(
        title="Accuracy check: greedy decode match across backends",
        body=(
            "## Summary\n\n"
            "Add a greedy-decoding (`temperature=0.0`) output verification mode comparing "
            "generated text and token prefixes across backends.\n\n"
            "## Scope\n\n"
            "- Save per-prompt greedy completions in a structured JSONL artifact when "
            "`--save-outputs` is enabled.\n"
            "- Add `ascendbench check-accuracy <out_a.jsonl> <out_b.jsonl>` computing exact-"
            "match rate, prefix-match length, and normalized edit similarity."
        ),
    ),
    BacklogIssue(
        title="Docs: Ascend bring-up checklist from public docs",
        body=(
            "## Summary\n\n"
            "Write a concise troubleshooting and bring-up checklist for `vllm-ascend` sourced "
            "strictly from public upstream documentation.\n\n"
            "## Scope\n\n"
            "- Cover `npu-smi info` device checks, CANN `set_env.sh` sourcing, `torch_npu` "
            "import verification, and `vllm` / `vllm-ascend` version pairing.\n"
            "- Reference official `vllm-project/vllm-ascend` docs and container tags only."
        ),
    ),
    BacklogIssue(
        title="Issue templates for hardware-specific failures",
        body=(
            "## Summary\n\n"
            "Add structured GitHub Issue forms under `.github/ISSUE_TEMPLATE/` for backend "
            "and hardware bug reports.\n\n"
            "## Scope\n\n"
            "- Add bug report template requesting OS, Python, PyTorch, `vllm` / `vllm-ascend` "
            "versions, accelerator SKU, driver/CANN version, and YAML config.\n"
            "- Remind reporters not to paste secrets, private hostnames, or customer data."
        ),
    ),
    BacklogIssue(
        title="Badge that links to latest public report",
        body=(
            "## Summary\n\n"
            "Add a documentation badge linking directly to the latest committed or CI-published "
            "public sample benchmark report.\n\n"
            "## Scope\n\n"
            "- Publish or link `examples/sample_runs/comparison_report.md` (or a GitHub Pages "
            "rendered report) via a clean static badge in `README.md`.\n"
            "- Keep CI status and report badges factual with no vanity metrics."
        ),
    ),
    BacklogIssue(
        title="Contribution guide for adding a backend",
        body=(
            "## Summary\n\n"
            "Expand `CONTRIBUTING.md` with a step-by-step walkthrough and contract test "
            "template for adding a new inference backend.\n\n"
            "## Scope\n\n"
            "- Document `InferenceBackend`, `BatchExecutionResult`, and `GenerationItem` "
            "invariants.\n"
            "- Provide a reusable pytest backend contract fixture validating determinism, "
            "token counts, and error reporting."
        ),
    ),
)


def _github_request(
    method: str,
    url: str,
    token: str,
    payload: dict[str, Any] | None = None,
) -> Any:
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "ascendbench-roadmap-sync",
    }
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_existing_issue_titles(repo: str, token: str) -> set[str]:
    """Fetch titles of all open and closed issues in repo to guarantee idempotency."""
    titles: set[str] = set()
    page = 1
    while True:
        query = urllib.parse.urlencode({"state": "all", "per_page": 100, "page": page})
        url = f"https://api.github.com/repos/{repo}/issues?{query}"
        items = _github_request("GET", url, token)
        if not items:
            break
        for item in items:
            if "pull_request" in item:
                continue
            title = str(item.get("title", "")).strip()
            if title:
                titles.add(title)
        if len(items) < 100:
            break
        page += 1
    return titles


def sync_issues(repo: str, token: str, *, dry_run: bool = False) -> list[str]:
    """Create any missing backlog issues and return URLs (or titles in dry-run mode)."""
    if dry_run:
        for idx, issue in enumerate(BACKLOG_ISSUES, start=1):
            print(f"[dry-run {idx:02d}/{len(BACKLOG_ISSUES)}] {issue.title} ({list(issue.labels)})")
        return [i.title for i in BACKLOG_ISSUES]

    existing_titles = fetch_existing_issue_titles(repo, token)
    created_urls: list[str] = []
    url = f"https://api.github.com/repos/{repo}/issues"

    for issue in BACKLOG_ISSUES:
        if issue.title in existing_titles:
            print(f"[skip] Already exists: {issue.title}")
            continue
        created = _github_request(
            "POST",
            url,
            token,
            payload={
                "title": issue.title,
                "body": issue.body,
                "labels": list(issue.labels),
            },
        )
        html_url = str(created.get("html_url", ""))
        created_urls.append(html_url)
        print(f"[created] {html_url} - {issue.title}")
        time.sleep(0.4)

    print(
        f"Summary: {len(created_urls)} created, "
        f"{len(BACKLOG_ISSUES) - len(created_urls)} already existed."
    )
    return created_urls


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", "jian-hong/ascendbench"),
        help="Target owner/repo (defaults to GITHUB_REPOSITORY or jian-hong/ascendbench).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned backlog issues without calling the GitHub API.",
    )
    args = parser.parse_args(argv)

    if args.dry_run:
        sync_issues(args.repo, token="", dry_run=True)
        return 0

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not token:
        print(
            "Missing GITHUB_TOKEN or GH_TOKEN environment variable. Use --dry-run to preview.",
            file=sys.stderr,
        )
        return 2

    try:
        sync_issues(args.repo, token=token, dry_run=False)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"GitHub API HTTP {exc.code}: {detail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
