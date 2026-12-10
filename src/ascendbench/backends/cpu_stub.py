"""Deterministic offline CPU stub backend for CI and pipeline validation."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence

from ascendbench.backends.base import BatchExecutionResult, GenerationItem


def estimate_tokens(text: str) -> int:
    """Approximate subword token count from UTF-8 byte length without external tokenizers."""
    stripped = text.strip()
    if not stripped:
        return 1
    utf8_len = len(stripped.encode("utf-8"))
    return max(2, int(round(utf8_len / 3.8)))


def _stable_seed(seed: int, batch_size: int, idx: int, prompt: str) -> int:
    digest = hashlib.sha256(f"{seed}:{batch_size}:{idx}:{prompt}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


class CpuStubBackend:
    """Offline synthetic backend requiring no GPU, NPU, or network access."""

    name = "cpu-stub"

    def __init__(
        self,
        model_id: str,
        *,
        device_name: str = "offline-synthetic",
        reported_memory_mb: float | None = None,
    ) -> None:
        self.model_id = model_id
        self.device_name = device_name
        self._reported_memory_mb = reported_memory_mb

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
    ) -> BatchExecutionResult:
        if not prompts:
            raise ValueError("prompts cannot be empty.")
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}.")

        batch_size = len(prompts)
        prompt_token_counts = [estimate_tokens(p) for p in prompts]
        total_prompt_tokens = sum(prompt_token_counts)

        # Sub-linear prefill + decode timing model so throughput scales realistically
        # with batch size while remaining 100% deterministic for tests and CI.
        base_prefill_ms = 14.0 + 0.16 * total_prompt_tokens
        per_step_decode_ms = 18.0 + 3.4 * (batch_size - 1)

        items: list[GenerationItem] = []
        max_req_latency_ms = 0.0

        for idx, (prompt, p_tokens) in enumerate(zip(prompts, prompt_token_counts, strict=True)):
            rng = random.Random(_stable_seed(seed, batch_size, idx, prompt))
            jitter_cap = min(6, max(0, max_tokens // 8))
            token_jitter = 0 if temperature == 0.0 else rng.randint(0, jitter_cap)
            out_tokens = max(1, max_tokens - token_jitter)

            ttft_jitter_ms = rng.uniform(-0.8, 1.4)
            ttft_ms = max(2.0, base_prefill_ms + 0.04 * p_tokens + ttft_jitter_ms)

            decode_ms = out_tokens * per_step_decode_ms * rng.uniform(0.97, 1.03)
            req_latency_ms = ttft_ms + decode_ms
            max_req_latency_ms = max(max_req_latency_ms, req_latency_ms)

            output_text = (
                f"[cpu-stub:{self.model_id}] category_tokens={p_tokens} "
                f"generated_tokens={out_tokens}"
            )
            items.append(
                GenerationItem(
                    prompt_tokens=p_tokens,
                    output_tokens=out_tokens,
                    ttft_ms=round(ttft_ms, 3),
                    latency_ms=round(req_latency_ms, 3),
                    output_text=output_text,
                )
            )

        batch_elapsed_s = max(max_req_latency_ms / 1000.0, 1e-6)
        return BatchExecutionResult(
            items=tuple(items),
            batch_elapsed_s=batch_elapsed_s,
            peak_memory_mb=self._reported_memory_mb,
            device_name=self.device_name,
        )

    def close(self) -> None:
        return None
