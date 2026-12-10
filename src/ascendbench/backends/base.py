"""Backend protocol and execution result types."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class BackendUnavailableError(RuntimeError):
    """Raised when an inference backend or its hardware runtime is unavailable."""


@dataclass(frozen=True)
class GenerationItem:
    """Per-request token counts and latency measurements within a batch."""

    prompt_tokens: int
    output_tokens: int
    ttft_ms: float
    latency_ms: float
    output_text: str


@dataclass(frozen=True)
class BatchExecutionResult:
    """Wall-clock metrics and per-request items from a single batched generation call."""

    items: tuple[GenerationItem, ...]
    batch_elapsed_s: float
    peak_memory_mb: float | None
    device_name: str


class InferenceBackend(Protocol):
    """Common interface implemented by cuda-vllm, ascend-vllm, and cpu-stub."""

    name: str
    device_name: str

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
    ) -> BatchExecutionResult:
        """Run batched generation and return per-request timings plus peak memory."""

    def close(self) -> None:
        """Release any underlying engine resources."""
