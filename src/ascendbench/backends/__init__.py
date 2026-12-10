"""Backend factory and exports."""

from __future__ import annotations

from ascendbench.backends.base import (
    BackendUnavailableError,
    BatchExecutionResult,
    GenerationItem,
    InferenceBackend,
)
from ascendbench.backends.cpu_stub import CpuStubBackend
from ascendbench.backends.vllm_backends import AscendVllmBackend, CudaVllmBackend
from ascendbench.config import BenchmarkConfig, ConfigError


def create_backend(config: BenchmarkConfig) -> InferenceBackend:
    """Instantiate the configured inference backend."""
    if config.backend == "cpu-stub":
        return CpuStubBackend(model_id=config.model_id)
    if config.backend == "cuda-vllm":
        return CudaVllmBackend(config)
    if config.backend == "ascend-vllm":
        return AscendVllmBackend(config)
    raise ConfigError(f"Unsupported backend: {config.backend!r}")


__all__ = [
    "AscendVllmBackend",
    "BackendUnavailableError",
    "BatchExecutionResult",
    "CpuStubBackend",
    "CudaVllmBackend",
    "GenerationItem",
    "InferenceBackend",
    "create_backend",
]
