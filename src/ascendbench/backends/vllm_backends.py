"""CUDA and Ascend vLLM backend adapters using public vLLM and PyTorch APIs."""

from __future__ import annotations

import importlib
import time
from collections.abc import Sequence
from typing import Any

from ascendbench.backends.base import (
    BackendUnavailableError,
    BatchExecutionResult,
    GenerationItem,
)
from ascendbench.backends.cpu_stub import estimate_tokens
from ascendbench.config import BenchmarkConfig


def _extract_request_timings(
    req_output: Any,
    *,
    fallback_ttft_ms: float,
    fallback_latency_ms: float,
) -> tuple[float, float]:
    """Read vLLM RequestOutput.metrics when present, otherwise use measured fallbacks."""
    metrics = getattr(req_output, "metrics", None)
    if metrics is None:
        return fallback_ttft_ms, fallback_latency_ms

    arrival = getattr(metrics, "arrival_time", None)
    first_tok = getattr(metrics, "first_token_time", None)
    finished = getattr(metrics, "finished_time", None)

    ttft_ms = fallback_ttft_ms
    if isinstance(arrival, (int, float)) and isinstance(first_tok, (int, float)):
        if first_tok >= arrival:
            ttft_ms = max(0.01, (float(first_tok) - float(arrival)) * 1000.0)

    latency_ms = fallback_latency_ms
    if isinstance(arrival, (int, float)) and isinstance(finished, (int, float)):
        if finished >= arrival:
            latency_ms = max(ttft_ms, (float(finished) - float(arrival)) * 1000.0)

    return ttft_ms, latency_ms


class _BaseVllmBackend:
    """Shared vLLM execution pipeline parameterized by accelerator hooks."""

    name: str = "vllm"

    def __init__(self, config: BenchmarkConfig, *, llm_engine: Any | None = None) -> None:
        self._config = config
        self._torch = self._load_accelerator_runtime()
        self.device_name = self._query_device_name()

        try:
            vllm_mod = importlib.import_module("vllm")
        except ImportError as exc:
            raise BackendUnavailableError(
                f"Backend '{self.name}' requires the 'vllm' package. "
                "Cause: vllm is not installed. "
                "Fix: install 'ascendbench[cuda]' on CUDA or 'vllm' + 'vllm-ascend' on Ascend."
            ) from exc

        self._sampling_params_cls = vllm_mod.SamplingParams
        if llm_engine is not None:
            self._llm = llm_engine
        else:
            llm_kwargs: dict[str, Any] = {
                "model": config.model_id,
                "dtype": config.dtype,
                "tensor_parallel_size": config.tensor_parallel_size,
                "gpu_memory_utilization": config.gpu_memory_utilization,
                "trust_remote_code": False,
            }
            if config.max_model_len is not None:
                llm_kwargs["max_model_len"] = config.max_model_len
            self._llm = vllm_mod.LLM(**llm_kwargs)

    def _load_accelerator_runtime(self) -> Any:
        raise NotImplementedError

    def _query_device_name(self) -> str:
        raise NotImplementedError

    def _synchronize(self) -> None:
        raise NotImplementedError

    def _reset_peak_memory(self) -> None:
        raise NotImplementedError

    def _read_peak_memory_mb(self) -> float | None:
        raise NotImplementedError

    def _measure_prefill_ttft_ms(self, prompts: Sequence[str], *, seed: int) -> float:
        probe_params = self._sampling_params_cls(
            temperature=0.0,
            max_tokens=1,
            seed=seed,
        )
        self._synchronize()
        t0 = time.perf_counter()
        self._llm.generate(list(prompts), probe_params, use_tqdm=False)
        self._synchronize()
        return max(0.01, (time.perf_counter() - t0) * 1000.0)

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

        sampling_params = self._sampling_params_cls(
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )

        self._reset_peak_memory()
        self._synchronize()
        start = time.perf_counter()
        raw_outputs = self._llm.generate(list(prompts), sampling_params, use_tqdm=False)
        self._synchronize()
        elapsed_s = max(time.perf_counter() - start, 1e-6)
        peak_mem_mb = self._read_peak_memory_mb()

        needs_probe = any(
            getattr(getattr(out, "metrics", None), "first_token_time", None) is None
            for out in raw_outputs
        )
        fallback_ttft_ms = (
            self._measure_prefill_ttft_ms(prompts, seed=seed)
            if needs_probe
            else elapsed_s * 1000.0
        )
        fallback_latency_ms = elapsed_s * 1000.0

        items: list[GenerationItem] = []
        for prompt, req_out in zip(prompts, raw_outputs, strict=True):
            prompt_ids = getattr(req_out, "prompt_token_ids", None)
            p_tokens = len(prompt_ids) if prompt_ids is not None else estimate_tokens(prompt)

            completions = getattr(req_out, "outputs", ())
            first_comp = completions[0] if completions else None
            comp_text = getattr(first_comp, "text", "") if first_comp is not None else ""
            comp_ids = getattr(first_comp, "token_ids", None) if first_comp is not None else None
            o_tokens = (
                len(comp_ids)
                if comp_ids is not None
                else (estimate_tokens(comp_text) if comp_text else 1)
            )

            ttft_ms, req_lat_ms = _extract_request_timings(
                req_out,
                fallback_ttft_ms=min(fallback_ttft_ms, fallback_latency_ms),
                fallback_latency_ms=fallback_latency_ms,
            )
            items.append(
                GenerationItem(
                    prompt_tokens=max(1, p_tokens),
                    output_tokens=max(1, o_tokens),
                    ttft_ms=round(ttft_ms, 3),
                    latency_ms=round(req_lat_ms, 3),
                    output_text=comp_text,
                )
            )

        return BatchExecutionResult(
            items=tuple(items),
            batch_elapsed_s=elapsed_s,
            peak_memory_mb=round(peak_mem_mb, 2) if peak_mem_mb is not None else None,
            device_name=self.device_name,
        )

    def close(self) -> None:
        self._llm = None


class CudaVllmBackend(_BaseVllmBackend):
    """vLLM backend running on NVIDIA CUDA GPUs."""

    name = "cuda-vllm"

    def _load_accelerator_runtime(self) -> Any:
        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise BackendUnavailableError(
                "Backend 'cuda-vllm' requires PyTorch with CUDA support. "
                "Cause: torch is not installed. "
                "Fix: pip install 'ascendbench[cuda]'."
            ) from exc

        if not torch.cuda.is_available():
            raise BackendUnavailableError(
                "Backend 'cuda-vllm' cannot start because torch.cuda.is_available() is False. "
                "Fix: run on a host with an NVIDIA GPU + CUDA driver, or switch backend to "
                "'cpu-stub' for offline testing."
            )
        return torch

    def _query_device_name(self) -> str:
        try:
            return str(self._torch.cuda.get_device_name(0))
        except Exception:
            return "cuda:0"

    def _synchronize(self) -> None:
        self._torch.cuda.synchronize()

    def _reset_peak_memory(self) -> None:
        try:
            self._torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    def _read_peak_memory_mb(self) -> float | None:
        try:
            allocated = float(self._torch.cuda.max_memory_allocated())
            return allocated / (1024.0 * 1024.0) if allocated > 0 else None
        except Exception:
            return None


class AscendVllmBackend(_BaseVllmBackend):
    """vLLM-Ascend backend running on Ascend NPUs via public torch_npu + vllm-ascend."""

    name = "ascend-vllm"

    def _load_accelerator_runtime(self) -> Any:
        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise BackendUnavailableError(
                "Backend 'ascend-vllm' requires PyTorch and torch-npu. "
                "Cause: torch is not installed. "
                "Fix: install CANN toolkit, torch, torch-npu, vllm, and vllm-ascend per "
                "https://github.com/vllm-project/vllm-ascend."
            ) from exc

        try:
            importlib.import_module("torch_npu")
        except ImportError:
            # Allow pre-injected torch.npu mocks in tests when torch_npu is not a separate wheel
            pass

        npu_mod = getattr(torch, "npu", None)
        if npu_mod is None or not npu_mod.is_available():
            raise BackendUnavailableError(
                "Backend 'ascend-vllm' cannot start because torch.npu.is_available() is False. "
                "Fix: verify CANN environment variables, torch-npu installation, and vllm-ascend, "
                "or use 'cpu-stub' on machines without an Ascend NPU."
            )
        return torch

    def _query_device_name(self) -> str:
        try:
            return str(self._torch.npu.get_device_name(0))
        except Exception:
            return "npu:0"

    def _synchronize(self) -> None:
        self._torch.npu.synchronize()

    def _reset_peak_memory(self) -> None:
        try:
            self._torch.npu.reset_peak_memory_stats()
        except Exception:
            pass

    def _read_peak_memory_mb(self) -> float | None:
        try:
            allocated = float(self._torch.npu.max_memory_allocated())
            return allocated / (1024.0 * 1024.0) if allocated > 0 else None
        except Exception:
            return None
