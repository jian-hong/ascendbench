"""Unit tests for cpu-stub, cuda-vllm, and ascend-vllm backend adapters."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass

import pytest

from ascendbench.backends import (
    AscendVllmBackend,
    BackendUnavailableError,
    CpuStubBackend,
    CudaVllmBackend,
)
from ascendbench.config import BenchmarkConfig


def test_cpu_stub_determinism_and_batch_scaling() -> None:
    stub = CpuStubBackend("Qwen/Qwen2.5-0.5B-Instruct")
    prompts = ["Prompt A about binary search.", "Prompt B about TCP congestion control."]

    res_a = stub.generate_batch(prompts, max_tokens=48, temperature=0.0, seed=42)
    res_b = stub.generate_batch(prompts, max_tokens=48, temperature=0.0, seed=42)
    assert res_a == res_b
    assert res_a.peak_memory_mb is None

    b1 = stub.generate_batch(["Single prompt"], max_tokens=64, temperature=0.0, seed=7)
    b8 = stub.generate_batch(["Single prompt"] * 8, max_tokens=64, temperature=0.0, seed=7)
    tps_b1 = sum(i.output_tokens for i in b1.items) / b1.batch_elapsed_s
    tps_b8 = sum(i.output_tokens for i in b8.items) / b8.batch_elapsed_s
    assert tps_b8 > tps_b1 * 2.5


def test_hardware_backends_fail_cleanly_when_runtime_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    cuda_cfg = BenchmarkConfig.from_dict(
        {
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "backend": "cuda-vllm",
            "batch": 1,
            "max_tokens": 16,
        }
    )
    ascend_cfg = cuda_cfg.with_overrides(backend="ascend-vllm")

    with pytest.raises(BackendUnavailableError, match="cuda-vllm"):
        CudaVllmBackend(cuda_cfg)

    with pytest.raises(BackendUnavailableError, match="ascend-vllm"):
        AscendVllmBackend(ascend_cfg)


def _install_fake_vllm_and_torch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    include_metrics: bool,
) -> None:
    @dataclass
    class FakeSamplingParams:
        temperature: float = 0.0
        max_tokens: int = 16
        seed: int = 42

    @dataclass
    class FakeMetrics:
        arrival_time: float
        first_token_time: float | None
        finished_time: float | None

    @dataclass
    class FakeCompletion:
        text: str
        token_ids: list[int]

    @dataclass
    class FakeRequestOutput:
        prompt_token_ids: list[int]
        outputs: list[FakeCompletion]
        metrics: FakeMetrics | None

    class FakeLLM:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def generate(
            self,
            prompts: list[str],
            sampling_params: FakeSamplingParams,
            use_tqdm: bool = False,
        ) -> list[FakeRequestOutput]:
            assert use_tqdm is False
            out: list[FakeRequestOutput] = []
            for idx, p in enumerate(prompts):
                metrics = (
                    FakeMetrics(
                        arrival_time=10.0,
                        first_token_time=10.018 + 0.002 * idx,
                        finished_time=10.220 + 0.010 * idx,
                    )
                    if include_metrics
                    else None
                )
                out.append(
                    FakeRequestOutput(
                        prompt_token_ids=[1] * max(3, len(p.split())),
                        outputs=[
                            FakeCompletion(
                                text="synthetic vllm output",
                                token_ids=list(range(sampling_params.max_tokens)),
                            )
                        ],
                        metrics=metrics,
                    )
                )
            return out

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.SamplingParams = FakeSamplingParams  # type: ignore[attr-defined]
    fake_vllm.LLM = FakeLLM  # type: ignore[attr-defined]

    class FakeAccel:
        def __init__(self, name: str, mem_bytes: int) -> None:
            self._name = name
            self._mem = mem_bytes

        def is_available(self) -> bool:
            return True

        def get_device_name(self, idx: int) -> str:
            return self._name

        def synchronize(self) -> None:
            return None

        def reset_peak_memory_stats(self) -> None:
            return None

        def max_memory_allocated(self) -> int:
            return self._mem

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = FakeAccel("Fake NVIDIA T4", 1536 * 1024 * 1024)  # type: ignore[attr-defined]
    fake_torch.npu = FakeAccel("Fake Ascend NPU", 2048 * 1024 * 1024)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


@pytest.mark.parametrize("include_metrics", [True, False])
def test_cuda_and_ascend_vllm_backends_with_mock_runtimes(
    monkeypatch: pytest.MonkeyPatch,
    include_metrics: bool,
) -> None:
    _install_fake_vllm_and_torch(monkeypatch, include_metrics=include_metrics)

    cuda_cfg = BenchmarkConfig.from_dict(
        {
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "backend": "cuda-vllm",
            "batch": 2,
            "max_tokens": 24,
        }
    )
    cuda_backend = CudaVllmBackend(cuda_cfg)
    cuda_res = cuda_backend.generate_batch(
        ["Hello world prompt", "Second batch prompt"],
        max_tokens=24,
        temperature=0.0,
        seed=42,
    )
    assert cuda_res.device_name == "Fake NVIDIA T4"
    assert cuda_res.peak_memory_mb == pytest.approx(1536.0)
    assert len(cuda_res.items) == 2
    assert all(item.output_tokens == 24 for item in cuda_res.items)
    if include_metrics:
        assert cuda_res.items[0].ttft_ms == pytest.approx(18.0, abs=0.1)

    ascend_cfg = cuda_cfg.with_overrides(backend="ascend-vllm")
    ascend_backend = AscendVllmBackend(ascend_cfg)
    ascend_res = ascend_backend.generate_batch(
        ["Hello world prompt", "Second batch prompt"],
        max_tokens=24,
        temperature=0.0,
        seed=42,
    )
    assert ascend_res.device_name == "Fake Ascend NPU"
    assert ascend_res.peak_memory_mb == pytest.approx(2048.0)
    assert len(ascend_res.items) == 2
