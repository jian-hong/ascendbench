"""Unit tests for prompt suite loading and statistical metric aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ascendbench.backends.cpu_stub import estimate_tokens
from ascendbench.config import ConfigError
from ascendbench.metrics import SampleRecord, aggregate_records
from ascendbench.prompts import build_batch, get_prompt_suite


def test_builtin_prompt_suite_covers_all_required_categories() -> None:
    suite = get_prompt_suite()
    by_cat: dict[str, list[int]] = {}
    for case in suite:
        by_cat.setdefault(case.category, []).append(estimate_tokens(case.text))

    assert set(by_cat) == {"short", "long", "code", "multilingual"}
    for cat, counts in by_cat.items():
        assert len(counts) >= 3, f"Expected multiple prompts for {cat}"
    assert min(by_cat["long"]) > max(by_cat["short"])


def test_custom_jsonl_prompts_and_validation(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "custom.jsonl"
    entries = [
        {"id": "c1", "category": "domain", "text": "Explain cosine similarity."},
        {
            "id": "c2",
            "category": "domain",
            "text": "Define softmax normalization.",
            "language": "en",
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(e) for e in entries), encoding="utf-8")

    loaded = get_prompt_suite(categories=["domain"], prompts_file=jsonl_path)
    assert [p.id for p in loaded] == ["c1", "c2"]

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text("{not-valid-json}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid JSON"):
        get_prompt_suite(categories=["domain"], prompts_file=bad_jsonl)


def test_build_batch_cycles_deterministically() -> None:
    short_prompts = get_prompt_suite(categories=["short"])
    batch = build_batch(short_prompts, batch_size=len(short_prompts) + 2, iteration=1)
    assert len(batch) == len(short_prompts) + 2
    assert batch == build_batch(short_prompts, batch_size=len(short_prompts) + 2, iteration=1)


def test_aggregate_records_batched_throughput_and_percentiles() -> None:
    # Batch of 4 concurrent requests taking 0.5s wall-clock total:
    # 4 * 50 = 200 output tokens in 0.5s -> 400.0 tokens/s (not 200 / 2.0s = 100).
    records = [
        SampleRecord(
            batch_call_id=1,
            model_id="Qwen/Qwen2.5-0.5B-Instruct",
            backend="cuda-vllm",
            device_name="NVIDIA T4",
            batch_size=4,
            iteration=0,
            category="short",
            prompt_id=f"short-0{idx}",
            prompt_tokens=20,
            output_tokens=50,
            batch_elapsed_s=0.5,
            ttft_ms=float(10 * idx),
            latency_ms=float(100 * idx),
            peak_memory_mb=1500.0 + idx * 100.0,
        )
        for idx in range(1, 5)
    ]

    summary = aggregate_records(records, include_categories=True)
    overall = next(r for r in summary if r.category == "all")

    assert overall.num_requests == 4
    assert overall.num_batches == 1
    assert overall.output_tokens_total == 200
    assert overall.tokens_per_sec == pytest.approx(400.0)
    assert overall.ttft_mean_ms == pytest.approx(25.0)
    assert overall.ttft_p50_ms == pytest.approx(25.0)
    assert overall.latency_p50_ms == pytest.approx(250.0)
    assert overall.latency_p95_ms == pytest.approx(385.0)
    assert overall.peak_memory_mb == pytest.approx(1900.0)


def test_aggregate_records_handles_missing_memory_and_mixed_batches() -> None:
    records = [
        SampleRecord(
            batch_call_id=1,
            model_id="Qwen/Qwen2.5-0.5B-Instruct",
            backend="cpu-stub",
            device_name="offline-synthetic",
            batch_size=2,
            iteration=0,
            category="short",
            prompt_id="short-01",
            prompt_tokens=15,
            output_tokens=40,
            batch_elapsed_s=1.0,
            ttft_ms=12.0,
            latency_ms=500.0,
            peak_memory_mb=None,
        ),
        SampleRecord(
            batch_call_id=1,
            model_id="Qwen/Qwen2.5-0.5B-Instruct",
            backend="cpu-stub",
            device_name="offline-synthetic",
            batch_size=2,
            iteration=0,
            category="code",
            prompt_id="code-01",
            prompt_tokens=30,
            output_tokens=60,
            batch_elapsed_s=1.0,
            ttft_ms=18.0,
            latency_ms=600.0,
            peak_memory_mb=None,
        ),
    ]
    rows = aggregate_records(records, include_categories=True)
    by_cat = {r.category: r for r in rows}

    assert by_cat["all"].peak_memory_mb is None
    assert by_cat["all"].tokens_per_sec == pytest.approx(100.0)
    assert by_cat["short"].tokens_per_sec == pytest.approx(80.0)
    assert by_cat["code"].tokens_per_sec == pytest.approx(120.0)


def test_aggregate_records_rejects_empty_or_invalid_measurements() -> None:
    with pytest.raises(ValueError, match="empty"):
        aggregate_records([])

    bad = SampleRecord(
        batch_call_id=1,
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        backend="cpu-stub",
        device_name="offline-synthetic",
        batch_size=1,
        iteration=0,
        category="short",
        prompt_id="short-01",
        prompt_tokens=10,
        output_tokens=10,
        batch_elapsed_s=0.0,
        ttft_ms=5.0,
        latency_ms=20.0,
    )
    with pytest.raises(ValueError, match="batch_elapsed_s"):
        aggregate_records([bad])
