"""Unit tests for BenchmarkConfig schema validation and YAML loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ascendbench.config import BenchmarkConfig, ConfigError, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_default_qwen_tiny_yaml() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "qwen-tiny.yaml")
    assert cfg.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert cfg.backend == "cpu-stub"
    assert cfg.batch_sizes == (1, 2, 4, 8)
    assert cfg.batch == [1, 2, 4, 8]
    assert cfg.max_tokens == 64
    assert set(cfg.categories) == {"short", "long", "code", "multilingual"}


def test_scalar_and_duplicate_batch_parsing() -> None:
    single = BenchmarkConfig.from_dict(
        {
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "backend": "cpu-stub",
            "batch": 4,
            "max_tokens": 32,
        }
    )
    assert single.batch_sizes == (4,)
    assert single.batch == 4

    deduped = BenchmarkConfig.from_dict(
        {
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "backend": "cpu-stub",
            "batch_sizes": [1, 4, 4, 8],
            "max_tokens": 32,
        }
    )
    assert deduped.batch_sizes == (1, 4, 8)


def test_invalid_backend_rejected() -> None:
    with pytest.raises(ConfigError, match="Invalid 'backend'"):
        BenchmarkConfig.from_dict(
            {
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "backend": "tpu-custom",
                "batch": 1,
                "max_tokens": 32,
            }
        )


@pytest.mark.parametrize(
    "bad_model_id",
    [
        "",
        "   ",
        "../local/weights",
        "https://token:secret@huggingface.co/org/model",
        "org/model/extra/slash",
    ],
)
def test_invalid_model_id_rejected(bad_model_id: str) -> None:
    with pytest.raises(ConfigError, match="model_id"):
        BenchmarkConfig.from_dict(
            {
                "model_id": bad_model_id,
                "backend": "cpu-stub",
                "batch": 1,
                "max_tokens": 32,
            }
        )


@pytest.mark.parametrize(
    ("overrides", "err_match"),
    [
        ({"batch": 0}, "batch"),
        ({"batch": []}, "empty"),
        ({"batch": True}, "batch"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": False}, "max_tokens"),
        ({"repeat": 0}, "repeat"),
        ({"warmup_iters": -1}, "warmup_iters"),
        ({"temperature": -0.5}, "temperature"),
        ({"gpu_memory_utilization": 0.0}, "gpu_memory_utilization"),
        ({"gpu_memory_utilization": 1.2}, "gpu_memory_utilization"),
        ({"dtype": "int3"}, "dtype"),
    ],
)
def test_invalid_numeric_and_enum_fields_rejected(
    overrides: dict[str, Any],
    err_match: str,
) -> None:
    base: dict[str, Any] = {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "backend": "cpu-stub",
        "batch": 2,
        "max_tokens": 32,
    }
    base.update(overrides)
    with pytest.raises(ConfigError, match=err_match):
        BenchmarkConfig.from_dict(base)


def test_ambiguous_batch_keys_and_unknown_categories_rejected() -> None:
    with pytest.raises(ConfigError, match="not both"):
        BenchmarkConfig.from_dict(
            {
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "backend": "cpu-stub",
                "batch": 1,
                "batch_sizes": [1, 2],
                "max_tokens": 32,
            }
        )

    with pytest.raises(ConfigError, match="Unknown built-in prompt categories"):
        BenchmarkConfig.from_dict(
            {
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "backend": "cpu-stub",
                "batch": 1,
                "max_tokens": 32,
                "categories": ["short", "private-eval"],
            }
        )


def test_with_overrides_and_missing_yaml_handling(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "qwen-tiny-cuda.yaml")
    overridden = cfg.with_overrides(
        backend="cpu-stub",
        batch_sizes=[2, 4],
        max_tokens=16,
        output_dir=tmp_path / "custom-out",
    )
    assert cfg.backend == "cuda-vllm"
    assert overridden.backend == "cpu-stub"
    assert overridden.batch_sizes == (2, 4)
    assert overridden.max_tokens == 16
    assert overridden.output_dir == tmp_path / "custom-out"

    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")

    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text("# comment only\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="empty"):
        load_config(empty_yaml)
