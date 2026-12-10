"""Unified runner configuration schema and YAML loader."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import yaml

BackendName = Literal["cuda-vllm", "ascend-vllm", "cpu-stub"]

VALID_BACKENDS: tuple[BackendName, ...] = ("cuda-vllm", "ascend-vllm", "cpu-stub")
VALID_CATEGORIES: tuple[str, ...] = ("short", "long", "code", "multilingual")
VALID_DTYPES: tuple[str, ...] = ("auto", "float16", "bfloat16", "float32")

_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?$")


class ConfigError(ValueError):
    """Raised when a benchmark configuration file or dictionary is invalid."""


def _require_int(value: Any, field_name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            f"Invalid '{field_name}': expected integer >= {minimum}, got {type(value).__name__}."
        )
    if value < minimum:
        raise ConfigError(f"Invalid '{field_name}': must be >= {minimum}, got {value}.")
    return value


def _parse_batch_sizes(raw: Any) -> tuple[int, ...]:
    if raw is None:
        raise ConfigError("Missing required field 'batch' (int or list of positive ints).")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return (_require_int(raw, "batch", minimum=1),)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if len(raw) == 0:
            raise ConfigError("Invalid 'batch': batch list cannot be empty.")
        parsed: list[int] = []
        for item in raw:
            val = _require_int(item, "batch", minimum=1)
            if val not in parsed:
                parsed.append(val)
        return tuple(parsed)
    raise ConfigError("Invalid 'batch': expected positive integer or list of positive integers.")


@dataclass(frozen=True)
class BenchmarkConfig:
    """Validated runner settings shared across cuda-vllm, ascend-vllm, and cpu-stub."""

    model_id: str
    backend: BackendName
    batch_sizes: tuple[int, ...]
    max_tokens: int
    categories: tuple[str, ...] = VALID_CATEGORIES
    warmup_iters: int = 1
    repeat: int = 2
    temperature: float = 0.0
    dtype: str = "auto"
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    max_model_len: int | None = None
    seed: int = 42
    output_dir: Path = Path("outputs")
    prompts_file: Path | None = None

    @property
    def batch(self) -> int | list[int]:
        if len(self.batch_sizes) == 1:
            return self.batch_sizes[0]
        return list(self.batch_sizes)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        base_dir: Path | None = None,
    ) -> BenchmarkConfig:
        if not isinstance(data, Mapping):
            raise ConfigError("Configuration root must be a YAML mapping/dictionary.")

        raw_model = data.get("model_id")
        if not isinstance(raw_model, str) or not raw_model.strip():
            raise ConfigError("Missing or empty required string field 'model_id'.")
        model_id = raw_model.strip()
        if not _MODEL_ID_RE.match(model_id) or ".." in model_id:
            raise ConfigError(
                f"Invalid 'model_id' ({model_id!r}): must be a public Hugging Face repo ID "
                "such as 'Qwen/Qwen2.5-0.5B-Instruct' with no local paths or credentials."
            )

        raw_backend = data.get("backend")
        if raw_backend not in VALID_BACKENDS:
            allowed = ", ".join(VALID_BACKENDS)
            raise ConfigError(
                f"Invalid 'backend' ({raw_backend!r}): must be one of [{allowed}]."
            )

        if "batch" in data and "batch_sizes" in data:
            raise ConfigError("Specify either 'batch' or 'batch_sizes', not both.")
        raw_batch = data.get("batch") if "batch" in data else data.get("batch_sizes")
        batch_sizes = _parse_batch_sizes(raw_batch)

        max_tokens = _require_int(data.get("max_tokens"), "max_tokens", minimum=1)
        warmup_iters = _require_int(data.get("warmup_iters", 1), "warmup_iters", minimum=0)
        repeat = _require_int(data.get("repeat", 2), "repeat", minimum=1)
        tensor_parallel_size = _require_int(
            data.get("tensor_parallel_size", 1), "tensor_parallel_size", minimum=1
        )
        seed = _require_int(data.get("seed", 42), "seed", minimum=0)

        raw_temp = data.get("temperature", 0.0)
        if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)) or raw_temp < 0.0:
            raise ConfigError("Invalid 'temperature': must be a float >= 0.0.")
        temperature = float(raw_temp)

        dtype = str(data.get("dtype", "auto"))
        if dtype not in VALID_DTYPES:
            allowed_dtypes = ", ".join(VALID_DTYPES)
            raise ConfigError(f"Invalid 'dtype' ({dtype!r}): must be one of [{allowed_dtypes}].")

        raw_mem = data.get("gpu_memory_utilization", 0.9)
        if (
            isinstance(raw_mem, bool)
            or not isinstance(raw_mem, (int, float))
            or not (0.0 < float(raw_mem) <= 1.0)
        ):
            raise ConfigError("Invalid 'gpu_memory_utilization': must be in (0.0, 1.0].")
        gpu_memory_utilization = float(raw_mem)

        raw_max_len = data.get("max_model_len")
        max_model_len = (
            None
            if raw_max_len is None
            else _require_int(raw_max_len, "max_model_len", minimum=1)
        )

        prompts_file: Path | None = None
        if data.get("prompts_file") is not None:
            raw_pf = str(data["prompts_file"]).strip()
            if not raw_pf:
                raise ConfigError("Invalid 'prompts_file': path cannot be empty.")
            pf_path = Path(raw_pf)
            if not pf_path.is_absolute() and base_dir is not None:
                pf_path = (base_dir / pf_path).resolve()
            prompts_file = pf_path

        raw_categories = data.get("categories", VALID_CATEGORIES)
        if not isinstance(raw_categories, Sequence) or isinstance(raw_categories, (str, bytes)):
            raise ConfigError("Invalid 'categories': expected a non-empty list of category names.")
        categories = tuple(str(c).strip() for c in raw_categories if str(c).strip())
        if not categories:
            raise ConfigError("Invalid 'categories': category list cannot be empty.")
        if prompts_file is None:
            unknown = [c for c in categories if c not in VALID_CATEGORIES]
            if unknown:
                allowed_cats = ", ".join(VALID_CATEGORIES)
                raise ConfigError(
                    f"Unknown built-in prompt categories {unknown}: allowed [{allowed_cats}]."
                )

        raw_out = data.get("output_dir", "outputs")
        if not isinstance(raw_out, str) or not raw_out.strip():
            raise ConfigError("Invalid 'output_dir': expected non-empty directory path.")
        output_dir = Path(raw_out.strip())

        return cls(
            model_id=model_id,
            backend=raw_backend,
            batch_sizes=batch_sizes,
            max_tokens=max_tokens,
            categories=categories,
            warmup_iters=warmup_iters,
            repeat=repeat,
            temperature=temperature,
            dtype=dtype,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            seed=seed,
            output_dir=output_dir,
            prompts_file=prompts_file,
        )

    def with_overrides(
        self,
        *,
        backend: str | None = None,
        batch_sizes: Sequence[int] | None = None,
        max_tokens: int | None = None,
        output_dir: Path | str | None = None,
    ) -> BenchmarkConfig:
        updates: dict[str, Any] = {}
        if backend is not None:
            if backend not in VALID_BACKENDS:
                allowed = ", ".join(VALID_BACKENDS)
                raise ConfigError(f"Invalid backend override {backend!r}: allowed [{allowed}].")
            updates["backend"] = backend
        if batch_sizes is not None:
            updates["batch_sizes"] = _parse_batch_sizes(list(batch_sizes))
        if max_tokens is not None:
            updates["max_tokens"] = _require_int(max_tokens, "max_tokens", minimum=1)
        if output_dir is not None:
            updates["output_dir"] = Path(output_dir)
        return replace(self, **updates)


def load_config(path: str | Path) -> BenchmarkConfig:
    """Load and validate a YAML runner configuration file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ConfigError(f"Configuration file not found: {cfg_path}")
    try:
        raw_text = cfg_path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML in {cfg_path}: {exc}") from exc
    if parsed is None:
        raise ConfigError(f"Configuration file is empty: {cfg_path}")
    return BenchmarkConfig.from_dict(parsed, base_dir=cfg_path.parent)
