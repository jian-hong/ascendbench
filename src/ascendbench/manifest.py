"""Reproducibility lockfile: SHA-256 of the resolved prompt suite and run parameters."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ascendbench._version import __version__
from ascendbench.config import BenchmarkConfig
from ascendbench.prompts import PromptCase


def prompt_suite_digest(prompts: Sequence[PromptCase]) -> str:
    """Return a SHA-256 hex digest of prompt id, category, language, and text."""
    hasher = hashlib.sha256()
    for case in prompts:
        payload = f"{case.id}\0{case.category}\0{case.language}\0{case.text}\n"
        hasher.update(payload.encode("utf-8"))
    return hasher.hexdigest()


@dataclass(frozen=True)
class RunManifest:
    """Locked inputs for a single benchmark run, written beside CSV and Markdown reports."""

    schema_version: int
    generated_at_utc: str
    package_version: str
    python_version: str
    platform: str
    model_id: str
    backend: str
    device_name: str
    batch_sizes: list[int]
    max_tokens: int
    categories: list[str]
    warmup_iters: int
    repeat: int
    temperature: float
    seed: int
    prompt_count: int
    prompt_suite_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, path: Path) -> RunManifest:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            schema_version=int(data["schema_version"]),
            generated_at_utc=str(data["generated_at_utc"]),
            package_version=str(data["package_version"]),
            python_version=str(data["python_version"]),
            platform=str(data["platform"]),
            model_id=str(data["model_id"]),
            backend=str(data["backend"]),
            device_name=str(data["device_name"]),
            batch_sizes=[int(x) for x in data["batch_sizes"]],
            max_tokens=int(data["max_tokens"]),
            categories=[str(x) for x in data["categories"]],
            warmup_iters=int(data["warmup_iters"]),
            repeat=int(data["repeat"]),
            temperature=float(data["temperature"]),
            seed=int(data["seed"]),
            prompt_count=int(data["prompt_count"]),
            prompt_suite_sha256=str(data["prompt_suite_sha256"]),
        )


def build_run_manifest(
    config: BenchmarkConfig,
    prompts: Sequence[PromptCase],
    *,
    device_name: str,
    generated_at_utc: str | None = None,
) -> RunManifest:
    """Assemble a lockfile from the resolved config and prompt suite."""
    return RunManifest(
        schema_version=1,
        generated_at_utc=generated_at_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        package_version=__version__,
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        model_id=config.model_id,
        backend=config.backend,
        device_name=device_name,
        batch_sizes=list(config.batch_sizes),
        max_tokens=config.max_tokens,
        categories=list(config.categories),
        warmup_iters=config.warmup_iters,
        repeat=config.repeat,
        temperature=config.temperature,
        seed=config.seed,
        prompt_count=len(prompts),
        prompt_suite_sha256=prompt_suite_digest(prompts),
    )


def compare_manifests(left: RunManifest, right: RunManifest) -> list[str]:
    """Return human-readable mismatch notes for fields that affect comparability."""
    notes: list[str] = []
    if left.prompt_suite_sha256 != right.prompt_suite_sha256:
        notes.append(
            "prompt_suite_sha256 differs "
            f"({left.prompt_suite_sha256[:12]}... vs {right.prompt_suite_sha256[:12]}...)"
        )
    if left.max_tokens != right.max_tokens:
        notes.append(f"max_tokens differs ({left.max_tokens} vs {right.max_tokens})")
    if left.model_id != right.model_id:
        notes.append(f"model_id differs ({left.model_id} vs {right.model_id})")
    if left.temperature != right.temperature:
        notes.append(f"temperature differs ({left.temperature} vs {right.temperature})")
    if left.seed != right.seed:
        notes.append(f"seed differs ({left.seed} vs {right.seed})")
    if left.batch_sizes != right.batch_sizes:
        notes.append(f"batch_sizes differs ({left.batch_sizes} vs {right.batch_sizes})")
    return notes
