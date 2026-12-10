"""Tests for run manifests, greedy-decode agreement, and the public model zoo."""

from __future__ import annotations

from pathlib import Path

import pytest

from ascendbench.accuracy import (
    AccuracyError,
    CompletionRow,
    compare_completions,
    load_completions,
)
from ascendbench.backends import create_backend
from ascendbench.cli import main
from ascendbench.config import BenchmarkConfig, ConfigError, load_config
from ascendbench.manifest import build_run_manifest, compare_manifests, prompt_suite_digest
from ascendbench.prompts import get_prompt_suite
from ascendbench.runner import run_benchmark

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_prompt_suite_digest_is_stable_and_sensitive() -> None:
    suite = get_prompt_suite()
    first = prompt_suite_digest(suite)
    second = prompt_suite_digest(suite)
    assert first == second
    assert len(first) == 64
    mutated = list(suite)
    mutated[0] = type(suite[0])(
        id=suite[0].id,
        category=suite[0].category,
        text=suite[0].text + " extra",
        language=suite[0].language,
    )
    assert prompt_suite_digest(mutated) != first


def test_run_writes_manifest_and_identical_cpu_stub_outputs(tmp_path: Path) -> None:
    cfg_a = load_config(REPO_ROOT / "configs" / "qwen-tiny.yaml").with_overrides(
        batch_sizes=[1, 2],
        max_tokens=16,
        output_dir=tmp_path / "a",
    )
    cfg_b = cfg_a.with_overrides(output_dir=tmp_path / "b")
    art_a = run_benchmark(cfg_a, save_outputs=True)
    art_b = run_benchmark(cfg_b, save_outputs=True)

    assert art_a.manifest_path.is_file()
    assert art_a.outputs_jsonl_path is not None
    left = load_completions(art_a.outputs_jsonl_path)
    right = load_completions(art_b.outputs_jsonl_path)
    report = compare_completions(left, right)
    assert report.paired_prompts == len(left)
    assert report.exact_match_rate == 1.0
    assert report.mean_sequence_ratio == 1.0

    notes = compare_manifests(
        build_run_manifest(
            cfg_a, get_prompt_suite(cfg_a.categories), device_name="offline-synthetic"
        ),
        build_run_manifest(
            cfg_b, get_prompt_suite(cfg_b.categories), device_name="offline-synthetic"
        ),
    )
    assert notes == []


def test_check_accuracy_cli_and_mismatch_detection(tmp_path: Path) -> None:
    left = tmp_path / "left.jsonl"
    right = tmp_path / "right.jsonl"
    left.write_text(
        '{"prompt_id":"short-01","category":"short","iteration":0,"batch_size":1,'
        '"output_text":"abcde","output_tokens":5}\n',
        encoding="utf-8",
    )
    right.write_text(
        '{"prompt_id":"short-01","category":"short","iteration":0,"batch_size":1,'
        '"output_text":"abXYZ","output_tokens":5}\n',
        encoding="utf-8",
    )
    assert main(["check-accuracy", str(left), str(right)]) == 0
    report = compare_completions(load_completions(left), load_completions(right))
    assert report.exact_match_rate == 0.0
    assert report.mean_prefix_match_chars == 2.0

    with pytest.raises(AccuracyError, match="not found"):
        load_completions(tmp_path / "missing.jsonl")


def test_create_backend_cpu_stub_and_unknown() -> None:
    cfg = BenchmarkConfig.from_dict(
        {
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "backend": "cpu-stub",
            "batch": 1,
            "max_tokens": 8,
        }
    )
    backend = create_backend(cfg)
    assert backend.name == "cpu-stub"
    backend.close()
    with pytest.raises(ConfigError):
        cfg.with_overrides(backend="not-a-backend")  # type: ignore[arg-type]


def test_compare_manifests_reports_input_mismatches() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "qwen-tiny.yaml")
    prompts = get_prompt_suite(cfg.categories)
    left = build_run_manifest(cfg, prompts, device_name="offline-synthetic")
    right = build_run_manifest(
        cfg.with_overrides(max_tokens=8, batch_sizes=[1]),
        prompts,
        device_name="offline-synthetic",
    )
    notes = compare_manifests(left, right)
    assert any("max_tokens" in n for n in notes)
    assert any("batch_sizes" in n for n in notes)


def test_model_zoo_yaml_files_load() -> None:
    zoo_dir = REPO_ROOT / "configs" / "zoo"
    files = sorted(zoo_dir.glob("*.yaml"))
    assert len(files) >= 3
    for path in files:
        cfg = load_config(path)
        assert cfg.backend == "cpu-stub"
        assert "/" in cfg.model_id
        assert cfg.max_tokens >= 1


def test_completion_row_key_and_empty_compare() -> None:
    row = CompletionRow(
        prompt_id="p",
        category="short",
        iteration=0,
        batch_size=1,
        output_text="hi",
        output_tokens=1,
    )
    assert row.key == ("p", "short", 0, 1)
    with pytest.raises(AccuracyError, match="overlapping"):
        compare_completions(
            [row],
            [
                CompletionRow(
                    prompt_id="other",
                    category="short",
                    iteration=0,
                    batch_size=1,
                    output_text="hi",
                    output_tokens=1,
                )
            ],
        )
    with pytest.raises(AccuracyError, match="Duplicate completion key"):
        compare_completions([row, row], [row])
