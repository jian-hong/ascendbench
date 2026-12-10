"""Greedy-decode agreement checks across two JSONL completion dumps."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


class AccuracyError(ValueError):
    """Raised when completion dumps cannot be compared."""


@dataclass(frozen=True)
class CompletionRow:
    """One saved completion for a prompt identity (id + category + iteration)."""

    prompt_id: str
    category: str
    iteration: int
    batch_size: int
    output_text: str
    output_tokens: int

    @property
    def key(self) -> tuple[str, str, int, int]:
        return (self.prompt_id, self.category, self.iteration, self.batch_size)


@dataclass(frozen=True)
class PairScore:
    """Per-prompt agreement between two backends."""

    prompt_id: str
    category: str
    iteration: int
    batch_size: int
    exact_match: bool
    prefix_match_chars: int
    sequence_ratio: float


@dataclass(frozen=True)
class AccuracyReport:
    """Aggregate greedy-decode agreement between two JSONL dumps."""

    left_path: str
    right_path: str
    paired_prompts: int
    exact_match_rate: float
    mean_prefix_match_chars: float
    mean_sequence_ratio: float
    pairs: list[PairScore]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_completions(path: Path) -> list[CompletionRow]:
    """Load JSONL produced by ``ascendbench run --save-outputs``."""
    if not path.is_file():
        raise AccuracyError(f"Completions file not found: {path}")
    rows: list[CompletionRow] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise AccuracyError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        if not isinstance(obj, dict):
            raise AccuracyError(f"Line {line_no} of {path} must be a JSON object.")
        try:
            rows.append(
                CompletionRow(
                    prompt_id=str(obj["prompt_id"]),
                    category=str(obj["category"]),
                    iteration=int(obj.get("iteration", 0)),
                    batch_size=int(obj.get("batch_size", 1)),
                    output_text=str(obj.get("output_text", "")),
                    output_tokens=int(obj.get("output_tokens", 0)),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise AccuracyError(
                f"Line {line_no} of {path} is missing required fields: {exc}"
            ) from exc
    if not rows:
        raise AccuracyError(f"Completions file {path} contained no rows.")
    return rows


def _common_prefix_len(left: str, right: str) -> int:
    limit = min(len(left), len(right))
    idx = 0
    while idx < limit and left[idx] == right[idx]:
        idx += 1
    return idx


def score_pair(left: CompletionRow, right: CompletionRow) -> PairScore:
    """Score one aligned pair of completions."""
    return PairScore(
        prompt_id=left.prompt_id,
        category=left.category,
        iteration=left.iteration,
        batch_size=left.batch_size,
        exact_match=left.output_text == right.output_text,
        prefix_match_chars=_common_prefix_len(left.output_text, right.output_text),
        sequence_ratio=round(SequenceMatcher(None, left.output_text, right.output_text).ratio(), 4),
    )


def _index_unique_keys(
    rows: Sequence[CompletionRow],
    *,
    source: str,
) -> dict[tuple[str, str, int, int], CompletionRow]:
    """Map completion keys to rows, failing if a dump contains duplicates."""
    indexed: dict[tuple[str, str, int, int], CompletionRow] = {}
    for row in rows:
        if row.key in indexed:
            raise AccuracyError(f"Duplicate completion key {row.key} in {source}")
        indexed[row.key] = row
    return indexed


def compare_completions(
    left_rows: Sequence[CompletionRow],
    right_rows: Sequence[CompletionRow],
    *,
    left_path: str = "left.jsonl",
    right_path: str = "right.jsonl",
) -> AccuracyReport:
    """Align rows by (prompt_id, category, iteration, batch_size) and score them."""
    left_map = _index_unique_keys(left_rows, source=left_path)
    right_map = _index_unique_keys(right_rows, source=right_path)
    shared = sorted(set(left_map) & set(right_map))
    if not shared:
        raise AccuracyError("No overlapping prompt keys between the two completion dumps.")

    pairs = [score_pair(left_map[key], right_map[key]) for key in shared]
    exact = sum(1 for p in pairs if p.exact_match)
    return AccuracyReport(
        left_path=left_path,
        right_path=right_path,
        paired_prompts=len(pairs),
        exact_match_rate=round(exact / len(pairs), 4),
        mean_prefix_match_chars=round(sum(p.prefix_match_chars for p in pairs) / len(pairs), 2),
        mean_sequence_ratio=round(sum(p.sequence_ratio for p in pairs) / len(pairs), 4),
        pairs=pairs,
    )
