"""Public prompt suite covering short, long, code, and multilingual categories."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ascendbench.config import VALID_CATEGORIES, ConfigError


@dataclass(frozen=True)
class PromptCase:
    """Single prompt entry used to evaluate inference backends identically."""

    id: str
    category: str
    text: str
    language: str = "en"


BUILTIN_PROMPTS: tuple[PromptCase, ...] = (
    # Short factual and conceptual prompts
    PromptCase(
        id="short-01",
        category="short",
        text="State the worst-case time and space complexity of binary search on a sorted array.",
    ),
    PromptCase(
        id="short-02",
        category="short",
        text=(
            "Explain the difference between HTTP 401 Unauthorized and HTTP 403 Forbidden "
            "in two concise sentences."
        ),
    ),
    PromptCase(
        id="short-03",
        category="short",
        text="Compute the transpose of the 2x3 matrix [[1, 2, 3], [4, 5, 6]].",
    ),
    PromptCase(
        id="short-04",
        category="short",
        text="List three practical trade-offs between TCP and UDP transport protocols.",
    ),
    # Long context technical reasoning prompts (public CS literature only)
    PromptCase(
        id="long-01",
        category="long",
        text=(
            "Consider a five-node Raft consensus cluster where Node A is the leader in term 4 "
            "and has appended log entries 11 through 14 locally, replicating entries 11 and 12 "
            "to a majority before a network partition isolates Node A with only Node B. "
            "Nodes C, D, and E elect Node C as leader in term 5 and commit entries 11 through 15. "
            "When the partition heals, trace step by step how Node A reconciles its divergent "
            "uncommitted suffix, why committed entries are never overwritten, and how ReadIndex "
            "avoids serving stale reads without writing a new log entry."
        ),
    ),
    PromptCase(
        id="long-02",
        category="long",
        text=(
            "Autoregressive transformer serving stores per-token key and value tensors across "
            "layers. Under contiguous virtual memory pre-allocation sized to max_seq_len, "
            "internal fragmentation wastes memory whenever requests finish early, while external "
            "fragmentation arises across heterogeneous request lengths. Based on public paged "
            "attention designs in open-source serving engines, explain how fixed-size KV block "
            "tables eliminate external fragmentation, bound internal waste to the final block, "
            "and enable copy-on-write prefix sharing across shared system prompts."
        ),
    ),
    PromptCase(
        id="long-03",
        category="long",
        text=(
            "Using the Roofline performance model, compare the arithmetic intensity (FLOPs per "
            "byte transferred from high-bandwidth memory) of transformer prefill versus single-"
            "token autoregressive decode at batch size 1 and batch size 32. Explain why decode "
            "at small batch sizes is typically memory-bandwidth bound rather than compute bound, "
            "and identify the batch size threshold expression in terms of peak FLOP/s and memory "
            "bandwidth where matrix multiplication transitions to the compute roof."
        ),
    ),
    PromptCase(
        id="long-04",
        category="long",
        text=(
            "A hospital scheduling database runs under Multi-Version Concurrency Control (MVCC) "
            "with Snapshot Isolation. At least one on-call clinician must remain scheduled per "
            "shift. Two clinicians concurrently query the shift roster, observe two clinicians "
            "on duty, and each update their own row to go off call in separate transactions. "
            "Explain why Snapshot Isolation permits this write skew anomaly without raising a "
            "write-write conflict, and compare Serializable Snapshot Isolation (SSI) against "
            "explicit SELECT FOR UPDATE locking to prevent it."
        ),
    ),
    # Code generation prompts
    PromptCase(
        id="code-01",
        category="code",
        text=(
            "Write a thread-safe Python 3.11 TokenBucket rate limiter class using "
            "time.monotonic() and threading.Lock with type annotations and a short usage example."
        ),
    ),
    PromptCase(
        id="code-02",
        category="code",
        text=(
            "Implement a bottom-up iterative merge_sort(values: list[int]) -> list[int] function "
            "in Python that runs in O(n log n) time without recursion."
        ),
    ),
    PromptCase(
        id="code-03",
        category="code",
        text=(
            "Write an ANSI SQL query using ROW_NUMBER() OVER (...) to return the top 2 highest-"
            "latency requests per service_name in the past 24 hours from table "
            "request_logs(id, service_name, latency_ms, created_at)."
        ),
    ),
    PromptCase(
        id="code-04",
        category="code",
        text=(
            "Implement a generic LRUCache class in Python with O(1) get and put operations "
            "backed by collections.OrderedDict, including edge-case handling for capacity < 1."
        ),
    ),
    # Multilingual public prompts (ZH, ES, FR, JA)
    PromptCase(
        id="multi-01",
        category="multilingual",
        language="zh",
        text="请简要解释 UTF-8 变长字符编码的工作原理，以及它为什么向后兼容 ASCII 编码。",
    ),
    PromptCase(
        id="multi-02",
        category="multilingual",
        language="es",
        text=(
            "Explica como funciona una tabla hash y compara el manejo de colisiones mediante "
            "encadenamiento separado frente a direccionamiento abierto."
        ),
    ),
    PromptCase(
        id="multi-03",
        category="multilingual",
        language="fr",
        text=(
            "Expliquez la difference entre la concurrence et le parallelisme dans les systemes "
            "d'exploitation modernes avec un exemple concret."
        ),
    ),
    PromptCase(
        id="multi-04",
        category="multilingual",
        language="ja",
        text=(
            "IEEE 754 倍精度浮動小数点数において 0.1 + 0.2 が厳密に "
            "0.3 と等しくならない理由を説明してください。"
        ),
    ),
)


def load_custom_prompts(path: Path) -> list[PromptCase]:
    """Load custom prompts from a JSONL file with keys {id, category, text, [language]}."""
    if not path.is_file():
        raise ConfigError(f"Custom prompts file not found: {path}")
    cases: list[PromptCase] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ConfigError(f"Line {line_no} of {path} must be a JSON object.")
        pid = str(obj.get("id", f"custom-{line_no:02d}")).strip()
        cat = str(obj.get("category", "")).strip()
        txt = str(obj.get("text", "")).strip()
        lang = str(obj.get("language", "en")).strip() or "en"
        if not cat or not txt:
            raise ConfigError(
                f"Line {line_no} of {path} must define non-empty 'category' and 'text'."
            )
        cases.append(PromptCase(id=pid, category=cat, text=txt, language=lang))
    if not cases:
        raise ConfigError(f"Custom prompts file {path} contained no prompt entries.")
    return cases


def get_prompt_suite(
    categories: Sequence[str] | None = None,
    prompts_file: Path | None = None,
) -> list[PromptCase]:
    """Return benchmark prompts filtered by category order."""
    source = list(BUILTIN_PROMPTS) if prompts_file is None else load_custom_prompts(prompts_file)
    selected_categories = list(VALID_CATEGORIES if categories is None else categories)
    filtered = [p for p in source if p.category in selected_categories]
    if not filtered:
        raise ConfigError(
            f"No prompts matched requested categories {selected_categories}."
        )
    return filtered


def build_batch(
    prompts: Sequence[PromptCase],
    batch_size: int,
    iteration: int = 0,
) -> list[PromptCase]:
    """Construct a deterministic prompt batch of length batch_size by cycling prompts."""
    if not prompts:
        raise ValueError("Cannot build a batch from an empty prompt sequence.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    offset = (iteration * batch_size) % len(prompts)
    return [prompts[(offset + idx) % len(prompts)] for idx in range(batch_size)]
