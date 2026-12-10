"""Public-info LLM inference benchmark kit for CUDA vLLM, Ascend vLLM, and CPU stub."""

from ascendbench._version import __version__
from ascendbench.config import BenchmarkConfig, ConfigError, load_config
from ascendbench.manifest import RunManifest, prompt_suite_digest
from ascendbench.metrics import SummaryRow, aggregate_records

__all__ = [
    "BenchmarkConfig",
    "ConfigError",
    "RunManifest",
    "SummaryRow",
    "__version__",
    "aggregate_records",
    "load_config",
    "prompt_suite_digest",
]
