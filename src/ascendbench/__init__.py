"""Public-info LLM inference benchmark kit for CUDA vLLM, Ascend vLLM, and CPU stub."""

from ascendbench.config import BenchmarkConfig, ConfigError, load_config
from ascendbench.metrics import SummaryRow, aggregate_records

__version__ = "0.1.0"

__all__ = [
    "BenchmarkConfig",
    "ConfigError",
    "SummaryRow",
    "__version__",
    "aggregate_records",
    "load_config",
]
