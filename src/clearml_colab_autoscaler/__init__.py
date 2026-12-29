"""ClearML CloudDriver plugin and Colab GPU pool autoscaler."""

from .config import ColabAccountConfig
from .dataset_cache import (
    DatasetCache,
    DatasetSpec,
    HydrationResult,
    InsufficientDiskSpaceError,
    declare_datasets,
    ensure_datasets,
)
from .migration import MigrationHelper

__version__ = "0.10.0"

__all__ = [
    "DatasetCache",
    "DatasetSpec",
    "HydrationResult",
    "ColabAccountConfig",
    "InsufficientDiskSpaceError",
    "MigrationHelper",
    "declare_datasets",
    "ensure_datasets",
    "__version__",
]
