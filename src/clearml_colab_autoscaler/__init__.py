"""ClearML CloudDriver plugin and Colab GPU pool autoscaler."""

from .dataset_cache import (
    DatasetCache,
    DatasetSpec,
    HydrationResult,
    InsufficientDiskSpaceError,
    declare_datasets,
    ensure_datasets,
)
from .migration import MigrationHelper

__version__ = "0.4.0"

__all__ = [
    "DatasetCache",
    "DatasetSpec",
    "HydrationResult",
    "InsufficientDiskSpaceError",
    "MigrationHelper",
    "declare_datasets",
    "ensure_datasets",
    "__version__",
]
