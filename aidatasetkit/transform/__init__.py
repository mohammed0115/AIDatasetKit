"""General-purpose tabular transformations (not model preprocessing).

G3-W1 provides the execution foundation and one vertical-slice operation
(``select_columns``). Further table operations land in later G3 waves.
"""

from aidatasetkit.transform.executor import apply_transform
from aidatasetkit.transform.types import (
    SELECT_COLUMNS,
    TransformLimits,
    TransformOperation,
    TransformResult,
    select_columns_operation,
)

__all__ = [
    "SELECT_COLUMNS",
    "TransformLimits",
    "TransformOperation",
    "TransformResult",
    "apply_transform",
    "select_columns_operation",
]
