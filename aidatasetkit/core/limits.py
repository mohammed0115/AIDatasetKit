"""One resource budget for every layer (ADK-12).

Each layer has its own limits object -- :class:`~aidatasetkit.ingestion.IngestionLimits`,
:class:`~aidatasetkit.transform.TransformLimits`,
:class:`~aidatasetkit.trends.TemporalLimits` and others -- because each guards
different work. Their row, column, cell and byte budgets are the same question,
though, and loading then transforming a 1M-row table used to mean raising three
objects by hand. :class:`KitLimits` states those shared budgets once.

Every entry point that takes a layer's limits object also takes a
:class:`KitLimits`; it is converted with the matching method (``ingestion()``,
``transform()``, ``temporal()``, ...). Budgets a layer has and :class:`KitLimits`
does not (a forecast horizon, a JSON nesting depth) keep that layer's default,
and can be set through the method's keyword overrides. The layer objects keep
working unchanged.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from aidatasetkit.core.arguments import require_instance
from aidatasetkit.core.exceptions import ConfigurationError

__all__ = ["KitLimits", "resolve_limits"]

T = TypeVar("T")

_DEFAULT_ROWS = 1_000_000
_DEFAULT_COLUMNS = 1_000
_DEFAULT_CELLS = 10_000_000
_DEFAULT_SOURCE_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class KitLimits:
    """Row, column, cell and source-byte budgets shared by every layer.

    The defaults equal every layer's own defaults, so ``KitLimits()`` changes
    nothing. ``None`` disables a budget in every layer it reaches.

    Attributes:
        max_rows: Rows a table may have (ingestion rows and JSON records,
            transform, temporal, discovery and multi-value input rows).
        max_columns: Columns a table may have.
        max_cells: ``rows x columns`` a table may have.
        max_source_bytes: Bytes a source file may have (ingestion only).

    Example:
        >>> limits = KitLimits.for_shape(rows=2_000_000, columns=30)
        >>> limits.max_cells
        60000000
        >>> load_table(path, limits=limits)            # doctest: +SKIP
        >>> apply_transform(frame, op, limits=limits)  # doctest: +SKIP
    """

    max_rows: int | None = _DEFAULT_ROWS
    max_columns: int | None = _DEFAULT_COLUMNS
    max_cells: int | None = _DEFAULT_CELLS
    max_source_bytes: int | None = _DEFAULT_SOURCE_BYTES

    def __post_init__(self) -> None:
        for name in ("max_rows", "max_columns", "max_cells", "max_source_bytes"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
            ):
                raise ConfigurationError(
                    f"KitLimits.{name} must be a positive integer or None, got {value!r}."
                )

    @classmethod
    def for_shape(cls, rows: int, columns: int, *, bytes_per_cell: int = 32) -> KitLimits:
        """Budgets for a table of ``rows`` x ``columns``, never below the defaults.

        ``max_source_bytes`` allows ``bytes_per_cell`` bytes per cell (32 covers
        ordinary CSV text with room to spare); raise it for long text fields.
        """
        for name, value in (
            ("rows", rows),
            ("columns", columns),
            ("bytes_per_cell", bytes_per_cell),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ConfigurationError(f"{name} must be a positive integer, got {value!r}.")
        return cls(
            max_rows=max(rows, _DEFAULT_ROWS),
            max_columns=max(columns, _DEFAULT_COLUMNS),
            max_cells=max(rows * columns, _DEFAULT_CELLS),
            max_source_bytes=max(rows * columns * bytes_per_cell, _DEFAULT_SOURCE_BYTES),
        )

    def to_dict(self) -> dict[str, int | None]:
        return dataclasses.asdict(self)

    # ------------------------------------------------------------ conversions

    def to(self, kind: type[T], **overrides: Any) -> T:
        """This budget as a layer's limits object, e.g. ``kit.to(IngestionLimits)``.

        ``kind`` is one of ``IngestionLimits``, ``TransformLimits``,
        ``TemporalLimits``, ``DiscoveryLimits``, ``MultiValueLimits`` or
        ``FlattenLimits``; ``overrides`` set layer-only budgets. Resolved by
        class name so that ``core`` imports no layer (architecture boundary).
        A disabled (``None``) row budget keeps the multi-value and flatten
        defaults, which have no "off" setting.
        """
        builder = _CONVERSIONS.get(kind.__name__)
        if builder is None:
            raise ConfigurationError(
                f"KitLimits cannot be converted to {kind.__name__}; supported: "
                + ", ".join(sorted(_CONVERSIONS))
                + "."
            )
        return kind(**{**builder(self), **overrides})

    def _table(self) -> dict[str, Any]:
        return {
            "max_rows": self.max_rows,
            "max_columns": self.max_columns,
            "max_cells": self.max_cells,
        }


def _ingestion(kit: KitLimits) -> dict[str, Any]:
    return {
        "max_source_bytes": kit.max_source_bytes,
        "max_rows": kit.max_rows,
        "max_columns": kit.max_columns,
        "max_cells": kit.max_cells,
        "max_records": kit.max_rows,
    }


#: Field values per layer limits class, by class name (no import of any layer).
_CONVERSIONS: dict[str, Callable[[KitLimits], dict[str, Any]]] = {
    "IngestionLimits": _ingestion,
    "TransformLimits": lambda kit: kit._table(),
    "TemporalLimits": lambda kit: kit._table(),
    "DiscoveryLimits": lambda kit: {"max_rows": kit.max_rows, "max_cells": kit.max_cells},
    "MultiValueLimits": lambda kit: {} if kit.max_rows is None else {"max_rows": kit.max_rows},
    "FlattenLimits": lambda kit: {} if kit.max_rows is None else {"max_records": kit.max_rows},
}


def resolve_limits(limits: object, kind: type[T], *, name: str = "limits") -> T:
    """The layer's limits: its default for None, converted from :class:`KitLimits`.

    Anything else must already be a ``kind`` and is returned as is; a wrong
    type is refused exactly as before (``ValidationTypeError``).
    """
    if limits is None:
        return kind()
    if isinstance(limits, KitLimits):
        return limits.to(kind)
    return require_instance(limits, kind, name=name)
