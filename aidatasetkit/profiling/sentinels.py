"""Missing values written as text, and numeric codes that stand for "unknown" (D-113).

Real exports rarely leave a cell empty when a value is unknown. They write
``?``, ``-``, ``null``, ``N/A`` or ``غير معروف`` in a text column, or a code
such as 97/98/99 or -1 in a numeric one. Read literally, a table full of them
has "no missing values", and a model learns the code as if it were a
measurement (a pregnancy code of 97 for every man).

What this module does: count the configured markers
(:attr:`~aidatasetkit.core.config.KitConfig.missing_value_markers`) per text
column, and look for configured codes
(:attr:`~aidatasetkit.core.config.KitConfig.sentinel_codes`) that sit far outside
an integer column's ordinary range. Both are reported as findings with counts.

What it does not do: rewrite a value. Only the caller decides that a marker or a
code means "missing" (``LoadOptions(na_values=...)``, the CLI's
``--na-values``, or an explicit replacement); the loader keeps text as text
(NEW-R6-001).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from aidatasetkit.core.types import ColumnKind, QualityIssue, Severity
from aidatasetkit.profiling.context import QualityContext

__all__ = [
    "check_missing_value_markers",
    "check_sentinel_codes",
    "marker_mask",
]

#: A code is reported only when at least this many rows carry it.
_MIN_CODE_ROWS = 5

#: ... and at least this share of the non-missing values.
_MIN_CODE_SHARE = 0.005

#: A positive code must be at least this many times the largest ordinary value.
_CODE_GAP_FACTOR = 2.0

#: Fewest distinct ordinary values a column needs before one value can stand
#: apart as a code; fewer, and every value is a level.
_MIN_ORDINARY_LEVELS = 4

#: A negative "code" on most rows is the column's ordinary value.
_MAX_CODE_SHARE = 0.5

#: Most markers listed by name in one message.
_LISTED = 5


def marker_mask(values: pd.Series, markers: Iterable[str]) -> pd.Series:
    """Boolean mask of the cells whose trimmed, case-folded text is a marker.

    Missing cells are ``False``: they are already missing. Non-text cells are
    compared through their text form, so ``-`` stored in an object column with
    numbers is still found.
    """
    wanted = frozenset(markers)
    present = values.notna()
    mask = pd.Series(False, index=values.index)
    if not wanted or not bool(present.any()):
        return mask
    text = values[present].astype(str).str.strip().str.casefold()
    mask.loc[present] = text.isin(wanted).to_numpy()
    return mask


def _is_text_column(series: pd.Series) -> bool:
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_numeric_dtype(dtype):
        return False
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return False
    return bool(
        pd.api.types.is_string_dtype(dtype)
        or dtype == object
        or isinstance(dtype, pd.CategoricalDtype)
    )


def check_missing_value_markers(frame: pd.DataFrame, context: QualityContext) -> list[QualityIssue]:
    """Report text columns holding cells that usually mean "missing".

    The empty string is left to :func:`~aidatasetkit.profiling.checks.check_empty_strings`,
    which already reports it; every other configured marker is counted here.
    A column made only of markers is reported as entirely missing, not as a
    constant column.
    """
    markers = tuple(m for m in context.config.missing_value_markers if m)
    if not markers:
        return []
    issues: list[QualityIssue] = []
    rows = context.profile.row_count
    for profile in context.profile.column_profiles:
        column = profile.name
        if column not in frame.columns or not profile.count:
            continue
        series = frame[column]
        if not _is_text_column(series):
            continue
        mask = marker_mask(series, markers)
        hits = int(mask.sum())
        if not hits:
            continue
        found = series[mask].astype(str).str.strip()
        counts = found.value_counts()
        named = ", ".join(f"{value!r} x{int(n)}" for value, n in counts.head(_LISTED).items())
        share = hits / float(rows) if rows else 0.0
        missing = profile.missing_count + hits
        entirely = hits == profile.count
        issues.append(
            QualityIssue(
                code="possible_missing_value_markers",
                severity=Severity.WARNING,
                column=column,
                requires_review=True,
                message=(
                    f"Column {column!r} has {hits} cell(s) ({share:.1%} of rows) holding "
                    f"text that usually means a missing value ({named}). Counted with "
                    f"the {profile.missing_count} empty cell(s), {missing} value(s) "
                    f"({missing / float(rows) if rows else 0.0:.1%}) are probably missing"
                    + ("; every non-empty cell is such a marker." if entirely else ".")
                ),
                details={
                    "marker_count": hits,
                    "marker_ratio": share,
                    "markers": {str(k): int(v) for k, v in counts.items()},
                    "missing_count_with_markers": missing,
                    "all_values_are_markers": entirely,
                },
                recommendation=(
                    "If these cells mean 'unknown', read them as missing: "
                    "LoadOptions(na_values=(...)) or the CLI's --na-values. "
                    "If they are a real answer, keep them and nothing changes."
                ),
                affected_row_count=hits,
                affected_row_ratio=share,
            )
        )
    return issues


def _integer_valued(values: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(values)) and np.all(np.floor(values) == values))


def check_sentinel_codes(frame: pd.DataFrame, context: QualityContext) -> list[QualityIssue]:
    """Report numeric codes (97/98/99, 999, -1...) that sit outside a column's range.

    A configured positive code is reported for an integer-valued column when
    at least :data:`_MIN_CODE_ROWS` rows and :data:`_MIN_CODE_SHARE` of the
    values carry it *and* it is at least twice the largest value that is not a
    code: ``PREGNANT`` in {1, 2, 97, 98} is reported, an age column running
    from 0 to 110 is not. A negative code is reported when every other value is
    zero or more. The whole column is scanned (one ``isin`` per column).
    """
    codes = tuple(context.config.sentinel_codes)
    if not codes:
        return []
    issues: list[QualityIssue] = []
    for profile in context.profile.column_profiles:
        column = profile.name
        if profile.detected_kind is not ColumnKind.NUMERIC or column not in frame.columns:
            continue
        if context.is_reserved(column) and column != context.target:
            continue
        series = frame[column]
        if pd.api.types.is_bool_dtype(series.dtype):
            continue
        try:
            values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype="float64")
        except (TypeError, ValueError):
            continue
        if values.size < _MIN_CODE_ROWS or not _integer_valued(values):
            continue
        is_code = np.isin(values, codes)
        if not bool(is_code.any()) or bool(is_code.all()):
            continue
        ordinary = values[~is_code]
        # {-1, 1} labels and {-1, 0, 1} scores: below zero, the "code" is one of
        # a few real levels unless the column has a real range (Gate 8, W11).
        few_levels = np.unique(ordinary).size < _MIN_ORDINARY_LEVELS
        found: dict[str, int] = {}
        for code in codes:
            count = int(np.sum(values == code))
            if count < _MIN_CODE_ROWS or count < _MIN_CODE_SHARE * values.size:
                continue
            if code >= 0:
                apart = code >= _CODE_GAP_FACTOR * max(float(ordinary.max()), 1.0)
            else:
                # Below zero the column needs a real range of ordinary values
                # (so -1 in {-1, 0, 1} is a level), and the code cannot be most rows.
                apart = (
                    float(ordinary.min()) >= 0.0
                    and not few_levels
                    and count <= _MAX_CODE_SHARE * values.size
                )
            if apart:
                found[f"{code:g}"] = count
        if not found:
            continue
        total = sum(found.values())
        share = total / float(values.size)
        listed = ", ".join(f"{code} x{count}" for code, count in found.items())
        issues.append(
            QualityIssue(
                code="possible_sentinel_codes",
                severity=Severity.WARNING,
                column=column,
                requires_review=True,
                message=(
                    f"Column {column!r} holds the code(s) {listed} ({share:.1%} of its "
                    f"values) far outside its ordinary range ({ordinary.min():g} to "
                    f"{ordinary.max():g}). Codes like these usually mean 'unknown' or "
                    "'not applicable'; read as numbers they look like real, extreme "
                    "values and the column is not reported as missing."
                ),
                details={
                    "codes": found,
                    "code_count": total,
                    "code_ratio": share,
                    "ordinary_min": float(ordinary.min()),
                    "ordinary_max": float(ordinary.max()),
                },
                recommendation=(
                    "Check the data dictionary. If the codes mean unknown, replace them "
                    "with missing values before modelling (or keep them as a separate "
                    "category deliberately). Nothing has been changed."
                ),
                affected_row_count=total,
                affected_row_ratio=share,
            )
        )
    return issues
