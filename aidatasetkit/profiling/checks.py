"""Independent data-quality checks.

Every check is a plain function with the same signature::

    check(frame, context) -> list[QualityIssue]

That keeps them separate, individually testable, and easy to extend: a new check
is a new function added to :data:`DEFAULT_CHECKS`, not a new branch in a growing
conditional.

None of them modifies the frame. A check reports what it saw, why it is worth a
look, and what the analyst might do about it. Acting on the finding is the
analyst's decision, in every case without exception.

Findings that rest on a heuristic carry ``requires_review=True`` and a code
prefixed ``possible_``. Only two findings are stated as certain: an infinity in a
numeric column, and a feature that is exactly equal to the target.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from collections.abc import Callable, Hashable

import numpy as np
import pandas as pd

from aidatasetkit.core.decimals import inexact_decimal_count, is_decimal_column
from aidatasetkit.core.digits import PHONE_LIKE, has_non_ascii_digits, normalize_digits
from aidatasetkit.core.types import ColumnKind, QualityIssue, Severity, TaskType
from aidatasetkit.core.config import KitConfig
from aidatasetkit.profiling.context import QualityContext
from aidatasetkit.profiling.date_inference import is_strict_iso_column
from aidatasetkit.profiling.date_leakage import DateDifference, date_difference_leaks
from aidatasetkit.profiling.derived_leakage import (
    DerivedPair,
    evenly_spaced,
    product_ratio_pairs,
    rank_association,
    separation_auc,
)
from aidatasetkit.profiling.hygiene import (
    check_complementary_columns,
    check_duplicate_columns,
    check_implausible_years,
    check_mojibake,
    check_numeric_with_markup,
    check_one_to_one_columns,
    check_possible_date_text,
    check_rare_levels,
    check_url_and_free_text,
    is_url_or_free_text,
)
from aidatasetkit.profiling.sentinels import (
    check_missing_value_markers,
    check_sentinel_codes,
    marker_mask,
)
from aidatasetkit.statistics.bivariate import correlation

__all__ = [
    "Check",
    "DEFAULT_CHECKS",
    "check_missing_values",
    "check_missing_value_markers",
    "check_sentinel_codes",
    "check_duplicate_rows",
    "check_constant_columns",
    "check_near_constant_columns",
    "check_high_cardinality",
    "check_id_like_columns",
    "check_declared_id_uniqueness",
    "check_numeric_stored_as_text",
    "check_infinite_values",
    "check_decimal_precision",
    "check_outliers",
    "check_multicollinearity",
    "check_class_imbalance",
    "check_target_leakage",
    "check_zero_negative_values",
    "check_empty_strings",
    "check_domain_rules",
    "check_possible_date_text",
    "check_implausible_years",
    "check_duplicate_columns",
    "check_one_to_one_columns",
    "check_complementary_columns",
    "check_rare_levels",
    "check_url_and_free_text",
    "check_mojibake",
    "check_numeric_with_markup",
    "check_declared_post_outcome",
]

#: The contract every quality check follows.
Check = Callable[[pd.DataFrame, QualityContext], list[QualityIssue]]

#: Names suggesting a value recorded *after* the outcome it would predict.
#:
#: Bare ``score`` is deliberately absent: ``credit_score`` and ``exam_score`` are
#: ordinary pre-outcome features, and flagging every one of them would train the
#: analyst to ignore this check.
#:
#: The generic token ``target`` is absent too (01-L2, D-127): in ``min_target`` or
#: ``target_span_log10`` it is a domain word, not *this* target. A name refers to
#: the target only through the target's own name (``name_contains_target``, which
#: covers a target column that is itself called ``target``) or an outcome word.
_POST_OUTCOME_PATTERN = re.compile(
    r"(^|[^a-z])(outcome|result|resolution|final|closed|cancel(?:led|lation)?|"
    r"churn(?:ed)?|converted|conversion|repaid|refund(?:ed)?|settled|"
    r"label|ground_?truth|probability|prediction|predicted)([^a-z]|$)",
    re.IGNORECASE,
)

#: Suffixes suggesting a timestamp attached to an event that may follow the outcome.
_EVENT_TIME_PATTERN = re.compile(r"(_at|_date|_time|_timestamp|_ts)$", re.IGNORECASE)

#: A text value shaped like a code rather than a quantity, such as a ZIP code.
_LEADING_ZERO_PATTERN = re.compile(r"^[+-]?0\d")

#: Values inspected when testing whether text is really numeric.
_TEXT_SAMPLE_SIZE = 1000

#: Floor on a regression's unexplained variance when turning it into a variance
#: inflation factor. An exact linear dependency drives the unexplained share to
#: zero and the VIF to a mathematical infinity, which ``json.dumps`` would emit
#: as the non-standard ``Infinity`` token. The floor keeps every VIF finite --
#: and, at ``1 / 1e-10``, unmistakably large -- so the artifact stays strict JSON.
_MIN_UNEXPLAINED_VARIANCE = 1e-10

#: Most numeric columns the variance-inflation check will fit. The work is one
#: least-squares solve per column, each over every other column, so it grows with
#: the cube of the column count. Past this limit the check declines and says so
#: rather than run for an unbounded time on a wide frame.
_VIF_MAX_COLUMNS = 50

#: Most rows the variance-inflation check fits on. Beyond it an evenly spaced,
#: deterministic subset is used and the finding records how many rows that was.
#: Evenly spaced rather than the first rows: a frame sorted by time or by any
#: column would otherwise be judged on one end of itself.
_VIF_MAX_ROWS = 20_000

#: Most numeric columns the linear-dependence (rank) check examines when the
#: variance-inflation check declines. One thin SVD costs O(n * p**2); past this
#: many columns the rank check declines too, and says so.
_RANK_MAX_COLUMNS = 500

#: Most matrix cells (rows x columns) the rank check holds at once. Rows are an
#: evenly spaced deterministic subset when the complete rows exceed it; the
#: float64 matrix and its thin SVD factor stay near 16 MB each.
_RANK_MAX_CELLS = 2_000_000

#: Singular values below this fraction of the largest, after every column is
#: centred and scaled to unit length, count as a linear dependence. At 1e-7 the
#: matching variance inflation factor is of the order of 1e14: the dependence is
#: exact up to rounding (bins of a histogram that sum to one, a total next to
#: its parts), not a strong correlation.
_RANK_RELATIVE_TOLERANCE = 1e-7

#: Most column labels a linear-dependence finding lists.
_RANK_MAX_LISTED = 50


# --------------------------------------------------------------------------- #
# A. Missing values
# --------------------------------------------------------------------------- #


def check_missing_values(frame: pd.DataFrame, context: QualityContext) -> list[QualityIssue]:
    """Report columns that contain missing values. Nothing is filled."""
    issues: list[QualityIssue] = []
    threshold = context.config.missing_warning_threshold

    for profile in context.profile.column_profiles:
        if not profile.missing_count:
            continue
        severe = profile.missing_ratio > threshold
        issues.append(
            QualityIssue(
                code="missing_values",
                severity=Severity.WARNING if severe else Severity.INFO,
                column=profile.name,
                message=(
                    f"Column {profile.name!r} has {profile.missing_count} missing "
                    f"value(s) ({profile.missing_ratio:.1%} of rows)."
                ),
                details={
                    "missing_count": profile.missing_count,
                    "missing_ratio": profile.missing_ratio,
                    "threshold": threshold,
                },
                recommendation=(
                    "Decide on an imputation strategy, or confirm the values are "
                    "missing by design before modelling."
                ),
            )
        )
    return issues


# --------------------------------------------------------------------------- #
# B. Duplicate rows
# --------------------------------------------------------------------------- #


def check_duplicate_rows(frame: pd.DataFrame, context: QualityContext) -> list[QualityIssue]:
    """Report repeated rows. Nothing is dropped.

    When no full row repeats but the table has an identifier (declared, or a
    column profiled as id-like), the rows are compared again *without* it: a
    copy given a fresh id is still a copy (10-K1, D-117). That finding is
    ``possible_duplicates_behind_identifier``.
    """
    count = context.profile.duplicate_row_count
    if not count:
        return _duplicates_behind_identifier(frame, context)

    return [
        QualityIssue(
            code="duplicate_rows",
            severity=Severity.WARNING,
            column=None,
            message=(
                f"{count} row(s) repeat an earlier row "
                f"({context.profile.duplicate_row_ratio:.1%} of the dataset)."
            ),
            details={
                "duplicate_row_count": count,
                "duplicate_row_ratio": context.profile.duplicate_row_ratio,
            },
            recommendation=(
                "Confirm whether the repetition is genuine or an artefact of a "
                "join before deciding to keep or remove the rows."
            ),
        )
    ]


def _duplicates_behind_identifier(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    ids = [
        p.name for p in context.profile.column_profiles
        if p.name in frame.columns and (
            p.name == context.id_column
            or (p.is_id_like and not pd.api.types.is_float_dtype(frame[p.name].dtype))
        )
    ]
    rest = [c for c in frame.columns if c not in ids]
    if not ids or not rest:
        return []
    repeats = int(frame[rest].duplicated().sum())
    if not repeats:
        return []
    involved = int(frame[rest].duplicated(keep=False).sum())
    rows = max(len(frame), 1)
    return [
        QualityIssue(
            code="possible_duplicates_behind_identifier",
            severity=Severity.WARNING,
            column=None,
            requires_review=True,
            message=(
                f"{repeats} row(s) ({repeats / rows:.1%}) repeat an earlier row in every "
                f"column except the identifier(s) {[str(c) for c in ids]} ({involved} "
                "rows involved). The identifier makes them look unique; they may be the "
                "same record entered twice."
            ),
            details={
                "duplicate_row_count": repeats,
                "rows_involved": involved,
                "identifier_columns": [str(c) for c in ids],
            },
            recommendation=(
                "Check a few of these pairs. If they are the same record, keep one; if "
                "they are different records with equal values, keep both. Nothing has "
                "been removed."
            ),
            affected_row_count=involved,
            affected_row_ratio=involved / rows,
        )
    ]


# --------------------------------------------------------------------------- #
# C and D. Constant and near-constant columns
# --------------------------------------------------------------------------- #


def check_constant_columns(frame: pd.DataFrame, context: QualityContext) -> list[QualityIssue]:
    """Report columns holding a single value. Nothing is removed."""
    return [
        QualityIssue(
            code="constant_column",
            severity=Severity.WARNING,
            column=profile.name,
            message=(
                f"Column {profile.name!r} holds the single value "
                f"{profile.dominant_value!r} in every non-missing row, so it "
                "carries no information."
            ),
            details={
                "value": profile.dominant_value,
                "count": profile.count,
            },
            recommendation=(
                "A constant feature cannot contribute to a model. Confirm it is "
                "not the result of a filtering mistake upstream."
            ),
        )
        for profile in context.profile.column_profiles
        if profile.is_constant and not _only_markers(frame, profile.name, context)
    ]


def _only_markers(frame: pd.DataFrame, column: Hashable, context: QualityContext) -> bool:
    """Whether every non-missing cell is a missing-value marker (reported as missing)."""
    if column not in frame.columns:
        return False
    present = frame[column].dropna()
    markers = tuple(m for m in context.config.missing_value_markers if m)
    return bool(len(present)) and bool(marker_mask(present, markers).all())


def check_near_constant_columns(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report columns dominated by one value, using the configured threshold.

    The target is skipped when :func:`check_class_imbalance` reports it: the
    imbalance finding says the same in plain words (02-F8, D-124).
    """
    threshold = context.config.near_constant_threshold
    imbalance_reported = context.target is not None and bool(
        check_class_imbalance(frame, context)
    )
    return [
        QualityIssue(
            code="near_constant_column",
            severity=Severity.WARNING,
            column=profile.name,
            message=(
                f"Column {profile.name!r} holds the value {profile.dominant_value!r} "
                f"in {profile.dominant_ratio:.1%} of non-missing rows, at or above "
                f"the configured {threshold:.0%} threshold."
            ),
            details={
                "dominant_value": profile.dominant_value,
                "dominant_ratio": profile.dominant_ratio,
                "threshold": threshold,
                "unique_count": profile.unique_count,
            },
            recommendation=(
                "Very little variation is left to learn from. Check whether the "
                "rare values are meaningful or are data-entry noise."
            ),
        )
        for profile in context.profile.column_profiles
        if profile.is_near_constant
        and not (profile.name == context.target and imbalance_reported)
    ]


# --------------------------------------------------------------------------- #
# E. High-cardinality categorical columns
# --------------------------------------------------------------------------- #


def check_high_cardinality(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report label columns with many distinct values.

    This is a statement about encoding cost, not about identity. A column can be
    high-cardinality and still be a genuine feature; whether it also looks like an
    identifier is a separate finding from :func:`check_id_like_columns`.
    """
    threshold = context.config.high_cardinality_threshold
    return [
        QualityIssue(
            code="high_cardinality",
            severity=Severity.WARNING,
            column=profile.name,
            message=(
                f"Column {profile.name!r} has {profile.unique_count} distinct "
                f"values, above the configured threshold of {threshold}."
            ),
            details={
                "unique_count": profile.unique_count,
                "unique_ratio": profile.unique_ratio,
                "threshold": threshold,
                "also_id_like": profile.is_id_like,
            },
            recommendation=(
                "One-hot encoding would add one column per distinct value. "
                "Consider grouping rare categories or a different encoding."
            ),
        )
        for profile in context.profile.column_profiles
        if profile.is_high_cardinality and not context.is_reserved(profile.name)
        and not (profile.name in frame.columns and frame.columns.is_unique
                 and (is_url_or_free_text(frame[profile.name])
                      or is_strict_iso_column(frame[profile.name])))
    ]


# --------------------------------------------------------------------------- #
# F. Identifier-like columns
# --------------------------------------------------------------------------- #


def check_id_like_columns(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report columns that behave like record identifiers.

    Heuristic. The finding names the evidence it rests on and always asks for
    review; it never asserts that the column is an identifier.
    """
    issues: list[QualityIssue] = []

    for profile in context.profile.column_profiles:
        if not profile.is_id_like or context.is_reserved(profile.name):
            continue
        issues.append(
            QualityIssue(
                code="possible_id_like",
                severity=Severity.WARNING,
                column=profile.name,
                requires_review=True,
                message=(
                    f"Column {profile.name!r} may be a record identifier: "
                    f"{profile.unique_ratio:.1%} of its values are distinct and its "
                    "name or value structure resembles an identifier. This is a "
                    "heuristic and needs review."
                ),
                details={
                    "unique_count": profile.unique_count,
                    "unique_ratio": profile.unique_ratio,
                    "threshold": context.config.id_uniqueness_threshold,
                    "detected_kind": profile.detected_kind.value,
                },
                recommendation=(
                    "An identifier used as a feature lets a model memorise rows. "
                    "If this is an identifier, declare it as the id column rather "
                    "than a feature."
                ),
            )
        )
    return issues


def check_declared_id_uniqueness(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report a declared ``id_column`` whose values are missing or repeated (ADK-8).

    Not a heuristic: the caller said the column identifies rows, and a repeated
    or missing identifier contradicts that. Reported as a warning that needs a
    decision, since a duplicated key silently multiplies rows in a later join.
    The finding carries counts only, never the repeated values.
    """
    column = context.id_column
    if column is None or column not in frame.columns:
        return []
    series = frame[column]
    present = series.dropna()
    missing = int(len(series) - len(present))
    duplicated_rows = int(present.duplicated(keep="first").sum())
    if not missing and not duplicated_rows:
        return []
    repeated_values = int(present[present.duplicated(keep=False)].nunique())
    rows = len(series)
    parts = []
    if duplicated_rows:
        parts.append(
            f"{repeated_values} value(s) repeat, adding {duplicated_rows} row(s) "
            "beyond the first occurrence"
        )
    if missing:
        parts.append(f"{missing} row(s) have no identifier")
    return [
        QualityIssue(
            code="id_column_not_unique",
            severity=Severity.WARNING,
            column=column,
            requires_review=True,
            message=(
                f"Declared id column {column!r} does not identify rows uniquely: "
                + "; ".join(parts)
                + "."
            ),
            details={
                "repeated_value_count": repeated_values,
                "duplicate_row_count": duplicated_rows,
                "missing_count": missing,
                "row_count": rows,
            },
            recommendation=(
                "Find out why identifiers repeat or are missing before joining or "
                "deduplicating; a repeated key multiplies rows in a join."
            ),
            affected_row_count=duplicated_rows + missing,
            affected_row_ratio=(float(duplicated_rows + missing) / rows if rows else 0.0),
        )
    ]


# --------------------------------------------------------------------------- #
# G. Numeric values stored as text
# --------------------------------------------------------------------------- #


def _storage_phrase(values: pd.Series) -> str:
    """How the column holds its values, truthfully (NEW-R6-004).

    Numbers held in an ``object`` column (no string among the inspected values)
    are not "stored as text"; the finding keeps its code, so preprocessing is
    unchanged, but the message says what is actually there.
    """
    if pd.api.types.is_string_dtype(values.dtype) and values.dtype != object:
        return "stored as text"
    if any(isinstance(value, str) for value in values):
        return "stored as text"
    return "stored as Python objects, not a numeric dtype,"


def check_numeric_stored_as_text(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report text columns whose values are mostly numbers.

    Fires when at least ``config.numeric_text_ratio_threshold`` of the non-missing
    values parse as numbers. At the default of 0.75 that includes columns holding
    a few textual sentinels such as ``"unknown"`` among otherwise numeric values,
    which is the common real-world shape.

    Columns whose values carry leading zeros are exempt. A postal code such as
    ``"02134"`` parses as a number but is not one, and converting it would destroy
    the value. Nothing is converted here regardless.

    Columns holding a phone-like value (a ``+`` and 8 to 15 digits) are exempt
    for the same reason: as a number it loses its ``+`` (ADK-7).

    Values written with Arabic-Indic or Eastern Arabic-Indic digits count as
    numbers here, and the finding says how many there are
    (``non_ascii_digit_count``): pandas does not read them, so a plain cast
    would turn them into missing values; ``cast_columns(...,
    normalize_digits=True)`` reads them (ADK-1).

    Inspection is bounded to the first 1000 non-missing values per column, so the
    cost is independent of dataset height.
    """
    issues: list[QualityIssue] = []
    threshold = context.config.numeric_text_ratio_threshold

    for profile in context.profile.column_profiles:
        if profile.detected_kind is not ColumnKind.CATEGORICAL or not profile.count:
            continue

        present = frame[profile.name].dropna()
        # Missing-value markers ('?', '-', 'null', ...) are missing, not text that
        # failed to parse: they do not count against the numeric share (D-113).
        markers = marker_mask(present, context.config.missing_value_markers)
        marker_count = int(markers.sum())
        values = present[~markers].head(_TEXT_SAMPLE_SIZE)
        if values.empty:
            continue
        stored = _storage_phrase(values)
        sample = values.astype(str)

        arabic = sample.map(has_non_ascii_digits).astype(bool)
        arabic_count = int(arabic.sum())
        parsed = pd.to_numeric(
            sample.map(normalize_digits) if arabic_count else sample, errors="coerce"
        )
        numeric_ratio = float(parsed.notna().sum()) / float(len(sample))
        if numeric_ratio < threshold:
            continue

        leading_zeros = int(sample.str.match(_LEADING_ZERO_PATTERN).sum())
        if leading_zeros:
            continue
        if bool(sample.str.fullmatch(PHONE_LIKE.pattern).any()):
            continue
        arabic_parsed = int((arabic & parsed.notna()).sum())

        non_numeric = sorted({str(value) for value in sample[parsed.isna()]})[:5]
        coercible = numeric_ratio >= context.config.numeric_text_coerce_ratio
        if coercible and len(present) - marker_count > len(sample):
            # Auto-conversion (D-112) discards every value that fails to parse,
            # so it is decided on the whole column, never on its first rows:
            # numbers first and text after would otherwise pass (Gate 8, W11).
            whole = present[~markers].astype(str)
            whole_parsed = pd.to_numeric(
                whole.map(normalize_digits) if arabic_count else whole, errors="coerce"
            )
            whole_ratio = float(whole_parsed.notna().sum()) / float(len(whole))
            coercible = whole_ratio >= context.config.numeric_text_coerce_ratio
        issues.append(
            QualityIssue(
                code="possible_numeric_stored_as_text",
                severity=Severity.WARNING,
                column=profile.name,
                requires_review=True,
                message=(
                    f"Column {profile.name!r} is {stored} but "
                    f"{numeric_ratio:.1%} of the inspected values parse as numbers."
                    + (
                        f" {arabic_parsed} of them are written with Arabic-Indic "
                        "digits, which a plain numeric cast turns into missing "
                        "values; cast with normalize_digits=True."
                        if arabic_parsed
                        else ""
                    )
                ),
                details={
                    "numeric_ratio": numeric_ratio,
                    "non_ascii_digit_count": arabic_parsed,
                    "threshold": threshold,
                    "inspected_values": int(len(sample)),
                    "non_numeric_examples": non_numeric,
                    "pandas_dtype": profile.pandas_dtype,
                    "missing_marker_count": marker_count,
                    "coercible": coercible,
                    "coerce_ratio": context.config.numeric_text_coerce_ratio,
                },
                recommendation=(
                    (
                        "Training converts this column to numbers on its own, because "
                        f"at least {context.config.numeric_text_coerce_ratio:.0%} of the "
                        "values parse; the rest become missing and the run says so. "
                        "Convert it yourself to decide what those values mean."
                    )
                    if coercible else
                    "If these are measurements, convert the column to a numeric "
                    "dtype yourself. The library does not convert it for you, "
                    "because the non-numeric values would silently become missing."
                ),
            )
        )
    return issues


# --------------------------------------------------------------------------- #
# H. Infinite values
# --------------------------------------------------------------------------- #


def check_infinite_values(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report infinities in numeric columns. Nothing is replaced.

    This is one of only two error-level findings: an infinity is a measurement,
    not a heuristic, and it breaks scaling, imputation, and most estimators.
    """
    return [
        QualityIssue(
            code="infinite_values",
            severity=Severity.ERROR,
            column=profile.name,
            message=(
                f"Column {profile.name!r} contains {profile.infinite_count} "
                "infinite value(s), which pandas does not count as missing."
            ),
            details={
                "infinite_count": profile.infinite_count,
                "count": profile.count,
            },
            recommendation=(
                "Infinities survive imputation and break scaling and most "
                "estimators. Decide whether they represent a division by zero, a "
                "sentinel, or a genuine overflow before continuing."
            ),
        )
        for profile in context.profile.column_profiles
        if profile.infinite_count
    ]


# --------------------------------------------------------------------------- #
# I. Outlier candidates
# --------------------------------------------------------------------------- #


def check_outliers(frame: pd.DataFrame, context: QualityContext) -> list[QualityIssue]:
    """Report values outside the Tukey fences. Nothing is removed or clipped.

    The rule is ``Q1 - k * IQR`` to ``Q3 + k * IQR`` with ``k`` from the
    configuration. Reported at info level on purpose: this rule flags roughly
    0.7 percent of any normally distributed sample by construction, so raising it
    as a warning would bury genuine warnings under routine tail behaviour.

    Columns are skipped when the interquartile range is zero, when fewer than four
    finite values are present, or when the column is constant -- in each case the
    fences carry no information.

    A column whose finite values all lie in ``[0, 1]`` (a proportion, a share,
    one bin of a normalised histogram, often zero-inflated) is reported with
    ``requires_review=False`` and ``details["bounded_unit_interval"] = True``
    (D-070). On such a scale the fences describe skew, not error: a fence below
    0 can never be crossed, and the upper fence of a mostly-zero share sits far
    inside the valid range, so every ordinary non-zero share would ask for a
    decision. The reported fences are clipped to ``[0, 1]``; the Tukey values
    are kept as ``tukey_lower`` and ``tukey_upper``. Only the unit interval is
    recognised; a percentage on ``[0, 100]`` is treated as any other column.
    """
    issues: list[QualityIssue] = []
    multiplier = context.config.outlier_iqr_multiplier
    classes = _outlier_classes(frame, context)

    for profile in context.profile.column_profiles:
        if profile.detected_kind is not ColumnKind.NUMERIC or profile.numeric is None:
            continue
        if profile.is_constant or profile.count < 4:
            continue

        summary = profile.numeric
        if summary.iqr is None or summary.q25 is None or summary.q75 is None:
            continue
        if summary.iqr == 0.0:
            continue

        lower = summary.q25 - multiplier * summary.iqr
        upper = summary.q75 + multiplier * summary.iqr

        values = frame[profile.name].to_numpy(dtype="float64", na_value=np.nan)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue

        outlier_count = int(np.count_nonzero((finite < lower) | (finite > upper)))
        if not outlier_count:
            continue

        bounded = bool(finite.min() >= 0.0 and finite.max() <= 1.0)
        details: dict[str, object] = {
            "outlier_count": outlier_count,
            "outlier_ratio": outlier_count / finite.size,
            "lower_bound": float(max(lower, 0.0)) if bounded else float(lower),
            "upper_bound": float(min(upper, 1.0)) if bounded else float(upper),
            "q25": summary.q25,
            "q75": summary.q75,
            "iqr": summary.iqr,
            "multiplier": multiplier,
        }
        if bounded:
            details["bounded_unit_interval"] = True
            details["tukey_lower"] = float(lower)
            details["tukey_upper"] = float(upper)
            message = (
                f"Column {profile.name!r} lies in [0, 1] and has {outlier_count} "
                f"value(s) outside the Tukey fences, clipped to that range: "
                f"[{details['lower_bound']:.4g}, {details['upper_bound']:.4g}] "
                f"({outlier_count / finite.size:.1%} of finite values). On a "
                "bounded scale this describes skew, not error; not flagged for "
                "review."
            )
            recommendation = (
                "A proportion or share is often zero-inflated; values far from "
                "the bulk are still valid shares. Review them only if a share "
                "should not reach these values."
            )
        else:
            message = (
                f"Column {profile.name!r} has {outlier_count} value(s) outside "
                f"the Tukey fences [{lower:.4g}, {upper:.4g}] "
                f"({outlier_count / finite.size:.1%} of finite values)."
            )
            recommendation = (
                "These are candidates, not errors. Extreme values are often "
                "the most informative rows; inspect them before deciding."
            )
        explained = (
            None if classes is None or profile.name == context.target
            else _class_conditional_outliers(values, classes, lower, upper, multiplier)
        )
        if explained is not None and explained[0] * 3 <= explained[1]:
            details["explained_by_target"] = True
            details["outside_own_class_fences"] = explained[0]
            message += (
                f" Only {explained[0]} of these {explained[1]} lie outside the "
                f"fences of their own {context.target!r} class: the column is a "
                "mixture of class regimes, and the pooled fences describe the "
                "mixture, not errors."
            )

        issues.append(
            QualityIssue(
                code="possible_outliers",
                severity=Severity.INFO,
                column=profile.name,
                requires_review=not bounded,
                message=message,
                details=details,
                recommendation=recommendation,
            )
        )
    return issues


def _outlier_classes(frame: pd.DataFrame, context: QualityContext) -> np.ndarray | None:
    """Class codes of a categorical target (-1 where missing), else ``None``."""
    target = context.target
    if target is None or target not in frame.columns or not frame.columns.is_unique:
        return None
    series = frame[target]
    if not _is_class_target(series, context):
        return None
    codes, _ = pd.factorize(series, use_na_sentinel=True)
    return np.asarray(codes)


def _class_conditional_outliers(
    values: np.ndarray, classes: np.ndarray, lower: float, upper: float, multiplier: float
) -> tuple[int, int] | None:
    """How many pooled outliers also fall outside their own class's fences (03-M3).

    Returns ``(outside own fences, pooled outliers)`` over rows with a finite
    value and a known class, or ``None`` when no such outlier exists. A class
    with fewer than four values has no fences, and its outliers count as
    unexplained.
    """
    known = np.isfinite(values) & (classes >= 0)
    x, c = values[known], classes[known]
    pooled = (x < lower) | (x > upper)
    total = int(np.count_nonzero(pooled))
    if not total:
        return None
    outside = 0
    for code in np.unique(c[pooled]):
        own = x[c == code]
        flagged = x[(c == code) & pooled]
        if own.size < 4:
            outside += int(flagged.size)
            continue
        q25, q75 = np.quantile(own, [0.25, 0.75])
        iqr = q75 - q25
        low, high = q25 - multiplier * iqr, q75 + multiplier * iqr
        outside += int(np.count_nonzero((flagged < low) | (flagged > high)))
    return outside, total


# --------------------------------------------------------------------------- #
# J. Multicollinearity among numeric features
# --------------------------------------------------------------------------- #


def check_multicollinearity(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report numeric features whose variation is largely redundant with the rest.

    For each eligible numeric feature, an ordinary least-squares fit against
    every *other* eligible feature gives an R-squared; the variance inflation
    factor is ``1 / (1 - R-squared)``. A VIF of 1 means the feature carries
    information none of the others do. A VIF at or above the configured
    threshold -- 10 by convention -- means most of its variance is already
    present elsewhere in the feature set.

    The fit is solved with :func:`numpy.linalg.lstsq`, not by inverting a
    correlation matrix. Matrix inversion is the textbook shortcut for VIF, but
    on nearly dependent columns it is numerically unstable enough to return a
    large *negative* number where the true value is a large positive one --
    floating-point cancellation in the inverse, not a property of the data.
    A least-squares solve degrades smoothly instead, including on a feature
    that is an exact linear combination of the others.

    Constant, infinite-valued, and non-numeric columns are excluded before the
    fit. Each already has its own check, and a constant column would make every
    fit singular for a reason that has nothing to do with multicollinearity.
    Rows with a missing value in any eligible column are excluded from this fit
    only; nothing is imputed and the frame is not modified.

    Fewer than two eligible columns, or no more rows than columns after the
    exclusions, leaves nothing to compare, and the check reports nothing rather
    than fit a regression with no degrees of freedom left to test it.

    The cost is bounded. More than ``_VIF_MAX_COLUMNS`` eligible columns and the
    check declines with an informational finding naming the count, instead of
    running a cubic amount of work; more than ``_VIF_MAX_ROWS`` complete rows and
    an evenly spaced deterministic subset is fitted, recorded in the finding.

    Each column is centred and divided by its largest absolute deviation before
    the fit. A VIF is invariant to the scale of every column, so this changes no
    answer, and it keeps values near ``1e300`` from overflowing to infinity when
    squared. A column whose values cannot be represented as finite float64 at all
    -- a Python integer beyond its range, say -- is left out of the fit, since no
    number computed from it would mean anything.
    """
    candidates = [
        profile.name
        for profile in context.feature_profiles
        if profile.detected_kind in (ColumnKind.NUMERIC, ColumnKind.BOOLEAN)
        and not profile.is_constant
        and not profile.infinite_count
    ]
    if len(candidates) > _VIF_MAX_COLUMNS:
        return [
            _multicollinearity_not_assessed(len(candidates)),
            *_linear_dependence(frame, candidates),
        ]

    converted: dict[Hashable, np.ndarray] = {}
    for column in candidates:
        values = _as_finite_float(frame[column])
        if values is not None:
            converted[column] = values
    columns = list(converted)
    if len(columns) < 2:
        return []

    raw = np.column_stack([converted[column] for column in columns])
    complete = raw[~np.isnan(raw).any(axis=1)]
    available_rows = len(complete)
    if available_rows > _VIF_MAX_ROWS:
        positions = np.linspace(0, available_rows - 1, _VIF_MAX_ROWS).round().astype("int64")
        complete = complete[positions]
    if len(complete) <= len(columns):
        return []

    matrix = _centred_and_bounded(complete)
    threshold = context.config.multicollinearity_vif_threshold
    issues: list[QualityIssue] = []

    for position, column in enumerate(columns):
        measured = _variance_inflation(matrix, position)
        if measured is None:
            continue
        r_squared, vif = measured
        if vif < threshold:
            continue
        issues.append(
            QualityIssue(
                code="possible_multicollinearity",
                severity=Severity.WARNING,
                column=column,
                requires_review=True,
                message=(
                    f"Column {column!r} has a variance inflation factor of "
                    f"{vif:.3g} against the other numeric features, at or above "
                    f"the configured threshold of {threshold:.3g}. Most of its "
                    "variation is redundant with features already in the set."
                ),
                details={
                    "vif": vif,
                    "threshold": threshold,
                    "r_squared": r_squared,
                    "other_numeric_features": [name for name in columns if name != column],
                    "rows_used": int(len(complete)),
                    "rows_available": int(available_rows),
                },
                recommendation=_MULTICOLLINEARITY_RECOMMENDATION,
            )
        )
    return issues


_MULTICOLLINEARITY_RECOMMENDATION = (
    "High collinearity does not hurt a model's predictions by "
    "itself, but it destabilises coefficients in linear models "
    "and makes per-feature importance unreliable. Consider "
    "dropping or combining one of the correlated features if "
    "you need to interpret coefficients."
)


def _variance_inflation(matrix: np.ndarray, position: int) -> tuple[float, float] | None:
    """``(r_squared, vif)`` of column ``position`` against the others, or None.

    Extracted unchanged from :func:`check_multicollinearity` (ARCH-010, R4-C):
    the same operations in the same order, so every value is bit-identical.
    None means "not measured" (zero or non-finite total variance, or a
    non-finite unexplained share) and is never written as a VIF.
    """
    target_values = matrix[:, position]
    predictors = np.delete(matrix, position, axis=1)
    design = np.column_stack([np.ones(len(predictors)), predictors])

    coefficients, _, _, _ = np.linalg.lstsq(design, target_values, rcond=None)
    residuals = target_values - design @ coefficients

    total_variance = float(np.sum((target_values - target_values.mean()) ** 2))
    if not np.isfinite(total_variance) or total_variance == 0.0:
        return None

    unexplained = float(np.sum(residuals**2)) / total_variance
    if not np.isfinite(unexplained):
        # Never reached on centred, bounded data; kept so that a NaN can only
        # ever mean "not measured" and never be written as a VIF.
        return None
    r_squared = min(max(1.0 - unexplained, 0.0), 1.0)
    vif = 1.0 / max(1.0 - r_squared, _MIN_UNEXPLAINED_VARIANCE)
    return r_squared, vif


def _as_finite_float(series: pd.Series) -> np.ndarray | None:
    """The column as float64 with gaps as NaN, or ``None`` if it cannot be.

    ``None`` is returned when a value does not fit in a float64 at all (a Python
    integer beyond its range raises ``OverflowError`` on conversion) or converts
    to an infinity. Such a column has no finite number to contribute, and letting
    one infinity into the matrix would turn every fit it touches into NaN.
    Nullable dtypes are converted with their missing values as NaN, so a gap is
    excluded row-wise like any other.
    """
    try:
        values = series.to_numpy(dtype="float64", na_value=np.nan)
    except (OverflowError, TypeError, ValueError):
        return None
    if np.isinf(values).any():
        return None
    return values


def _centred_and_bounded(matrix: np.ndarray) -> np.ndarray:
    """Bring every column into ``[-1, 1]``, then centre it, then rescale it.

    The first division comes before any sum: taking the mean of values near
    ``1e308`` would itself overflow to infinity. After it every value is at most
    1 in magnitude, so neither the mean nor any later square can overflow. The
    VIF is invariant to the location and scale of every column, so no answer
    changes.
    """
    magnitude = np.abs(matrix).max(axis=0)
    magnitude[magnitude == 0.0] = 1.0
    bounded = matrix / magnitude
    centred = bounded - bounded.mean(axis=0)
    spread = np.abs(centred).max(axis=0)
    spread[spread == 0.0] = 1.0
    return centred / spread


def _multicollinearity_not_assessed(eligible: int) -> QualityIssue:
    """Say that the check declined, rather than say nothing."""
    rank_checked = eligible <= _RANK_MAX_COLUMNS
    return QualityIssue(
        code="multicollinearity_not_assessed",
        severity=Severity.INFO,
        message=(
            f"Multicollinearity was not assessed: {eligible} numeric features "
            f"exceed the {_VIF_MAX_COLUMNS} this check fits, and the work grows "
            "with the cube of that count. "
            + (
                "A rank check for exact linear dependence still ran; strong but "
                "inexact redundancy is not measured. "
                if rank_checked
                else f"The rank check for exact linear dependence also declined "
                f"(more than {_RANK_MAX_COLUMNS} features). "
            )
            + "No finding here is not evidence that the features are independent."
        ),
        details={
            "eligible_columns": eligible,
            "column_limit": _VIF_MAX_COLUMNS,
            "rank_checked": rank_checked,
            "rank_column_limit": _RANK_MAX_COLUMNS,
        },
    )


def _linear_dependence(
    frame: pd.DataFrame, candidates: list[Hashable]
) -> list[QualityIssue]:
    """Report exact (or numerically exact) linear dependence among ``candidates``.

    Runs when the variance-inflation check declines (more than
    ``_VIF_MAX_COLUMNS`` columns), so an exact dependence such as histogram bins
    summing to one is not lost on a wide table (NEW-CF-003, D-071). Every column
    is centred and scaled to unit length; the singular values of that matrix
    give its numerical rank and condition number. A singular value below
    ``_RANK_RELATIVE_TOLERANCE`` times the largest is a dependence. The columns
    named are those carrying weight in the corresponding right singular vectors.

    Cost: one thin SVD, O(n * p**2), on at most ``_RANK_MAX_CELLS`` cells (an
    evenly spaced, deterministic row subset when needed); declines above
    ``_RANK_MAX_COLUMNS`` columns. Rows with a gap in any column are excluded,
    nothing is imputed. Fewer complete rows than columns leaves the rank
    undetermined and nothing is reported.
    """
    if len(candidates) > _RANK_MAX_COLUMNS:
        return []
    converted: dict[Hashable, np.ndarray] = {}
    for column in candidates:
        values = _as_finite_float(frame[column])
        if values is not None:
            converted[column] = values
    columns = list(converted)
    if len(columns) < 2:
        return []

    raw = np.column_stack([converted[column] for column in columns])
    complete = raw[~np.isnan(raw).any(axis=1)]
    available_rows = len(complete)
    row_budget = max(_RANK_MAX_CELLS // len(columns), len(columns) + 1)
    if available_rows > row_budget:
        positions = np.linspace(0, available_rows - 1, row_budget).round().astype("int64")
        complete = complete[positions]
    if len(complete) <= len(columns):
        return []

    matrix = _centred_and_bounded(complete)
    norms = np.linalg.norm(matrix, axis=0)
    usable = norms > 0.0
    if usable.sum() < 2:
        return []
    matrix = matrix[:, usable] / norms[usable]
    kept = [column for column, keep in zip(columns, usable, strict=True) if keep]

    try:
        _, singular, right = np.linalg.svd(matrix, full_matrices=False)
    except np.linalg.LinAlgError:
        return []
    largest = float(singular[0]) if singular.size else 0.0
    if not np.isfinite(largest) or largest == 0.0:
        return []
    dependent = singular < _RANK_RELATIVE_TOLERANCE * largest
    deficit = int(np.count_nonzero(dependent))
    if not deficit:
        return []

    null_space = right[dependent]
    weight = np.abs(null_space).max(axis=0)
    involved = [column for column, w in zip(kept, weight, strict=True) if w > 1e-3]
    smallest = float(singular[-1])
    condition = largest / smallest if smallest > 0.0 else None
    listed = involved[:_RANK_MAX_LISTED]
    return [
        QualityIssue(
            code="possible_linear_dependence",
            severity=Severity.WARNING,
            requires_review=True,
            message=(
                f"{len(kept)} numeric features have numerical rank "
                f"{len(kept) - deficit}: {deficit} exact linear "
                f"dependenc{'y' if deficit == 1 else 'ies'} among "
                f"{len(involved)} of them (for example parts that sum to a "
                "fixed total). Each of those features is fully determined by "
                "the others."
            ),
            details={
                "rank": len(kept) - deficit,
                "columns_tested": len(kept),
                "rank_deficit": deficit,
                "condition_number": condition,
                "relative_tolerance": _RANK_RELATIVE_TOLERANCE,
                "dependent_columns": listed,
                "involved_count": len(involved),
                "rows_used": int(len(complete)),
                "rows_available": int(available_rows),
            },
            recommendation=(
                "Drop one feature of each dependent group (for a composition, "
                "one part) before fitting a linear model, or use a model that "
                "tolerates it. " + _MULTICOLLINEARITY_RECOMMENDATION
            ),
        )
    ]


def check_decimal_precision(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report Decimal values float64 measurements cannot hold exactly (ADK-6).

    A column of ``decimal.Decimal`` values is numeric; its measurements are
    computed in float64 like every numeric column. A value with more significant
    digits than float64 holds is rounded in those measurements (never in the
    data or in an exact ``sum``), and this says how many. Info: the frame is
    unchanged and the measurements are still right to float64 precision.
    """
    issues: list[QualityIssue] = []
    for profile in context.profile.column_profiles:
        if profile.detected_kind is not ColumnKind.NUMERIC:
            continue
        series = frame[profile.name]
        if not is_decimal_column(series):
            continue
        inexact = inexact_decimal_count(series)
        if not inexact:
            continue
        issues.append(
            QualityIssue(
                code="decimal_precision_loss",
                severity=Severity.INFO,
                column=profile.name,
                message=(
                    f"Column {profile.name!r} holds {inexact} Decimal value(s) with more "
                    "significant digits than float64 keeps; statistics and checks on it "
                    "use the nearest float64. The data and exact sums are unchanged."
                ),
                details={"inexact_count": inexact, "count": profile.count},
                recommendation=(
                    "If the last digits matter for a measurement, scale the values "
                    "(for example to integer minor units) before measuring."
                ),
            )
        )
    return issues


# --------------------------------------------------------------------------- #
# K. Class imbalance
# --------------------------------------------------------------------------- #


def check_class_imbalance(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report an uneven class distribution. No resampling or reweighting occurs.

    The test is relative to balance, not to an absolute share: the rarest
    class's row count divided by the largest class's row count is compared with
    ``imbalance_threshold`` (D-069). With the default ``0.2`` a target is
    reported when its largest class has more than five times the rows of its
    rarest. A perfectly balanced target has a ratio of exactly 1 and is never
    reported, however many classes it has; the earlier absolute-share test
    reported every balanced target with more than ``1 / threshold`` classes,
    because the rarest share of ``k`` equal classes is ``1 / k``.
    """
    target = context.target_profile
    if target is None or target.task_type is not TaskType.CLASSIFICATION:
        return []
    if not target.class_ratios or not target.class_counts:
        return []

    if context.target in frame.columns and _numbers_as_text(frame[context.target], context):
        # A price column read as text (a 'null' cell kept it from parsing) is not
        # a class label; its "rarest class" is one price (11-A2, D-113).
        return []

    counts = target.class_counts
    minority_label = min(counts, key=counts.__getitem__)
    majority_label = max(counts, key=counts.__getitem__)
    minority_count = counts[minority_label]
    majority_count = counts[majority_label]
    if majority_count <= 0:
        return []
    minority_to_majority = minority_count / majority_count
    threshold = context.config.imbalance_threshold
    if minority_to_majority >= threshold:
        return []

    minority_ratio = target.class_ratios[minority_label]
    majority_ratio = target.class_ratios[majority_label]
    return [
        QualityIssue(
            code="class_imbalance",
            severity=Severity.WARNING,
            column=context.target,
            message=(
                f"The rarest class {minority_label!r} has {minority_count} row(s) "
                f"({minority_ratio:.1%}), {minority_to_majority:.3g} times the "
                f"{majority_count} row(s) of the largest class, below the "
                f"configured minority-to-majority ratio of {threshold:.3g}."
            ),
            details={
                "class_counts": dict(counts),
                "class_ratios": dict(target.class_ratios),
                "minority_label": minority_label,
                "minority_ratio": minority_ratio,
                "majority_ratio": majority_ratio,
                "minority_to_majority_ratio": minority_to_majority,
                "imbalance_ratio": target.imbalance_ratio,
                "threshold": threshold,
            },
            recommendation=(
                "Accuracy is misleading at this ratio; a model predicting only the "
                "largest class would score "
                f"{majority_ratio:.1%}. Judge by recall, precision, or ROC-AUC."
            ),
        )
    ]


def _numbers_as_text(series: pd.Series, context: QualityContext) -> bool:
    """Whether a text column with many values mostly parses as numbers."""
    if pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype):
        return False
    present = series.dropna()
    present = present[~marker_mask(present, context.config.missing_value_markers)]
    if int(present.nunique()) <= context.config.task_detection_max_classes:
        return False
    sample = present.head(_TEXT_SAMPLE_SIZE).astype(str)
    parsed = pd.to_numeric(sample, errors="coerce")
    return bool(len(sample)) and float(parsed.notna().mean()) >= context.config.numeric_text_coerce_ratio


# --------------------------------------------------------------------------- #
# L. Possible target leakage
# --------------------------------------------------------------------------- #


def check_target_leakage(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report features that may encode the answer. Nothing is dropped or excluded.

    Four conservative signals, in decreasing certainty:

    1. The feature is exactly equal to the target. This is the only certain case
       and the only one reported as an error.
    2. The feature determines the target: every one of its values maps to a single
       target class. Columns near uniqueness are exempt, since an identifier
       trivially determines everything.
    3. The feature correlates with the target at or above the configured
       threshold, which defaults to 0.98.
    4. The feature is *named* like something recorded after the outcome.

    Every signal but the first produces ``possible_target_leakage`` with
    ``requires_review=True``. A strong-but-ordinary association is not leakage,
    and this check is deliberately reluctant to say otherwise.

    **Weak signals of dense descriptors are grouped (D-111).** Signal 2 alone,
    on a class target, is *weak* when the feature has more distinct values than
    the target has classes and its repeated values pin only some of the classes
    (for example a histogram bin that is zero for every image of one class and
    takes one-off values elsewhere): many weak, correlated descriptors produce
    it by chance on small samples. Weak signals are reported together as one
    ``descriptor_block_association`` advisory (info, with counts per group)
    instead of one warning per column when the column belongs to a declared
    descriptor block (``context.feature_groups``), or when at least
    ``leakage_group_min_features`` features and ``leakage_group_min_share`` of
    the features show one. A strong signal -- an exact copy, a correlation at
    the threshold, a post-outcome name, a feature that is a relabelling of the
    target (no more values than classes) or whose repeated values pin every
    class (near-perfect separation), any determinism of a numeric target --
    always stays a per-column finding.

    **Severity (D-114).** A finding is an *error* when the evidence makes the
    target a function of the inputs, not just associated with them: a
    deterministic mapping supported by at least 50 rows and 5 rows per value
    (not a weak descriptor signal), a rank correlation of 0.9999 with a numeric
    target, a folded ROC-AUC of 0.9999 for a two-class target, or a product or
    ratio of two inputs reproducing ``log|y|`` (R^2 0.9999, exponents +-1). A
    finding resting only on the column's *name* is *info* unless a statistic
    agrees (|r| >= 0.5, or a level of 30+ rows that is entirely a minority
    class). New statistic signals (D-114): ``strong_association`` (|Pearson| or
    |Spearman| >= ``leakage_association_warning_threshold``),
    ``near_perfect_separation`` (folded ROC-AUC >= 0.998) and
    ``product_or_ratio_of_inputs`` (pairwise log-linear fit >=
    ``leakage_derived_r2_threshold``), all on an evenly spaced sample of at most
    20,000 rows.

    **Date pairs (D-119).** The day difference between every pair of dates
    (datetime or ISO-text columns, and dates split over ``*_year`` /
    ``*_month`` / ``*_day_of_month`` columns; at most 12 sources) is tested like
    a numeric feature. When it separates a two-class target (folded ROC-AUC >=
    0.998) or tracks a numeric one (|Spearman| >= the association threshold)
    and neither date does alone, the real column of the pair that says more on
    its own gets the signal ``date_difference`` (details
    ``date_difference_with`` and the statistic); at 0.9999 it is an error.

    Cost is linear in cells per feature, plus one Gram matrix of at most 60
    positive features for the pairwise test.
    """
    if context.target is None or context.target not in frame.columns:
        return []

    issues: list[QualityIssue] = []
    weak: list[tuple[Hashable, QualityIssue]] = []
    target_series = frame[context.target]
    class_target = _is_class_target(target_series, context)
    positions = evenly_spaced(len(frame))
    sampled = frame.iloc[positions] if len(positions) < len(frame) else frame
    sampled_target = sampled[context.target]
    numeric_target = not class_target and pd.api.types.is_numeric_dtype(target_series.dtype) \
        and not pd.api.types.is_bool_dtype(target_series.dtype)
    binary_target = class_target and int(target_series.nunique(dropna=True)) == 2
    derived = _derived_pairs(sampled, context, numeric_target)
    dates = date_difference_leaks(
        sampled, context.target, binary=binary_target, numeric=numeric_target,
        auc_threshold=_SEPARATION_AUC,
        association_threshold=context.config.leakage_association_warning_threshold,
    )

    scope = _LeakScope(
        frame, sampled, target_series, sampled_target, class_target,
        numeric_target, binary_target, derived, context, dates,
    )
    for profile in context.feature_profiles:
        if profile.name not in frame.columns:
            continue
        found = _feature_leakage(profile, scope)
        if found is None:
            continue
        issue, is_weak = found
        if is_weak:
            weak.append((profile.name, issue))
        issues.append(issue)

    if not weak:
        return issues
    return _group_weak_signals(issues, weak, context)


@dataclass(frozen=True)
class _LeakScope:
    """What every per-feature leakage test reads (computed once per check)."""

    frame: pd.DataFrame
    sampled: pd.DataFrame
    target: pd.Series
    sampled_target: pd.Series
    class_target: bool
    numeric_target: bool
    binary_target: bool
    derived: dict[Hashable, DerivedPair]
    context: QualityContext
    dates: dict[Hashable, DateDifference]


def _feature_leakage(profile, scope: _LeakScope) -> tuple[QualityIssue, bool] | None:
    """The leakage finding for one feature and whether it is weak (D-111, D-114)."""
    column = profile.name
    series = scope.frame[column]
    target_series = scope.target
    context = scope.context
    config = context.config
    if _is_exact_duplicate(series, target_series):
        return _exact_duplicate_issue(column, context.target), False

    signals: list[str] = []
    details: dict[str, object] = {}
    certain: list[str] = []

    determinism = _deterministic_mapping(series, target_series, profile.unique_count)
    weak_determinism = False
    if determinism is not None:
        signals.append("deterministic_mapping")
        details["distinct_feature_values"] = determinism
        weak_determinism = scope.class_target and _is_weak_determinism(
            series, target_series, determinism
        )
        if not weak_determinism and _well_supported(series, determinism):
            certain.append("deterministic_mapping")

    association = _association_with_target(series, target_series, profile)
    if association is not None and abs(association) >= config.leakage_correlation_threshold:
        signals.append("extreme_association")
        details["correlation"] = association
        details["correlation_threshold"] = config.leakage_correlation_threshold

    if profile.detected_kind is ColumnKind.NUMERIC and not profile.is_constant:
        _numeric_leak_signals(
            scope.sampled[column], scope.sampled_target, scope.numeric_target,
            scope.binary_target, config, signals, details, certain,
        )
    pair = scope.derived.get(column)
    if pair is not None:
        signals.append("product_or_ratio_of_inputs")
        details["derived_form"] = pair.form
        details["derived_r_squared"] = pair.r_squared
        details["derived_exponents"] = [pair.first_exponent, pair.second_exponent]
        if pair.exact_form and pair.r_squared >= _EXACT_R2:
            certain.append("product_or_ratio_of_inputs")
    dated = scope.dates.get(column)
    if dated is not None:
        signals.append("date_difference")
        details["date_difference_with"] = dated.other
        details[f"date_difference_{dated.statistic}"] = dated.value
        exact = _DETERMINISTIC_AUC if dated.statistic == "separation_auc" else _MONOTONE_RHO
        if dated.value >= exact and len(scope.sampled) >= _DETERMINISM_MIN_ROWS:
            certain.append("date_difference")

    name_signal = _suspicious_name(column, context.target)
    if name_signal:
        signals.append(name_signal)
        if len(signals) == 1:
            _name_support(series, target_series, scope.class_target, association,
                          signals, details)

    if not signals:
        return None
    certain = _corroborated(certain, series, target_series, scope, name_signal)
    if column == context.id_column:
        # The declared identifier is never a feature, so it cannot carry the
        # target into a model: the finding stays, but it does not block.
        certain = []
    issue = _possible_leakage_issue(
        column, context.target, signals, details, certain=tuple(certain),
    )
    return issue, (scope.class_target and signals == ["deterministic_mapping"]
                   and weak_determinism)


def _name_support(
    series: pd.Series,
    target: pd.Series,
    class_target: bool,
    association: float | None,
    signals: list[str],
    details: dict[str, object],
) -> None:
    """Add the statistic that agrees with a name-only signal, if any (D-114)."""
    level = _pure_minority_level(series, target) if class_target else None
    if level is not None:
        details["pure_level_rows"] = level
        signals.append("pure_minority_level")
    elif association is not None and abs(association) >= _NAME_SUPPORT_CORRELATION:
        details["correlation"] = association
        signals.append("supported_by_correlation")


#: A product/ratio fit this close to 1 with exponents near +-1 is a derivation.
_EXACT_R2 = 0.9999

#: A rank correlation this close to 1 makes the target a monotone function.
_MONOTONE_RHO = 0.9999

#: A folded ROC-AUC at or above this is a near-perfect split of a binary target
#: (an ordinary strong predictor, two classes three standard deviations apart,
#: scores about 0.99).
_SEPARATION_AUC = 0.998

#: ... and at or above this a single threshold reproduces the target.
_DETERMINISTIC_AUC = 0.9999

#: A name-only signal stays a warning when |r| with the target reaches this.
_NAME_SUPPORT_CORRELATION = 0.5

#: A deterministic mapping is certain (error) only with this many rows ...
_DETERMINISM_MIN_ROWS = 50

#: ... and this many rows per distinct feature value on average.
_DETERMINISM_ROWS_PER_VALUE = 5.0

#: A level is "pure" evidence only with at least this many rows.
_PURE_LEVEL_ROWS = 30


def _well_supported(series: pd.Series, distinct: int) -> bool:
    """Whether a deterministic mapping rests on enough rows to be a fact (D-114)."""
    rows = int(series.notna().sum())
    return rows >= _DETERMINISM_MIN_ROWS and rows / max(distinct, 1) >= _DETERMINISM_ROWS_PER_VALUE


def _numeric_leak_signals(
    feature: pd.Series,
    target: pd.Series,
    numeric_target: bool,
    binary_target: bool,
    config: KitConfig,
    signals: list[str],
    details: dict[str, object],
    certain: list[str],
) -> None:
    """Rank association (numeric target) or separation (binary target), D-114."""
    if numeric_target:
        measured = rank_association(feature, target)
        if measured is None:
            return
        pearson, spearman = measured
        strongest = max(abs(pearson), abs(spearman))
        if strongest >= config.leakage_association_warning_threshold:
            signals.append("strong_association")
            details["pearson"] = pearson
            details["spearman"] = spearman
            details["association_threshold"] = config.leakage_association_warning_threshold
            if abs(spearman) >= _MONOTONE_RHO and int(feature.notna().sum()) >= _DETERMINISM_MIN_ROWS:
                certain.append("monotone_function")
                signals.append("monotone_function")
    elif binary_target:
        auc = separation_auc(feature, target)
        if auc is not None and auc >= _SEPARATION_AUC:
            signals.append("near_perfect_separation")
            details["separation_auc"] = auc
            if auc >= _DETERMINISTIC_AUC and int(feature.notna().sum()) >= _DETERMINISM_MIN_ROWS:
                certain.append("near_perfect_separation")


def _derived_pairs(
    sampled: pd.DataFrame, context: QualityContext, numeric_target: bool
) -> dict[Hashable, DerivedPair]:
    """Feature -> the strongest product/ratio pair it belongs to (numeric targets)."""
    if not numeric_target:
        return {}
    columns = [
        p.name for p in context.feature_profiles
        if p.detected_kind is ColumnKind.NUMERIC and not p.is_constant and p.name in sampled
    ]
    pairs = product_ratio_pairs(
        sampled, columns, sampled[context.target],
        r2_threshold=context.config.leakage_derived_r2_threshold,
    )
    found: dict[Hashable, DerivedPair] = {}
    by_name = {str(c): c for c in columns}
    for pair in pairs:
        for name in (pair.first, pair.second):
            found.setdefault(by_name[name], pair)
    return found


def _pure_minority_level(series: pd.Series, target: pd.Series) -> int | None:
    """Rows of the largest feature level that is entirely one non-majority class."""
    pairs = pd.DataFrame({"feature": series, "target": target}).dropna()
    if pairs.empty:
        return None
    majority = pairs["target"].value_counts().idxmax()
    try:
        grouped = pairs.groupby("feature", observed=True, dropna=True)["target"].agg(
            ["size", "nunique", "first"]
        )
    except TypeError:
        return None
    pure = grouped[
        (grouped["size"] >= _PURE_LEVEL_ROWS) & (grouped["nunique"] == 1)
        & (grouped["first"] != majority)
    ]
    if pure.empty:
        return None
    return int(pure["size"].max())


def _is_class_target(target: pd.Series, context: QualityContext) -> bool:
    """Whether the target is a class label (the grouping applies to classes only)."""
    profile = context.target_profile
    if profile is not None:
        task = getattr(profile, "task_type", None)
        return str(getattr(task, "value", task)) == "classification"
    distinct = int(target.nunique(dropna=True))
    return 2 <= distinct <= context.config.task_detection_max_classes


def _is_weak_determinism(
    series: pd.Series, target: pd.Series, distinct_values: int | None
) -> bool:
    """Whether a deterministic mapping is weak evidence (D-111).

    Strong: the feature has no more distinct values than the target has
    classes (it relabels the target), or its *repeated* values -- the only
    values whose class is evidence rather than inevitability -- between them
    pin every class (a lookup on the feature separates the classes). Weak:
    otherwise, for example zeros for one class and one-off values elsewhere.
    """
    pairs = pd.DataFrame({"feature": series, "target": target}).dropna()
    classes = int(pairs["target"].nunique())
    if distinct_values is None or classes < 2 or distinct_values <= classes:
        return False
    counts = pairs.groupby("feature", observed=True, dropna=True)["target"].agg(
        ["size", "first"]
    )
    pinned = int(counts.loc[counts["size"] >= 2, "first"].nunique())
    return pinned < classes


def _prefix_family(column: Hashable) -> str:
    """The prefix family of an undeclared column name: ``feat.color.h03`` -> ``feat.color``."""
    name = str(column)
    for separator in (".", "_"):
        if separator in name:
            return name.rsplit(separator, 1)[0]
    return name


def _group_weak_signals(
    issues: list[QualityIssue],
    weak: list[tuple[Hashable, QualityIssue]],
    context: QualityContext,
) -> list[QualityIssue]:
    """Replace grouped weak findings with one ``descriptor_block_association``."""
    config = context.config
    features = len(context.feature_profiles)
    declared = context.feature_group_of()
    many = (
        len(weak) >= config.leakage_group_min_features
        and len(weak) >= config.leakage_group_min_share * max(features, 1)
    )
    grouped = [(column, issue) for column, issue in weak if many or column in declared]
    if not grouped:
        return issues
    group_of = {
        column: declared.get(column, _prefix_family(column)) for column, _ in grouped
    }
    names = list(dict.fromkeys(group_of.values()))
    sizes: dict[str, int] = {}
    for profile in context.feature_profiles:
        name = declared.get(profile.name)
        if name is None and many:
            name = _prefix_family(profile.name)
        if name in names:
            sizes[name] = sizes.get(name, 0) + 1
    flagged = [sum(1 for g in group_of.values() if g == name) for name in names]
    in_declared = any(column in declared for column, _ in grouped)
    reason = (
        "declared_blocks_and_many_weak_signals" if in_declared and many
        else "declared_blocks" if in_declared else "many_weak_signals"
    )
    removed = {id(issue) for _, issue in grouped}
    kept = [issue for issue in issues if id(issue) not in removed]
    breakdown = ", ".join(
        f"{name} {count}/{sizes.get(name, count)}" for name, count in zip(names, flagged)
    )
    kept.append(
        QualityIssue(
            code="descriptor_block_association",
            severity=Severity.INFO,
            column=None,
            requires_review=True,
            message=(
                f"{len(grouped)} of {features} feature(s) each determine the target "
                f"{context.target!r} on these rows only through some of its classes "
                f"(groups: {breakdown}). Many weak, correlated descriptors do this by "
                "chance on a small sample; it is not evidence of leakage, so they are "
                "reported together instead of one warning each. Strong single-feature "
                "signals are still reported per column."
            ),
            details={
                "target": str(context.target),
                "signals": ["deterministic_mapping"],
                "grouping_reason": reason,
                "flagged_count": len(grouped),
                "feature_count": features,
                "feature_groups": names,
                "group_flagged_counts": flagged,
                "group_feature_counts": [sizes.get(name, 0) for name in names],
                "grouped_columns": [str(column) for column, _ in grouped],
            },
            recommendation=(
                "Judge the descriptors together: validate with group-aware folds and "
                "compare with a baseline. A score far above what the inputs can support "
                "is the leakage signal to chase, not any single descriptor. Nothing has "
                "been removed."
            ),
        )
    )
    return kept


def _is_exact_duplicate(series: pd.Series, target: pd.Series) -> bool:
    """Whether a feature carries exactly the target's values, row for row."""
    if series.isna().any() or target.isna().any():
        return False
    if series.equals(target):
        return True
    try:
        return bool(np.array_equal(series.to_numpy(), target.to_numpy()))
    except (TypeError, ValueError):
        return False


def _deterministic_mapping(
    series: pd.Series, target: pd.Series, unique_count: int
) -> int | None:
    """Return the feature's cardinality if each of its values fixes the target.

    Returns ``None`` when the mapping is not deterministic, or when the feature is
    so nearly unique that determinism is a mathematical inevitability rather than
    evidence of anything.
    """
    rows = len(series)
    if rows == 0 or unique_count < 2:
        return None
    if unique_count > max(2, rows // 2):
        return None

    frame = pd.DataFrame({"feature": series, "target": target}).dropna()
    if frame.empty:
        return None
    try:
        distinct_targets = frame.groupby("feature", observed=True, dropna=True)[
            "target"
        ].nunique()
    except TypeError:
        return None
    if distinct_targets.empty or not bool((distinct_targets <= 1).all()):
        return None
    return int(unique_count)


def _association_with_target(
    series: pd.Series, target: pd.Series, profile
) -> float | None:
    """Return the Pearson correlation with the target, when both are numeric."""
    if profile.detected_kind not in (ColumnKind.NUMERIC, ColumnKind.BOOLEAN):
        return None
    if profile.is_constant:
        return None
    if not (pd.api.types.is_numeric_dtype(target) or pd.api.types.is_bool_dtype(target)):
        return None
    if target.nunique(dropna=True) < 2:
        return None

    try:
        return correlation(
            series.astype("float64"), target.astype("float64"), nan_policy="omit"
        )
    except Exception:
        # A degenerate pair carries no association to report; the dedicated
        # constant-column and missing-value checks cover those cases.
        return None


#: Statistical signals that show a column *predicts* the target perfectly. On
#: their own they cannot tell a leak from a clean, strong feature (petal width
#: separates setosa perfectly), so they make a finding certain only with
#: corroboration (Gate 8, W11).
_STATISTICAL_CERTAIN = frozenset(
    {"deterministic_mapping", "monotone_function", "near_perfect_separation"}
)


def _corroborated(
    certain: list[str],
    series: pd.Series,
    target: pd.Series,
    scope: _LeakScope,
    name_signal: str | None,
) -> list[str]:
    """Keep a certainty only when more than a statistic supports it.

    Structural evidence (an exact product or ratio form, a date difference)
    always stands. A statistical one stands when the name also points at the
    target or the outcome, when a text column relabels the target level for
    level, or when a numeric column cuts a target of three or more classes
    into exact bins (``AQI`` → ``AQI_Bucket``). Otherwise it stays a warning.
    """
    if name_signal is not None:
        return certain
    kept = [c for c in certain if c not in _STATISTICAL_CERTAIN]
    if "deterministic_mapping" in certain:
        numeric = pd.api.types.is_numeric_dtype(series.dtype) and not (
            pd.api.types.is_bool_dtype(series.dtype)
        )
        classes = int(target.nunique(dropna=True)) if scope.class_target else 0
        levels = int(series.nunique(dropna=True))
        # A level-for-level relabelling (is_retained = 1 - churned) is certain
        # whatever its dtype; so are exact bins of a 3+ class target.
        relabel = scope.class_target and 0 < levels <= classes
        if not numeric or classes >= 3 or relabel:
            kept.append("deterministic_mapping")
    return kept


def check_declared_post_outcome(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report every column the caller declared available only after the outcome.

    Error level and not a heuristic (D-141): the caller stated a fact about the
    data that no statistic can see. Training on such a column measures the
    leak, so it must be dropped before modelling; ``cross_validate`` drops it
    itself when given the same declaration.
    """
    return [
        QualityIssue(
            code="declared_post_outcome_column",
            severity=Severity.ERROR,
            column=column,
            requires_review=False,
            message=(
                f"Column {column!r} was declared available only after the outcome "
                "(available_after_outcome). A model given it uses information it "
                "will not have at prediction time."
            ),
            details={"declared": True},
            recommendation=(
                "Drop it from the inputs before training. cross_validate(..., "
                "available_after_outcome=[...]) leaves it out of every fold."
            ),
        )
        for column in context.available_after_outcome
        if column in frame.columns
    ]


def _suspicious_name(column: Hashable, target: Hashable) -> str | None:
    """Return the name-based signal a column triggers, if any."""
    name = str(column)
    target_name = str(target)
    lowered = name.lower()

    if lowered != target_name.lower() and target_name.lower() in lowered:
        return "name_contains_target"
    if _EVENT_TIME_PATTERN.search(name) and _POST_OUTCOME_PATTERN.search(name):
        return "post_outcome_timestamp_name"
    if _POST_OUTCOME_PATTERN.search(name):
        return "post_outcome_name"
    return None


def _exact_duplicate_issue(column: Hashable, target: Hashable) -> QualityIssue:
    """Build the one leakage finding that is certain rather than heuristic."""
    return QualityIssue(
        code="target_leakage_exact_duplicate",
        severity=Severity.ERROR,
        column=column,
        requires_review=False,
        message=(
            f"Column {column!r} is exactly equal to the target {target!r} in every "
            "row. Training on it would measure nothing."
        ),
        details={"target": str(target)},
        recommendation=(
            "Remove this column from the feature set yourself, or confirm it is a "
            "duplicate export of the label."
        ),
    )


_NAME_SIGNALS = frozenset({
    "name_contains_target", "post_outcome_timestamp_name", "post_outcome_name",
})


def _possible_leakage_issue(
    column: Hashable,
    target: Hashable,
    signals: list[str],
    details: dict[str, object],
    *,
    certain: tuple[str, ...] = (),
) -> QualityIssue:
    """Build a leakage finding that states its evidence; error when it is a derivation."""
    name_only = bool(signals) and set(signals) <= _NAME_SIGNALS
    if certain:
        severity = Severity.ERROR
        message = (
            f"Column {column!r} determines the target {target!r} on these rows "
            f"({', '.join(certain)}; signals: {', '.join(signals)}). A model given it "
            "reproduces the target instead of predicting it, and every score with it "
            "measures the leak."
        )
    elif name_only:
        severity = Severity.INFO
        message = (
            f"Column {column!r} is named like the target or like something recorded "
            f"after the outcome (signals: {', '.join(signals)}), but no statistic on "
            "these rows supports leakage. Check its meaning; this is a note, not a "
            "finding about the values."
        )
    else:
        severity = Severity.WARNING
        message = (
            f"Column {column!r} may contain information about the target "
            f"{target!r} that would not be available at prediction time "
            f"(signals: {', '.join(signals)}). This is a heuristic and needs review."
        )
    return QualityIssue(
        code="possible_target_leakage",
        severity=severity,
        column=column,
        requires_review=True,
        message=message,
        # The new keys appear only when they say something, so a finding with
        # neither keeps the shape (and the artifact identity) it had before W10.
        details={
            "signals": signals, "target": str(target),
            **({"certain_signals": list(certain)} if certain else {}),
            **({"name_only": True} if name_only else {}),
            **details,
        },
        recommendation=(
            "Ask whether this value is known before the outcome occurs. If it is "
            "recorded afterwards, it inflates validation scores and the model will "
            "fail in production. Nothing has been removed."
        ),
    )


def _zero_is_ordinary(profile, context: QualityContext) -> bool:
    """Zeros are not worth a note on the declared identifier, or in a count-like
    column (no negatives, zero its most common value) (10-K4, D-124)."""
    if context.id_column is not None and profile.name == context.id_column:
        return True
    numeric = profile.numeric
    dominant = profile.dominant_value
    return (
        numeric is not None and numeric.negative_count == 0
        and isinstance(dominant, (int, float, np.integer, np.floating))
        and not isinstance(dominant, bool) and float(dominant) == 0.0
    )


def check_zero_negative_values(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report zero and negative numeric counts. Source data is unchanged (G2-09)."""
    issues: list[QualityIssue] = []
    row_count = context.profile.row_count
    for profile in context.profile.column_profiles:
        numeric = profile.numeric
        if numeric is None:
            continue
        if numeric.zero_count and not _zero_is_ordinary(profile, context):
            issues.append(
                QualityIssue(
                    code="zero_values",
                    severity=Severity.INFO,
                    column=profile.name,
                    message=(
                        f"Column {profile.name!r} contains {numeric.zero_count} "
                        "zero value(s)."
                    ),
                    details={
                        "zero_count": numeric.zero_count,
                        "affected_row_count": numeric.zero_count,
                        "affected_row_ratio": (
                            float(numeric.zero_count) / float(row_count)
                            if row_count
                            else 0.0
                        ),
                    },
                    recommendation=(
                        "Confirm whether zeros are meaningful measurements or "
                        "placeholders before modelling."
                    ),
                    affected_row_count=numeric.zero_count,
                    affected_row_ratio=(
                        float(numeric.zero_count) / float(row_count) if row_count else 0.0
                    ),
                )
            )
        if numeric.negative_count:
            issues.append(
                QualityIssue(
                    code="negative_values",
                    severity=Severity.INFO,
                    column=profile.name,
                    message=(
                        f"Column {profile.name!r} contains {numeric.negative_count} "
                        "negative value(s)."
                    ),
                    details={
                        "negative_count": numeric.negative_count,
                        "affected_row_count": numeric.negative_count,
                        "affected_row_ratio": (
                            float(numeric.negative_count) / float(row_count)
                            if row_count
                            else 0.0
                        ),
                    },
                    recommendation=(
                        "Confirm negatives are valid for this measure; nothing has "
                        "been altered."
                    ),
                    affected_row_count=numeric.negative_count,
                    affected_row_ratio=(
                        float(numeric.negative_count) / float(row_count)
                        if row_count
                        else 0.0
                    ),
                )
            )
    return issues


def check_empty_strings(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report empty-string cells that are otherwise treated as present (G2-15)."""
    issues: list[QualityIssue] = []
    row_count = context.profile.row_count
    for profile in context.profile.column_profiles:
        text = profile.text
        if text is None or not text.empty_string_count:
            continue
        issues.append(
            QualityIssue(
                code="empty_strings",
                severity=Severity.WARNING,
                column=profile.name,
                message=(
                    f"Column {profile.name!r} contains {text.empty_string_count} "
                    "empty string(s) that are not counted as missing."
                ),
                details={
                    "empty_string_count": text.empty_string_count,
                    "affected_row_count": text.empty_string_count,
                    "affected_row_ratio": (
                        float(text.empty_string_count) / float(row_count)
                        if row_count
                        else 0.0
                    ),
                },
                recommendation=(
                    "Decide whether blank text should be normalized to missing "
                    "before modelling. Source values are unchanged."
                ),
                affected_row_count=text.empty_string_count,
                affected_row_ratio=(
                    float(text.empty_string_count) / float(row_count) if row_count else 0.0
                ),
            )
        )
    return issues


def check_domain_rules(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Evaluate explicit domain rules without repairing values (G2-10)."""
    issues: list[QualityIssue] = []
    row_count = context.profile.row_count
    for rule in context.domain_rules:
        series = frame[rule.column]
        mask = pd.Series(False, index=series.index)
        if rule.allowed_values is not None:
            mask = mask | ~series.isin(rule.allowed_values)
        if rule.minimum is not None:
            numeric = pd.to_numeric(series, errors="coerce")
            mask = mask | (numeric < rule.minimum)
        if rule.maximum is not None:
            numeric = pd.to_numeric(series, errors="coerce")
            mask = mask | (numeric > rule.maximum)
        # Missing cells are not domain violations unless allowed_values forbids NA.
        mask = mask & series.notna()
        invalid_count = int(mask.sum())
        if not invalid_count:
            continue
        issues.append(
            QualityIssue(
                code="domain_rule_violation",
                severity=Severity.WARNING,
                column=rule.column,
                message=(
                    f"Column {rule.column!r} has {invalid_count} value(s) outside "
                    "the declared domain rule."
                ),
                details={
                    "invalid_count": invalid_count,
                    "allowed_values": (
                        None
                        if rule.allowed_values is None
                        else list(rule.allowed_values)
                    ),
                    "minimum": rule.minimum,
                    "maximum": rule.maximum,
                    "affected_row_count": invalid_count,
                    "affected_row_ratio": (
                        float(invalid_count) / float(row_count) if row_count else 0.0
                    ),
                },
                recommendation=(
                    "Review the offending rows. Values were not rewritten."
                ),
                requires_review=True,
                affected_row_count=invalid_count,
                affected_row_ratio=(
                    float(invalid_count) / float(row_count) if row_count else 0.0
                ),
            )
        )
    return issues


#: The checks the inspector runs by default, in reporting order.
DEFAULT_CHECKS: tuple[Check, ...] = (
    check_missing_values,
    check_missing_value_markers,
    check_sentinel_codes,
    check_duplicate_rows,
    check_constant_columns,
    check_near_constant_columns,
    check_high_cardinality,
    check_id_like_columns,
    check_declared_id_uniqueness,
    check_numeric_stored_as_text,
    check_infinite_values,
    check_decimal_precision,
    check_outliers,
    check_zero_negative_values,
    check_empty_strings,
    check_domain_rules,
    check_multicollinearity,
    check_class_imbalance,
    check_target_leakage,
    check_possible_date_text,
    check_implausible_years,
    check_duplicate_columns,
    check_one_to_one_columns,
    check_complementary_columns,
    check_rare_levels,
    check_url_and_free_text,
    check_mojibake,
    check_numeric_with_markup,
    check_declared_post_outcome,
)
