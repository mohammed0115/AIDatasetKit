"""Quality checks found missing on public data in the W10 re-run (D-121..D-125).

Each function follows the quality-check contract ``check(frame, context) ->
list[QualityIssue]``, reads the frame and never changes it:

* :func:`check_possible_date_text` -- text dates in day-month-year or
  month-day-year order (``04-09-2012``), info, never parsed (10-K2, 11-A4);
* :func:`check_implausible_years` -- calendar years after the load year
  (``year = 2060``), separate from the outliers (04-C4);
* :func:`check_duplicate_columns`, :func:`check_one_to_one_columns`,
  :func:`check_complementary_columns` -- redundant columns, one finding per
  type with the pairs listed (06-H3, 11-A3, 12-R4, 04-C3);
* :func:`check_rare_levels` -- levels under 0.5% of the rows in a
  low-cardinality text column (10-K3);
* :func:`check_url_and_free_text` -- URL and free-text columns named as such
  (13-D4); :func:`is_url_or_free_text` keeps them out of ``high_cardinality``;
* :func:`check_mojibake` -- UTF-8 read as Latin-1 (``coupÃ©``) (13-D5);
* :func:`check_numeric_with_markup` -- numbers written with ranges
  (``1915 - 2055``), footnote or unit suffixes (``250*``, ``120 hp``) and ``-``
  placeholders (13-D2, D-139), never converted.

Values are never shown in the findings, only counts, so nothing here weakens
the audit's redaction.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import re
from collections.abc import Hashable
from itertools import combinations

import numpy as np
import pandas as pd

from aidatasetkit.core.types import ColumnKind, QualityIssue, Severity
from aidatasetkit.profiling.context import QualityContext
from aidatasetkit.profiling.sentinels import marker_mask

__all__ = [
    "check_complementary_columns",
    "check_duplicate_columns",
    "check_implausible_years",
    "check_mojibake",
    "check_numeric_with_markup",
    "check_one_to_one_columns",
    "check_possible_date_text",
    "check_rare_levels",
    "check_url_and_free_text",
    "is_url_or_free_text",
]

#: Non-missing values inspected when deciding what a text column holds.
_SAMPLE = 1000

#: Share of the inspected values that must match a shape.
_SHAPE_SHARE = 0.95

#: Most pairs listed in one redundancy finding.
_MAX_PAIRS = 50

#: Most distinct values a column may have to enter the one-to-one test.
_MAX_LEVELS = 1000

#: Most levels a column may have for the rare-level check.
_RARE_MAX_LEVELS = 50

#: A level under this share of the rows is rare.
_RARE_SHARE = 0.005

_DAY_MONTH_YEAR = re.compile(r"^(\d{1,2})([-/.])(\d{1,2})\2(\d{4})$")
_URL = re.compile(r"^(?:https?|ftp)://\S+$", re.IGNORECASE)
_MOJIBAKE = re.compile("Ã[\u0080-¿]|â€|Â[ -¿]|[ØÙ][\u0080-¿]")
_YEAR_NAME = re.compile(r"(^|[^a-z])year([^a-z]|$)|year$|^year", re.IGNORECASE)


def _is_text(series: pd.Series) -> bool:
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return True
    return bool(pd.api.types.is_string_dtype(dtype) or dtype == object)


def _text_sample(series: pd.Series) -> pd.Series | None:
    """The first non-missing values as stripped strings, or None if not all text."""
    if not _is_text(series):
        return None
    present = series.dropna().head(_SAMPLE)
    if present.empty or not all(isinstance(v, str) for v in present):
        return None
    return present.astype(str).str.strip()


def _columns(frame: pd.DataFrame, context: QualityContext) -> list[Hashable]:
    if not frame.columns.is_unique:
        return []
    return [c for c in frame.columns if not context.is_reserved(c)]


# --------------------------------------------------------------------------- #
# Dates written as day-month-year or month-day-year (D-121)
# --------------------------------------------------------------------------- #


def check_possible_date_text(frame: pd.DataFrame, context: QualityContext) -> list[QualityIssue]:
    """Report text columns that look like dates in a non-ISO day/month order.

    A value such as ``04-09-2012`` is 4 September or 9 April. When some first
    part exceeds 12 the order is day-month-year; when some second part does, it
    is month-day-year; otherwise it is ambiguous. Nothing is parsed: the
    finding names the format(s) and the share of values each would parse, and
    the analyst passes the format.
    """
    issues: list[QualityIssue] = []
    for column in _columns(frame, context):
        sample = _text_sample(frame[column])
        if sample is None:
            continue
        parts = sample.str.extract(_DAY_MONTH_YEAR)
        matched = parts[0].notna()
        if float(matched.mean()) < _SHAPE_SHARE:
            continue
        first = parts.loc[matched, 0].astype(int)
        second = parts.loc[matched, 2].astype(int)
        separator = str(parts.loc[matched, 1].mode().iloc[0])
        candidates: list[tuple[str, str]] = []
        if not bool((second > 12).any()):
            candidates.append(("day-month-year", f"%d{separator}%m{separator}%Y"))
        if not bool((first > 12).any()):
            candidates.append(("month-day-year", f"%m{separator}%d{separator}%Y"))
        if not candidates:
            continue
        present = frame[column].dropna().astype(str).str.strip()
        rates = {
            fmt: float(pd.to_datetime(present, format=fmt, errors="coerce").notna().mean())
            for _, fmt in candidates
        }
        ambiguous = len(candidates) > 1
        described = " or ".join(
            f"{order} ({fmt}, {rates[fmt]:.1%} parse)" for order, fmt in candidates
        )
        issues.append(QualityIssue(
            code="possible_date_text",
            severity=Severity.INFO,
            column=column,
            message=(
                f"Column {column!r} looks like dates written {described}. "
                + ("Both orders read every value, so the order cannot be told from "
                   "the data. " if ambiguous else "")
                + "It was not parsed."
            ),
            details={
                "formats": [fmt for _, fmt in candidates],
                "orders": [order for order, _ in candidates],
                "parse_rate": rates,
                "ambiguous": ambiguous,
            },
            recommendation=(
                "Parse it explicitly with the format you know is right, for example "
                f"pandas.to_datetime(frame[{str(column)!r}], format={candidates[0][1]!r}); "
                "nothing guesses the day/month order for you."
            ),
            requires_review=True,
        ))
    return issues


def _mostly_dates(values: pd.Series) -> bool:
    """Whether the values are dates in one layout (D-121 shapes, ISO year-month)."""
    for fmt in _DATE_FORMATS:
        parsed = pd.to_datetime(values, format=fmt, errors="coerce")
        if float(parsed.notna().mean()) >= _MARKUP_NUMERIC_SHARE:
            return True
    return False


def _ranges(values: pd.Series, plain: pd.Series) -> pd.Series:
    """Which values are real ranges, not codes written with a dash (Gate 8, W12).

    A range needs its lower bound at most its upper bound. A range written
    without spaces (``10-12``) also needs the rest of the column to be plain
    numbers, and is refused when every such value has the same fixed-width
    digit shape -- the signature of phone numbers, ZIP+4 codes and scores.
    """
    parts = values.str.extract(_RANGE)
    matched = parts[0].notna()
    if not bool(matched.any()):
        return matched
    low = pd.to_numeric(parts[0].str.replace(",", "", regex=False), errors="coerce")
    high = pd.to_numeric(parts[2].str.replace(",", "", regex=False), errors="coerce")
    ordered = matched & (low <= high)
    spaced = parts[1].fillna("").str.match(r"^\s+\S+\s+$|^\s*(?:~|to)\s*$", case=False)
    tight = ordered & ~spaced
    if bool(tight.any()):
        others = ~matched
        others_plain = bool(plain[others].all()) if bool(others.any()) else False
        shapes = values[tight].str.replace(_DIGIT_SHAPE, "9", regex=True)
        one_shape = shapes.nunique() == 1
        if not others_plain or one_shape:
            ordered = ordered & spaced
    return ordered.fillna(False).astype(bool)


# --------------------------------------------------------------------------- #
# Calendar years after the load date (D-122)
# --------------------------------------------------------------------------- #


def check_implausible_years(frame: pd.DataFrame, context: QualityContext) -> list[QualityIssue]:
    """Report calendar years after next year in a column named like a year.

    A column qualifies when its name contains ``year``, it is whole numbers,
    and at least 95% of its values lie between 1800 and next year. Values after
    next year (a model year may run one year ahead) are reported with their
    count; the outlier check still describes the spread.
    """
    limit = _dt.date.today().year + 1
    issues: list[QualityIssue] = []
    for profile in context.feature_profiles:
        column = profile.name
        if profile.detected_kind is not ColumnKind.NUMERIC or column not in frame.columns:
            continue
        if not _YEAR_NAME.search(str(column)):
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty or not bool((values == values.round()).all()):
            continue
        plausible = (values >= 1800) & (values <= limit)
        if float(plausible.mean()) < _SHAPE_SHARE:
            continue
        future = int((values > limit).sum())
        if not future:
            continue
        rows = len(frame)
        issues.append(QualityIssue(
            code="implausible_future_year",
            severity=Severity.WARNING,
            column=column,
            message=(
                f"Column {column!r} holds {future} calendar year(s) after {limit}, "
                "later than the data can have been recorded."
            ),
            details={"future_count": future, "latest_plausible_year": limit},
            recommendation=(
                "Check those rows at the source (a typing error such as 2060 for "
                "2006 is common); nothing was changed."
            ),
            requires_review=False,
            affected_row_count=future,
            affected_row_ratio=future / rows if rows else 0.0,
        ))
    return issues


# --------------------------------------------------------------------------- #
# Redundant columns (D-123)
# --------------------------------------------------------------------------- #


def _digest(series: pd.Series) -> str:
    try:
        hashed = pd.util.hash_pandas_object(series, index=False).to_numpy()
    except (OverflowError, TypeError, ValueError):
        # Python ints beyond float range (and other values pandas cannot hash)
        # fall back to their repr; slower, but only for such columns.
        text = "\x1f".join(repr(v) for v in series.tolist())
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _pairs_issue(code: str, severity: Severity, pairs: list[tuple[str, str]],
                 message: str, recommendation: str, review: bool) -> QualityIssue:
    return QualityIssue(
        code=code,
        severity=severity,
        column=None,
        message=message,
        details={
            "pair_count": len(pairs),
            "pairs": [list(p) for p in pairs[:_MAX_PAIRS]],
        },
        recommendation=recommendation,
        requires_review=review,
    )


def _exact_copies(frame: pd.DataFrame, columns: list[Hashable]) -> list[tuple[str, str]]:
    first_of: dict[tuple[str, str], Hashable] = {}
    pairs: list[tuple[str, str]] = []
    for column in columns:
        series = frame[column]
        key = (str(series.dtype), _digest(series))
        kept = first_of.get(key)
        if kept is None:
            first_of[key] = column
        elif series.equals(frame[kept]):
            pairs.append((str(kept), str(column)))
    return pairs


def check_duplicate_columns(frame: pd.DataFrame, context: QualityContext) -> list[QualityIssue]:
    """Report columns that are exact copies of an earlier column (linear in cells)."""
    pairs = _exact_copies(frame, _columns(frame, context))
    if not pairs:
        return []
    return [_pairs_issue(
        "duplicate_columns", Severity.WARNING, pairs,
        f"{len(pairs)} column(s) are exact copies of an earlier column "
        f"(first: {pairs[0][1]!r} = {pairs[0][0]!r}).",
        "A model gains nothing from a copy, and importances split between the two. "
        "Keep one of each pair; nothing was removed.",
        review=False,
    )]


def check_one_to_one_columns(frame: pd.DataFrame, context: QualityContext) -> list[QualityIssue]:
    """Report pairs of columns whose levels map one to one (relabellings).

    Candidates have 2 to 1000 distinct values and repeat (at most half the rows
    distinct); a pair must have the same number of levels and as many distinct
    combinations as levels on its complete rows. Exact copies are left to
    :func:`check_duplicate_columns`.
    """
    columns = _columns(frame, context)
    rows = len(frame)
    copies = {frozenset(p) for p in _exact_copies(frame, columns)}
    buckets: dict[int, list[tuple[Hashable, np.ndarray]]] = {}
    for column in columns:
        series = frame[column]
        if pd.api.types.is_float_dtype(series.dtype):
            continue
        try:
            codes, levels = pd.factorize(series, use_na_sentinel=True)
        except (TypeError, OverflowError, ValueError):
            continue
        distinct = len(levels)
        if distinct < 2 or distinct > min(_MAX_LEVELS, rows // 2):
            continue
        buckets.setdefault(distinct, []).append((column, codes))
    pairs: list[tuple[str, str]] = []
    for distinct, members in buckets.items():
        for (a, codes_a), (b, codes_b) in combinations(members, 2):
            if frozenset((str(a), str(b))) in copies:
                continue
            keep = (codes_a >= 0) & (codes_b >= 0)
            # A relabelling needs evidence: every level seen on complete rows,
            # and at least two complete rows per level (Gate 8, W11).
            if int(keep.sum()) < 2 * distinct:
                continue
            if len(np.unique(codes_a[keep])) < distinct:
                continue
            combined = codes_a[keep].astype("int64") * distinct + codes_b[keep]
            if len(np.unique(combined)) == len(np.unique(codes_a[keep])) == len(
                np.unique(codes_b[keep])
            ):
                pairs.append((str(a), str(b)))
    if not pairs:
        return []
    return [_pairs_issue(
        "one_to_one_columns", Severity.INFO, pairs,
        f"{len(pairs)} pair(s) of columns are one-to-one relabellings of each other "
        f"(first: {pairs[0][0]!r} and {pairs[0][1]!r}): each level of one has exactly "
        "one level in the other.",
        "A model given both encodes the same variable twice. Keep one of each pair "
        "(for example the language you report in); nothing was removed.",
        review=False,
    )]


def check_complementary_columns(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report pairs where exactly one of the two columns is present in every row.

    Typical of one variable under two names in concatenated files (``tax`` and
    ``tax(£)``). Pairs are pre-filtered by their missing counts, which must add
    up to the row count.
    """
    rows = len(frame)
    masks: dict[int, list[tuple[Hashable, np.ndarray]]] = {}
    for column in _columns(frame, context):
        missing = frame[column].isna().to_numpy()
        count = int(missing.sum())
        if 0 < count < rows:
            masks.setdefault(count, []).append((column, missing))
    pairs: list[tuple[str, str]] = []
    for count, members in sorted(masks.items()):
        partners = masks.get(rows - count, [])
        for a, mask_a in members:
            for b, mask_b in partners:
                if count > rows - count or (count == rows - count and str(a) >= str(b)):
                    continue
                if bool(np.all(mask_a != mask_b)):
                    pairs.append((str(a), str(b)))
    if not pairs:
        return []
    return [_pairs_issue(
        "complementary_columns", Severity.WARNING, pairs,
        f"{len(pairs)} pair(s) of columns are complementary: in every row exactly one "
        f"of the two is present (first: {pairs[0][0]!r} and {pairs[0][1]!r}). They are "
        "probably one variable under two names.",
        "Check that the two mean the same thing (and the same unit), then combine "
        "them into one column; reported missing values of each are an artefact.",
        review=False,
    )]


# --------------------------------------------------------------------------- #
# Rare levels (D-125)
# --------------------------------------------------------------------------- #


def check_rare_levels(frame: pd.DataFrame, context: QualityContext) -> list[QualityIssue]:
    """Report levels under 0.5% of the rows in a text column of at most 50 levels."""
    rows = len(frame)
    if rows * _RARE_SHARE < 1:
        return []
    issues: list[QualityIssue] = []
    for column in _columns(frame, context):
        series = frame[column]
        if not _is_text(series):
            continue
        counts = series.value_counts(dropna=True)
        if len(counts) < 3 or len(counts) > _RARE_MAX_LEVELS:
            continue
        rare = counts[counts < rows * _RARE_SHARE]
        if rare.empty:
            continue
        rare_rows = int(rare.sum())
        issues.append(QualityIssue(
            code="rare_category_levels",
            severity=Severity.INFO,
            column=column,
            message=(
                f"Column {column!r} has {len(rare)} of its {len(counts)} levels on "
                f"fewer than {_RARE_SHARE:.1%} of the rows ({rare_rows} row(s) in all)."
            ),
            details={
                "rare_levels": int(len(rare)),
                "levels": int(len(counts)),
                "rare_rows": rare_rows,
                "rare_share_threshold": _RARE_SHARE,
            },
            recommendation=(
                "Look at the rare levels (value_counts): they may be typing errors, "
                "joke entries or labels to merge. A model learns little from them."
            ),
            requires_review=False,
            affected_row_count=rare_rows,
            affected_row_ratio=rare_rows / rows,
        ))
    return issues


# --------------------------------------------------------------------------- #
# URL and free-text columns (D-125)
# --------------------------------------------------------------------------- #


def _role(series: pd.Series) -> str | None:
    sample = _text_sample(series)
    if sample is None or len(sample) < 8:
        return None
    if float(sample.str.match(_URL).mean()) >= _SHAPE_SHARE:
        return "url"
    words = sample.map(lambda value: len(value.split()))
    if (
        float(sample.str.len().median()) >= 40
        and float(words.median()) >= 6
        and sample.nunique() >= 0.5 * len(sample)
    ):
        return "free_text"
    return None


def is_url_or_free_text(series: pd.Series) -> bool:
    """Whether a column holds URLs or free text (reported as such, not as levels)."""
    return _role(series) is not None


def check_url_and_free_text(frame: pd.DataFrame, context: QualityContext) -> list[QualityIssue]:
    """Report URL and free-text columns as such."""
    issues: list[QualityIssue] = []
    for column in _columns(frame, context):
        role = _role(frame[column])
        if role is None:
            continue
        distinct = int(frame[column].nunique(dropna=True))
        what = "URLs" if role == "url" else "free text (sentences, not labels)"
        issues.append(QualityIssue(
            code="url_column" if role == "url" else "free_text_column",
            severity=Severity.INFO,
            column=column,
            message=f"Column {column!r} holds {what}: {distinct} distinct value(s).",
            details={"role": role, "unique_count": distinct},
            recommendation=(
                "It is not a category and one-hot encoding it is meaningless. Drop it "
                "from the inputs, or extract what you need from it first."
            ),
        ))
    return issues


# --------------------------------------------------------------------------- #
# Mojibake (D-125)
# --------------------------------------------------------------------------- #


def check_mojibake(frame: pd.DataFrame, context: QualityContext) -> list[QualityIssue]:
    """Report text cells holding UTF-8 read as Latin-1 (``Ã©``, ``â€™``, ``Ø§``)."""
    issues: list[QualityIssue] = []
    rows = len(frame)
    for column in _columns(frame, context):
        if _text_sample(frame[column]) is None:
            continue
        text = frame[column].dropna()
        text = text[text.map(lambda v: isinstance(v, str))].astype(str)
        cells = int(text.str.contains(_MOJIBAKE, regex=True).sum())
        if not cells:
            continue
        issues.append(QualityIssue(
            code="possible_mojibake",
            severity=Severity.WARNING,
            column=column,
            message=(
                f"Column {column!r} has {cells} cell(s) with character sequences such "
                "as 'Ã©' or 'â€™' that appear when UTF-8 text is read as Latin-1."
            ),
            details={"cell_count": cells},
            recommendation=(
                "Fix it at the source or re-read the file with the right encoding; a "
                "cell can often be repaired with value.encode('latin-1')"
                ".decode('utf-8'). Nothing was changed."
            ),
            requires_review=True,
            affected_row_count=cells,
            affected_row_ratio=cells / rows if rows else 0.0,
        ))
    return issues


# --------------------------------------------------------------------------- #
# Numbers written with markup (D-139)
# --------------------------------------------------------------------------- #

_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_PLAIN = re.compile(rf"^{_NUMBER}$")
#: Two numbers around a range separator. Group 2 is the separator with its
#: surrounding whitespace, so a spaced range can be told from ``555-1234``.
_RANGE = re.compile(
    rf"^({_NUMBER})(\s*(?:-|–|—|~|to)\s*)({_NUMBER})$", re.IGNORECASE
)
#: A footnote mark, or a unit: letters / symbols after the number. A suffix
#: never starts with ``/`` and a digit (``12/05/2021``), and a single letter
#: stuck to the number is a unit only for the common one-letter units, so a
#: house number ``12B`` is not one (Gate 8, W12).
_SUFFIX = re.compile(
    rf"^{_NUMBER}\s*(?:[*†]+|%|°[A-Za-z]?"
    r"|\s[A-Za-z/][A-Za-z0-9%°/. ]{0,15}"
    r"|[A-Za-z][A-Za-z][A-Za-z0-9%°/. ]{0,14}"
    r"|[LlmgKkM](?![A-Za-z0-9])"
    r"|/(?!\d)[A-Za-z0-9%°/. ]{1,15})$"
)
_DASHES = re.compile(r"^[-–—?]+$")
_DIGIT_SHAPE = re.compile(r"\d")
#: Date layouts a column of dates is written in; such a column is not markup.
_DATE_FORMATS = (
    "%Y-%m", "%Y/%m", "%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y",
    "%d-%m-%Y", "%m-%d-%Y", "%d.%m.%Y",
)

#: Share of the inspected values that must be numbers, with or without markup.
_MARKUP_NUMERIC_SHARE = 0.9

#: Share of the inspected values that must carry a range or a suffix.
_MARKUP_MIN_SHARE = 0.02


def check_numeric_with_markup(
    frame: pd.DataFrame, context: QualityContext
) -> list[QualityIssue]:
    """Report text columns of numbers written with ranges, suffixes or placeholders.

    On the first 1000 non-missing values: a value is a plain number, a range
    (``1915 - 2055``, ``10 to 12``), a number with a footnote or unit suffix
    (``250*``, ``120 hp``, ``8.5 L``), a number with thousands separators
    (``400,000``; W13), a placeholder (``-``, ``?`` or a
    configured missing-value marker), or other text. The column is reported
    when numbers with or without markup make up at least 90% of the values
    that are not placeholders and ranges or suffixes at least 2%. The finding
    gives each pattern's share and the cleaning to apply; nothing is converted,
    because the right reading of a range (midpoint, lower or upper bound) is a
    decision about the data.
    """
    issues: list[QualityIssue] = []
    markers = context.config.missing_value_markers
    for column in _columns(frame, context):
        sample = _text_sample(frame[column])
        if sample is None or len(sample) < 8:
            continue
        placeholder = marker_mask(sample, markers) | sample.str.match(_DASHES)
        values = sample[~placeholder]
        if values.empty:
            continue
        if _mostly_dates(values):
            continue
        plain = values.str.match(_PLAIN)
        ranged = ~plain & _ranges(values, plain)
        suffixed = ~plain & ~ranged & values.str.match(_SUFFIX)
        # Thousands separators ("400,000") parse as plain numbers here but not
        # in a numeric cast, so they count as markup too (W13 experiment 14).
        grouped = plain & values.str.contains(",", regex=False)
        marked = int(ranged.sum() + suffixed.sum() + grouped.sum())
        numeric = int(plain.sum()) + marked
        if numeric < _MARKUP_NUMERIC_SHARE * len(values) or marked < max(
            1, _MARKUP_MIN_SHARE * len(values)
        ):
            continue
        total = len(sample)
        shares = {
            "plain_number": int((plain & ~grouped).sum()) / total,
            "thousands_separated": int(grouped.sum()) / total,
            "range": int(ranged.sum()) / total,
            "number_with_suffix": int(suffixed.sum()) / total,
            "placeholder": int(placeholder.sum()) / total,
            "other_text": (len(values) - numeric) / total,
        }
        steps = []
        if ranged.any():
            steps.append(
                "ranges: decide per column whether a range stands for its midpoint, "
                "its lower or its upper bound (or keep both as two columns)"
            )
        if suffixed.any():
            steps.append(
                "suffixes: strip the footnote mark or unit after checking that every "
                "value uses the same unit"
            )
        if grouped.any():
            steps.append(
                "thousands separators: remove ',' before a numeric cast (for a CSV, "
                "read it with thousands=','), after checking that ',' is never the "
                "decimal mark"
            )
        if placeholder.any():
            steps.append("placeholders: read '-' and '?' as missing")
        issues.append(QualityIssue(
            code="possible_numeric_with_markup",
            severity=Severity.INFO,
            column=column,
            message=(
                f"Column {column!r} holds numbers written as text with markup: of "
                f"{total} inspected value(s), {shares['plain_number']:.0%} are plain "
                f"numbers, {shares['thousands_separated']:.0%} written with thousands "
                f"separators, {shares['range']:.0%} ranges, "
                f"{shares['number_with_suffix']:.0%} numbers with a suffix and "
                f"{shares['placeholder']:.0%} placeholders. It is read as text "
                "(a category) until it is cleaned."
            ),
            details={"inspected_count": total, "pattern_shares": shares},
            recommendation=(
                "Clean it into a number yourself -- " + "; ".join(steps) + ". "
                "Nothing was converted."
            ),
            requires_review=True,
        ))
    return issues
