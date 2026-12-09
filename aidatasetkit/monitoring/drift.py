"""Data drift per column between reference rows and current rows (G2-MON-01).

Two kinds of reference:

* **a frame** (for example the training or validation rows): every shared
  column is compared with SciPy tests and distances (:mod:`.measures`), the
  p-values are adjusted for the number of tests (Benjamini-Hochberg,
  ``scipy.stats.false_discovery_control``), and each column gets a level from
  the stated thresholds;
* **a fitted or saved model only** (``TrainingResult``, a calibrated model,
  ``LoadedModel`` or ``ModelSignature``): the model keeps a *profile* of its
  training inputs, not the rows. From a profile the engine can tell the share
  of current values **outside the training range**, the share in **categories
  never seen** (when the categories were few enough to be listed), and **new
  missing values** (with an in-memory model, the training missing *rate*).
  It cannot run a distribution test, compute a PSI or see a shift that stays
  inside the training range; those columns say ``status="profile_only"``.

Nothing is fitted, refitted or replaced here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

from aidatasetkit.core.exceptions import MonitoringError
from aidatasetkit.lifecycle.types import LoadedModel, ModelSignature
from aidatasetkit.monitoring.measures import (
    DEFAULT_BINS,
    Comparison,
    categorical_comparison,
    numeric_comparison,
    threshold,
)
from aidatasetkit.monitoring.types import FeatureDrift, LEVELS

__all__ = [
    "DEFAULT_MAX_CATEGORIES",
    "ReferenceProfile",
    "compare_columns",
    "compare_with_profile",
    "family",
    "max_level",
    "reference_profile",
]

#: A categorical reference column with more distinct values than this is not
#: compared (it is usually an identifier or free text).
DEFAULT_MAX_CATEGORIES = 50


def family(dtype: Any) -> str:
    """``"boolean"``, ``"datetime"``, ``"numeric"`` or ``"text"``."""
    if is_bool_dtype(dtype):
        return "boolean"
    if is_datetime64_any_dtype(dtype):
        return "datetime"
    if is_numeric_dtype(dtype):
        return "numeric"
    return "text"


def max_level(*levels: str) -> str:
    """The strongest of the levels."""
    return max(levels, key=LEVELS.index)


# --------------------------------------------------------------------------- #
# Frame reference
# --------------------------------------------------------------------------- #


def compare_columns(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: Iterable[Any],
    *,
    bins: int = DEFAULT_BINS,
    max_categories: int = DEFAULT_MAX_CATEGORIES,
    thresholds: Mapping[str, float] | None = None,
) -> tuple[FeatureDrift, ...]:
    """Compare each named column of two frames; p-values adjusted across all tests."""
    overrides = dict(thresholds or {})
    raw = [
        _compare_column(str(c), reference[c], current[c], bins, max_categories, overrides)
        for c in columns
    ]
    return adjust_and_decide(raw, overrides)


def adjust_and_decide(
    raw: list[FeatureDrift], overrides: dict[str, float]
) -> tuple[FeatureDrift, ...]:
    """Benjamini-Hochberg adjust the tested p-values, then give each column its level."""
    from scipy.stats import false_discovery_control

    tested = [i for i, f in enumerate(raw) if f.status == "tested" and f.p_value is not None]
    adjusted = (
        false_discovery_control([raw[i].p_value for i in tested], method="bh")
        if tested else []
    )
    out = list(raw)
    for i, value in zip(tested, adjusted):
        out[i] = replace(raw[i], adjusted_p_value=float(min(1.0, value)))
    return tuple(_decide(f, overrides) for f in out)


def _compare_column(
    name: str, ref: pd.Series, cur: pd.Series, bins: int, max_categories: int,
    overrides: dict[str, float],
) -> FeatureDrift:
    ref_family, cur_family = family(ref.dtype), family(cur.dtype)
    kind = {"numeric": "numeric", "datetime": "datetime"}.get(ref_family, "categorical")
    base = _missing(name, kind, ref, cur, overrides)
    if ref_family != cur_family:
        return replace(base, status="type_changed", reason=(
            f"the column's type changed from {ref.dtype} to {cur.dtype}"
        ))
    if kind == "datetime":
        return replace(base, status="skipped", reason=(
            "datetime columns move forward by construction; compare their ranges instead"
        ))
    ref_values, cur_values = ref.dropna(), cur.dropna()
    base = replace(base, reference_rows=int(len(ref_values)), current_rows=int(len(cur_values)))
    minimum = threshold("min_rows", overrides)
    if len(ref_values) < minimum or len(cur_values) < minimum:
        return replace(base, status="insufficient", reason=(
            f"fewer than {minimum:g} non-missing values on one side"
        ))
    if kind == "categorical":
        distinct = int(ref_values.astype(str).nunique())
        if distinct > max_categories:
            return replace(base, status="skipped", reason=(
                f"{distinct} distinct reference values (more than max_categories="
                f"{max_categories}); looks like an identifier or free text"
            ))
        return _with(base, categorical_comparison(ref_values, cur_values))
    ref_array = np.asarray(ref_values, dtype="float64")
    cur_array = np.asarray(cur_values, dtype="float64")
    ref_array, cur_array = ref_array[np.isfinite(ref_array)], cur_array[np.isfinite(cur_array)]
    if ref_array.size < minimum or cur_array.size < minimum:
        return replace(base, status="insufficient", reason=(
            f"fewer than {minimum:g} finite values on one side"
        ))
    return _with(base, numeric_comparison(ref_array, cur_array, bins=bins))


def _missing(
    name: str, kind: str, ref: pd.Series, cur: pd.Series, overrides: dict[str, float]
) -> FeatureDrift:
    ref_rate = float(ref.isna().mean()) if len(ref) else None
    cur_rate = float(cur.isna().mean()) if len(cur) else None
    shift = (
        ref_rate is not None and cur_rate is not None
        and abs(cur_rate - ref_rate) >= threshold("missing_rate_shift", overrides)
    )
    return FeatureDrift(
        name=name, kind=kind, status="tested", level="none",
        reference_missing_rate=ref_rate, current_missing_rate=cur_rate, missing_shift=shift,
    )


def _with(base: FeatureDrift, numbers: Comparison) -> FeatureDrift:
    return replace(
        base,
        test=numbers.test,
        statistic=numbers.statistic,
        p_value=numbers.p_value,
        psi=numbers.psi,
        jensen_shannon=numbers.jensen_shannon,
        wasserstein=numbers.wasserstein,
        wasserstein_scaled=numbers.wasserstein_scaled,
        new_categories=numbers.new_categories,
        new_category_share=numbers.new_category_share,
        low_expected_counts=numbers.low_expected_counts,
    )


def _decide(feature: FeatureDrift, overrides: dict[str, float]) -> FeatureDrift:
    level = _base_level(feature, overrides)
    if feature.missing_shift:
        level = max_level(level, "moderate")
    return replace(feature, level=level)


def _base_level(f: FeatureDrift, overrides: dict[str, float]) -> str:
    if f.status == "type_changed":
        return "moderate"
    if f.status == "skipped":
        return "none"
    if f.status == "insufficient":
        return "unknown"
    if f.status == "profile_only":
        return _share_level(f, overrides)
    significant = (
        f.adjusted_p_value is not None and f.adjusted_p_value < threshold("alpha", overrides)
    )
    psi = f.psi or 0.0
    if significant and psi >= threshold("psi_major", overrides):
        return "major"
    if significant and psi >= threshold("psi_moderate", overrides):
        return "moderate"
    if significant or psi >= threshold("psi_moderate", overrides):
        return "minor"
    return "none"


def _share_level(f: FeatureDrift, overrides: dict[str, float]) -> str:
    shares = [s for s in (f.out_of_range_share, f.new_category_share) if s is not None]
    if f.current_rows is not None and f.current_rows < threshold("min_rows", overrides):
        return "unknown"
    share = max(shares, default=0.0)
    if share >= threshold("profile_share_major", overrides):
        return "major"
    if share >= threshold("profile_share_moderate", overrides):
        return "moderate"
    return "minor" if share > 0 else "none"


# --------------------------------------------------------------------------- #
# Profile reference (a model, no rows)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ReferenceProfile:
    """What a model recorded about one training column (no rows)."""

    name: str
    kind: str
    missing_rate: float | None
    minimum: float | None
    maximum: float | None
    categories: tuple[str, ...] | None


def reference_profile(model: Any) -> tuple[str, int | None, tuple[ReferenceProfile, ...]]:
    """``(source, training rows, columns)`` from a fitted or saved model.

    Raises:
        MonitoringError: When the object carries no input profile.
    """
    if isinstance(model, LoadedModel):
        rows = model.manifest.training.get("row_count")
        return "model_signature", _int(rows), _from_signature(model.signature)
    if isinstance(model, ModelSignature):
        return "model_signature", None, _from_signature(model)
    training = model if hasattr(model, "input_profile") else getattr(model, "training", None)
    profile = getattr(training, "input_profile", None)
    if training is None or not profile:
        raise MonitoringError(
            f"{type(model).__name__} carries no input profile. Pass the reference rows "
            "as a DataFrame, or a model fitted by this library (TrainingResult, "
            "CalibratedModel, LoadedModel) or its ModelSignature."
        )
    rows = int(training.train_row_count)
    return "training_profile", rows, tuple(
        ReferenceProfile(
            name=str(c.name), kind=c.kind,
            missing_rate=(c.missing / rows) if rows else None,
            minimum=c.minimum, maximum=c.maximum, categories=c.categories,
        )
        for c in profile
    )


def _from_signature(signature: ModelSignature) -> tuple[ReferenceProfile, ...]:
    # A signature records only whether training had missing values: "never"
    # is an exact rate of zero, "some" is an unknown rate.
    return tuple(
        ReferenceProfile(
            name=c.name, kind=c.kind, missing_rate=None if c.nullable else 0.0,
            minimum=c.minimum, maximum=c.maximum, categories=c.categories,
        )
        for c in signature.columns
    )


def _int(value: Any) -> int | None:
    return None if value is None else int(value)


def compare_with_profile(
    profile: tuple[ReferenceProfile, ...],
    current: pd.DataFrame,
    *,
    thresholds: Mapping[str, float] | None = None,
) -> tuple[tuple[FeatureDrift, ...], tuple[str, ...]]:
    """Per-column profile checks; returns the findings and the absent columns."""
    overrides = dict(thresholds or {})
    by_text = {str(c): c for c in current.columns}
    findings: list[FeatureDrift] = []
    absent: list[str] = []
    for entry in profile:
        if entry.name not in by_text:
            if entry.kind != "unused":
                absent.append(entry.name)
            continue
        findings.append(_decide(_profile_check(entry, current[by_text[entry.name]], overrides),
                                overrides))
    return tuple(findings), tuple(absent)


def _profile_check(
    entry: ReferenceProfile, values: pd.Series, overrides: dict[str, float]
) -> FeatureDrift:
    rate = float(values.isna().mean()) if len(values) else None
    shift = (
        entry.missing_rate is not None and rate is not None
        and abs(rate - entry.missing_rate) >= threshold("missing_rate_shift", overrides)
    )
    present = values.dropna()
    base = FeatureDrift(
        name=entry.name, kind=entry.kind, status="profile_only", level="none",
        current_rows=int(len(present)), reference_missing_rate=entry.missing_rate,
        current_missing_rate=rate, missing_shift=shift,
    )
    if entry.kind == "unused":
        return replace(base, kind="other", status="skipped",
                       reason="the model does not read this column")
    if entry.kind == "numeric":
        return _range_share(base, entry, present)
    if entry.categories is None:
        return replace(base, reason=(
            "the profile counts this column's categories but does not list them "
            "(too many); only missing values can be checked"
        ))
    known = set(entry.categories)
    text = present.astype(str)
    unseen = ~text.isin(known)
    return replace(
        base,
        new_categories=int(text[unseen].nunique()),
        new_category_share=float(unseen.mean()) if len(text) else 0.0,
        reason="profile only: categories are compared, not their frequencies",
    )


def _range_share(
    base: FeatureDrift, entry: ReferenceProfile, present: pd.Series
) -> FeatureDrift:
    if entry.minimum is None or entry.maximum is None:
        return replace(base, reason="the profile has no training range for this column")
    numbers = pd.to_numeric(present, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    numbers = numbers[np.isfinite(numbers)]
    outside = (numbers < entry.minimum) | (numbers > entry.maximum)
    return replace(
        base,
        out_of_range_share=float(outside.mean()) if numbers.size else 0.0,
        reason="profile only: the training range is compared, not the distribution",
    )
