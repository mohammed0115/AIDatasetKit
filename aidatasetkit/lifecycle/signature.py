"""The input signature of a model, and the check every inference frame passes (G2-LIF-03).

The signature is built from what training recorded about its feature columns
(:mod:`aidatasetkit.training.inputs`). At inference a frame is compared with it
before the model sees a row:

* a column the fitted preprocessor reads is **missing** -> refused, all of
  them named (:class:`~aidatasetkit.core.exceptions.InputSignatureError`);
* a column the signature does not know -> **ignored and reported**; the
  target column, if present, likewise;
* a column the model does not read (excluded by the plan) may be absent;
* dtypes follow :data:`COERCION_RULES`, stated here and nowhere else;
* a categorical value never seen in training -> **reported** (the fitted
  encoder maps it to all zeros);
* a numeric value outside the training range -> **counted** (a caveat, not a
  refusal: the model extrapolates);
* missing values in a column that had none in training -> **reported** (the
  fitted imputer fills them).

The caller's frame is never modified; a coerced column lives in a copy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
)

from aidatasetkit.core.exceptions import InputSignatureError
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.lifecycle.types import ColumnSignature, ModelSignature, SignatureReport

__all__ = [
    "COERCION_RULES",
    "SignatureAccumulator",
    "check_frame",
    "signature_from_training",
]

#: How an incoming column's dtype is reconciled with the training dtype.
#: Keyed by (training family, incoming family); anything not listed passes
#: unchanged. Families: numeric, boolean, datetime, text (object, string,
#: category).
COERCION_RULES: dict[tuple[str, str], str] = {
    ("numeric", "text"): (
        "parsed with pandas.to_numeric; a present value that does not parse is refused"
    ),
    ("numeric", "boolean"): "read as 0/1 by the numeric caster",
    ("numeric", "datetime"): "refused: a timestamp is not the number the model learned",
}

_EXAMPLES = 5


def signature_from_training(training: Any) -> ModelSignature:
    """Build the signature of a fitted :class:`~aidatasetkit.training.TrainingResult`."""
    plan = training.preprocessor.plan
    required = {str(c) for c in plan.included_features}
    columns = tuple(
        ColumnSignature(
            name=str(entry.name),
            dtype=entry.dtype,
            kind=entry.kind,
            required=str(entry.name) in required,
            nullable=entry.missing > 0,
            minimum=entry.minimum,
            maximum=entry.maximum,
            categories=entry.categories,
            category_count=entry.category_count,
        )
        for entry in training.input_profile
    )
    target = plan.target_name
    return ModelSignature(columns=columns, target=None if target is None else str(target))


def _family(dtype: Any) -> str:
    if is_bool_dtype(dtype):
        return "boolean"
    if is_datetime64_any_dtype(dtype):
        return "datetime"
    if is_numeric_dtype(dtype):
        return "numeric"
    return "text"


def _training_family(entry: ColumnSignature) -> str:
    try:
        return _family(pd.api.types.pandas_dtype(entry.dtype))
    except TypeError:
        return "text"


@dataclass
class SignatureAccumulator:
    """Sums the findings of many chunks into one :class:`SignatureReport`."""

    signature: ModelSignature
    id_column: str | None = None
    rows: int = 0
    extra: dict[str, None] = field(default_factory=dict)
    target_present: bool = False
    absent_unused: dict[str, None] = field(default_factory=dict)
    coerced: dict[str, tuple[str, str, str, str]] = field(default_factory=dict)
    unseen_rows: dict[str, int] = field(default_factory=dict)
    unseen_values: dict[str, set[str]] = field(default_factory=dict)
    below: dict[str, int] = field(default_factory=dict)
    above: dict[str, int] = field(default_factory=dict)
    rows_out_of_range: int = 0
    new_missing: dict[str, int] = field(default_factory=dict)

    def check(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Check one chunk, record its findings, return it (coerced copy if needed)."""
        by_text = {str(c): c for c in frame.columns}
        self._require_columns(by_text)
        self._note_columns(by_text)
        prepared = self._coerce(frame, by_text)
        self._measure(prepared, by_text)
        self.rows += int(len(frame))
        return prepared

    def _require_columns(self, by_text: dict[str, Any]) -> None:
        missing = [name for name in self.signature.required_columns if name not in by_text]
        if missing:
            raise InputSignatureError(
                f"The rows lack {len(missing)} column(s) the model needs: {missing}. "
                f"Required: {list(self.signature.required_columns)}. Add them (a missing "
                "value is allowed; a missing column is not)."
            )

    def _note_columns(self, by_text: dict[str, Any]) -> None:
        known = {c.name for c in self.signature.columns}
        target = self.signature.target
        for name in by_text:
            if name == target:
                self.target_present = True
            elif name not in known and name != self.id_column:
                self.extra.setdefault(name)
        for entry in self.signature.columns:
            if not entry.required and entry.name not in by_text:
                self.absent_unused.setdefault(entry.name)

    def _coerce(self, frame: pd.DataFrame, by_text: dict[str, Any]) -> pd.DataFrame:
        replaced: dict[Any, pd.Series] = {}
        for entry in self.signature.columns:
            if not entry.required or _training_family(entry) != "numeric":
                continue
            label = by_text[entry.name]
            series = frame[label]
            incoming = _family(series.dtype)
            if incoming == "datetime":
                raise InputSignatureError(
                    f"Column {entry.name!r} holds timestamps ({series.dtype}); the model was "
                    f"trained on numbers ({entry.dtype}). {COERCION_RULES[('numeric', 'datetime')]}."
                )
            if incoming == "boolean":
                self.coerced[entry.name] = (
                    entry.name, str(series.dtype), entry.dtype, COERCION_RULES[("numeric", "boolean")]
                )
            elif incoming == "text":
                replaced[label] = _parse_numbers(entry.name, series)
                self.coerced[entry.name] = (
                    entry.name, str(series.dtype), "float64", COERCION_RULES[("numeric", "text")]
                )
        return _replace_columns(frame, replaced) if replaced else frame

    def _measure(self, frame: pd.DataFrame, by_text: dict[str, Any]) -> None:
        outside = np.zeros(len(frame), dtype=bool)
        for entry in self.signature.columns:
            if not entry.required:
                continue
            series = frame[by_text[entry.name]]
            missing = int(series.isna().sum())
            if missing and not entry.nullable:
                self.new_missing[entry.name] = self.new_missing.get(entry.name, 0) + missing
            if entry.kind == "numeric":
                outside |= self._range(entry, series)
            elif entry.kind == "categorical" and entry.categories is not None:
                self._unseen(entry, series)
        self.rows_out_of_range += int(outside.sum())

    def _range(self, entry: ColumnSignature, series: pd.Series) -> np.ndarray:
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        low = values < entry.minimum if entry.minimum is not None else np.zeros(len(values), bool)
        high = values > entry.maximum if entry.maximum is not None else np.zeros(len(values), bool)
        if low.any() or high.any():
            self.below[entry.name] = self.below.get(entry.name, 0) + int(low.sum())
            self.above[entry.name] = self.above.get(entry.name, 0) + int(high.sum())
        return low | high

    def _unseen(self, entry: ColumnSignature, series: pd.Series) -> None:
        known = set(entry.categories or ())
        present = series.dropna().map(str)
        mask = ~present.isin(known)
        if mask.any():
            self.unseen_rows[entry.name] = self.unseen_rows.get(entry.name, 0) + int(mask.sum())
            self.unseen_values.setdefault(entry.name, set()).update(present[mask].unique())

    def report(self) -> SignatureReport:
        """The findings so far, with guidance."""
        names = [c.name for c in self.signature.columns]
        unseen = tuple(
            (name, self.unseen_rows[name], len(self.unseen_values[name]),
             tuple(sorted(self.unseen_values[name])[:_EXAMPLES]))
            for name in names if name in self.unseen_rows
        )
        ranges = tuple(
            (name, self.below[name], self.above[name]) for name in names if name in self.below
        )
        missing = tuple((name, self.new_missing[name]) for name in names if name in self.new_missing)
        return SignatureReport(
            rows=self.rows,
            extra_columns=tuple(self.extra),
            target_present=self.target_present,
            absent_unused=tuple(self.absent_unused),
            coerced=tuple(self.coerced[name] for name in names if name in self.coerced),
            unseen_categories=unseen,
            out_of_range=ranges,
            rows_out_of_range=self.rows_out_of_range,
            new_missing=missing,
            guidance=self._guidance(unseen, ranges, missing),
        )

    def _guidance(self, unseen: tuple, ranges: tuple, missing: tuple) -> Any:
        rows = self.rows
        caveats = [
            _range_caveat(self.rows_out_of_range, rows, ranges),
            _unseen_caveat(unseen),
            _missing_caveat(missing),
            (f"Ignored column(s) the model does not know: {list(self.extra)}."
             if self.extra else None),
            ("The target column was present and was ignored." if self.target_present else None),
            (f"Coerced column(s): {[c[0] for c in self.coerced.values()]} (see the rules)."
             if self.coerced else None),
        ]
        return build_guidance(
            f"{rows} row(s) checked against the model's signature: "
            f"{self.rows_out_of_range} with a value outside the training range, "
            f"{sum(n for _, n, _, _ in unseen)} with an unseen category.",
            caveats,
            [
                "Rows outside the training range or with unseen categories are "
                "extrapolations; review them before acting on their predictions."
                if self.rows_out_of_range or unseen else None,
            ],
        )


def check_frame(
    signature: ModelSignature, frame: pd.DataFrame, *, id_column: str | None = None
) -> tuple[pd.DataFrame, SignatureReport]:
    """Check one frame against ``signature``; return the frame to predict on and the report."""
    accumulator = SignatureAccumulator(signature, id_column=id_column)
    prepared = accumulator.check(frame)
    return prepared, accumulator.report()


def _parse_numbers(name: str, series: pd.Series) -> pd.Series:
    parsed = pd.to_numeric(series, errors="coerce")
    failed = series.notna() & parsed.isna()
    if failed.any():
        examples = [str(v) for v in series[failed].unique()[:_EXAMPLES]]
        raise InputSignatureError(
            f"Column {name!r} was numeric in training, and {int(failed.sum())} value(s) "
            f"here are text that is not a number, for example {examples}. Correct or "
            "remove them; a value is never guessed."
        )
    return parsed.astype("float64")


def _replace_columns(frame: pd.DataFrame, replaced: dict[Any, pd.Series]) -> pd.DataFrame:
    copy = frame.copy()
    for label, series in replaced.items():
        copy[label] = series
    return copy


def _range_caveat(rows_out: int, rows: int, ranges: tuple) -> str | None:
    if not rows_out:
        return None
    columns = ", ".join(f"{name} ({lo} below, {hi} above)" for name, lo, hi in ranges)
    return (
        f"Inputs outside the training range: {rows_out} of {rows} row(s) [{columns}]. "
        "The model never saw such values; its predictions there are extrapolations."
    )


def _unseen_caveat(unseen: tuple) -> str | None:
    if not unseen:
        return None
    parts = ", ".join(f"{name} ({n} rows, e.g. {list(ex)})" for name, n, _, ex in unseen)
    return (
        f"Categories never seen in training: {parts}. The encoder treats them as "
        "'none of the known categories'."
    )


def _missing_caveat(missing: tuple) -> str | None:
    if not missing:
        return None
    parts = ", ".join(f"{name} ({n} rows)" for name, n in missing)
    return (
        f"Missing values in column(s) that had none in training: {parts}. They are "
        "filled the way training filled gaps, which the model never had to rely on."
    )
