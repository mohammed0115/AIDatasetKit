"""Central configuration.

Every threshold the library uses lives here. No component defines its own magic
number, so an analyst can see and change all tunable behaviour in one place, and
the effective settings can be serialised into a provenance record.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import pandas as pd

from aidatasetkit.core.exceptions import ConfigurationError

__all__ = ["KitConfig"]


@dataclass(frozen=True, slots=True)
class KitConfig:
    """Thresholds and defaults shared by every component.

    Attributes:
        random_state: Seed used for every splitter and every stochastic model.
        validation_size: Fraction of the training data held out for evaluation.
        shuffle: Whether splitters shuffle before splitting.
        missing_warning_threshold: Missing-value fraction above which a column is
            reported as a quality issue.
        near_constant_threshold: Dominant-value fraction above which a column is
            reported as near-constant.
        high_cardinality_threshold: Distinct-value count above which a
            categorical column is reported as high-cardinality.
        id_uniqueness_threshold: Uniqueness ratio above which a column is
            reported as identifier-like.
        outlier_iqr_multiplier: Multiplier applied to the IQR when flagging
            outliers with the Tukey rule.
        outlier_zscore_threshold: Absolute z-score above which a value is flagged
            when the z-score method is selected.
        leakage_correlation_threshold: Absolute correlation with the target above
            which a feature is flagged for leakage review. Heuristic only.
        leakage_group_min_features: Weak per-feature leakage signals (a
            many-valued feature that determines a class target only through
            some of its classes) are collapsed into one grouped advisory when at
            least this many features show one *and* they are at least
            ``leakage_group_min_share`` of the features. Signals inside a
            declared descriptor block are grouped at any count (D-111).
        leakage_group_min_share: Share of the features (0-1) that must show a
            weak signal before undeclared features are grouped; see
            ``leakage_group_min_features``.
        multicollinearity_vif_threshold: Variance inflation factor above which a
            numeric feature is flagged as largely redundant with the other
            numeric features. 10 is the conventional cutoff in regression
            diagnostics; a VIF below it is never flagged regardless of how the
            rest of the threshold is read.
        imbalance_threshold: Smallest acceptable ratio of the rarest class's
            row count to the largest class's row count. Below it the target is
            reported as imbalanced and accuracy as potentially misleading. The
            default 0.2 reports a largest class with more than five times the
            rows of the rarest. Relative to balance, so a balanced target is
            never reported whatever its number of classes (D-069; before it
            this was an absolute share of rows, which flagged every balanced
            target with more than five classes).
        dense_encoding_warning_categories: Total one-hot category count above
            which a dense-only model is reported as a memory risk.
        numeric_text_ratio_threshold: Fraction of a text column's values that must
            parse as numbers before the column is reported as numeric data stored
            as text.
        numeric_text_coerce_ratio: Fraction of a text column's inspected values
            (missing-value markers aside) that must parse as numbers before
            training converts the column to numbers on its own, with a caveat,
            instead of holding it back (D-112). The values that fail to parse
            become missing. ``1.0`` converts only columns that parse entirely.
        missing_value_markers: Cell texts that usually mean "missing" (compared
            after trimming spaces, ignoring case). They are *reported*, never
            rewritten: the quality report counts them per column and the
            numbers-stored-as-text test ignores them (D-113).
        sentinel_codes: Numeric codes that often stand for "unknown" or "not
            applicable" (97/98/99, 999, 9999, -1). A column where one of them
            sits far outside the column's ordinary range is reported as a
            possible sentinel code; nothing is rewritten (D-113).
        leakage_association_warning_threshold: Absolute rank or linear
            correlation of one numeric feature with a numeric target at or
            above which the feature is reported as a possible derived leak
            (warning), below the ``leakage_correlation_threshold`` reading of
            an extreme association (D-114).
        leakage_derived_r2_threshold: Share of the variance of the log target
            explained by a product or ratio of two positive features (a
            log-linear fit on a bounded sample) at or above which the pair is
            reported as a possible derived leak (D-114).
        task_detection_max_classes: Upper bound on distinct target values for an
            integer target to be read as classification.
        task_detection_unique_ratio: Upper bound on the distinct-to-row ratio for
            an integer target to be read as classification.
        probability_column: Output column name for binary-classification
            probabilities.
        predicted_class_column: Output column name for multiclass predictions.
        prediction_column: Output column name for regression predictions.
        reveal_category_labels: Opt-in (D-138, a privacy decision): with
            redaction on, the labels of a column with at most 50 levels whose
            values are all short (at most 40 characters) and that is not
            id-like are shown in clear text in the findings (a class name, a
            constant code) instead of a digest. Off by default. Recorded in the
            config only when on.
        expected_datetime_cadence: Optional positive fixed duration applied to
            native datetime columns for gap and off-grid analysis. ``None``
            leaves cadence unknown and disables gap classification.
    """

    random_state: int = 42
    validation_size: float = 0.2
    shuffle: bool = True

    missing_warning_threshold: float = 0.2
    near_constant_threshold: float = 0.98
    high_cardinality_threshold: int = 50
    id_uniqueness_threshold: float = 0.95
    outlier_iqr_multiplier: float = 1.5
    outlier_zscore_threshold: float = 3.0
    leakage_correlation_threshold: float = 0.98
    leakage_group_min_features: int = 10
    leakage_group_min_share: float = 0.2
    multicollinearity_vif_threshold: float = 10.0
    imbalance_threshold: float = 0.2
    dense_encoding_warning_categories: int = 1000
    numeric_text_ratio_threshold: float = 0.75
    numeric_text_coerce_ratio: float = 0.95
    missing_value_markers: tuple[str, ...] = (
        "", "?", "-", "--", "null", "na", "n/a", "none", "nan", "#n/a",
        "غير معروف", "لا يوجد",
    )
    sentinel_codes: tuple[float, ...] = (-1.0, 97.0, 98.0, 99.0, 999.0, 9999.0, 99999.0)
    leakage_association_warning_threshold: float = 0.95
    leakage_derived_r2_threshold: float = 0.999
    reveal_category_labels: bool = False

    task_detection_max_classes: int = 20
    task_detection_unique_ratio: float = 0.05

    probability_column: str = "predicted_probability"
    predicted_class_column: str = "predicted_class"
    prediction_column: str = "prediction"
    expected_datetime_cadence: str | None = None

    def __post_init__(self) -> None:
        self._require_seed("random_state", self.random_state)
        self._require_open_unit_interval("validation_size", self.validation_size)
        self._require_closed_unit_interval("missing_warning_threshold", self.missing_warning_threshold)
        self._require_closed_unit_interval("near_constant_threshold", self.near_constant_threshold)
        self._require_closed_unit_interval("id_uniqueness_threshold", self.id_uniqueness_threshold)
        self._require_closed_unit_interval("leakage_correlation_threshold", self.leakage_correlation_threshold)
        self._require_closed_unit_interval("leakage_group_min_share", self.leakage_group_min_share)
        if (isinstance(self.leakage_group_min_features, bool)
                or not isinstance(self.leakage_group_min_features, int)
                or self.leakage_group_min_features < 2):
            raise ConfigurationError(
                "leakage_group_min_features must be an integer of at least 2, got "
                f"{self.leakage_group_min_features!r}."
            )
        self._require_open_unit_interval("imbalance_threshold", self.imbalance_threshold)
        self._require_closed_unit_interval("task_detection_unique_ratio", self.task_detection_unique_ratio)
        self._require_closed_unit_interval(
            "numeric_text_ratio_threshold", self.numeric_text_ratio_threshold
        )
        self._require_closed_unit_interval(
            "numeric_text_coerce_ratio", self.numeric_text_coerce_ratio
        )
        self._require_closed_unit_interval(
            "leakage_association_warning_threshold",
            self.leakage_association_warning_threshold,
        )
        self._require_closed_unit_interval(
            "leakage_derived_r2_threshold", self.leakage_derived_r2_threshold
        )
        self._normalise_markers_and_codes()

        if self.high_cardinality_threshold < 1:
            raise ConfigurationError(
                f"high_cardinality_threshold must be at least 1, got {self.high_cardinality_threshold}."
            )
        if self.dense_encoding_warning_categories < 1:
            raise ConfigurationError(
                "dense_encoding_warning_categories must be at least 1, "
                f"got {self.dense_encoding_warning_categories}."
            )
        if self.task_detection_max_classes < 2:
            raise ConfigurationError(
                f"task_detection_max_classes must be at least 2, got {self.task_detection_max_classes}."
            )
        if self.outlier_iqr_multiplier <= 0:
            raise ConfigurationError(
                f"outlier_iqr_multiplier must be positive, got {self.outlier_iqr_multiplier}."
            )
        if self.outlier_zscore_threshold <= 0:
            raise ConfigurationError(
                f"outlier_zscore_threshold must be positive, got {self.outlier_zscore_threshold}."
            )
        import math
        import numbers

        vif_threshold = self.multicollinearity_vif_threshold
        if isinstance(vif_threshold, bool) or not isinstance(vif_threshold, numbers.Real):
            raise ConfigurationError(
                "multicollinearity_vif_threshold must be a number, got "
                f"{type(vif_threshold).__name__} ({vif_threshold!r})."
            )
        if not math.isfinite(vif_threshold):
            # NaN compares false with everything, so every VIF would pass a
            # "below the threshold" test as not-below and be flagged; infinity
            # would silently switch the check off. Neither is a threshold.
            raise ConfigurationError(
                "multicollinearity_vif_threshold must be finite, got "
                f"{vif_threshold!r}. To stop the check from running, leave it out "
                "of the inspector's checks instead."
            )
        if vif_threshold <= 1.0:
            raise ConfigurationError(
                "multicollinearity_vif_threshold must be greater than 1, got "
                f"{self.multicollinearity_vif_threshold}. A variance inflation "
                "factor is never below 1, so a threshold at or below it would "
                "flag every numeric feature regardless of the data."
            )

        for name in ("probability_column", "predicted_class_column", "prediction_column"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(f"{name} must be a non-empty string, got {value!r}.")
        self._validate_datetime_cadence()

    def _normalise_markers_and_codes(self) -> None:
        """Store the markers trimmed and case-folded, the codes as floats (D-113)."""
        markers = self.missing_value_markers
        if isinstance(markers, (str, bytes)) or not all(isinstance(m, str) for m in markers):
            raise ConfigurationError(
                "missing_value_markers must be a sequence of strings, got "
                f"{markers!r}. Pass ('?',) to name one marker."
            )
        object.__setattr__(
            self, "missing_value_markers",
            tuple(dict.fromkeys(m.strip().casefold() for m in markers)),
        )
        codes = self.sentinel_codes
        try:
            floats = tuple(float(c) for c in codes)
        except (TypeError, ValueError) as error:
            raise ConfigurationError(
                f"sentinel_codes must be a sequence of numbers, got {codes!r}."
            ) from error
        if isinstance(codes, (str, bytes)) or any(
            isinstance(c, bool) or f != f for c, f in zip(codes, floats)
        ):
            raise ConfigurationError(
                f"sentinel_codes must be a sequence of finite numbers, got {codes!r}."
            )
        object.__setattr__(self, "sentinel_codes", tuple(dict.fromkeys(floats)))

    def _validate_datetime_cadence(self) -> None:
        value = self.expected_datetime_cadence
        if value is None:
            return
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(
                "expected_datetime_cadence must be a positive fixed-duration "
                f"string or None, got {value!r}."
            )
        message = (
            "expected_datetime_cadence must be a positive, finite, fixed "
            "duration representable by pandas."
        )
        try:
            cadence = pd.Timedelta(value)
            positive = not pd.isna(cadence) and cadence > pd.Timedelta(0)
            normalized = cadence.isoformat() if positive else None
            representable = normalized is not None and not pd.isna(pd.Timedelta(normalized))
        except (TypeError, ValueError, OverflowError) as error:
            raise ConfigurationError(message) from error
        if not representable:
            raise ConfigurationError(message)
        object.__setattr__(self, "expected_datetime_cadence", normalized)

    @staticmethod
    def _require_seed(name: str, value: Any) -> None:
        """Refuse a seed that is not a plain integer.

        The field is annotated ``int`` and nothing enforced it, so a
        ``numpy.random.RandomState`` or ``Generator`` could be stored here and
        handed by reference to every consumer. That is not a seed: it is mutable
        state, and each draw advances it, so two runs configured identically
        produce different results. Splitting made the defect reachable through a
        supported public call, which is what turned it from a latent flaw into
        one worth refusing.

        ``numpy.int64`` and friends are accepted. They are immutable, they are
        exactly as deterministic as a Python ``int``, scikit-learn takes them
        everywhere, and ``np.arange(3)[0]`` produces one -- refusing them would
        turn an ordinary way of getting hold of a number into an error, and the
        message about mutable generator state would be untrue of them.

        ``bool`` is excluded explicitly. It is a subclass of ``int``, so
        ``random_state=True`` would otherwise be silently accepted as the seed 1.
        ``None`` is refused too: scikit-learn reads it as "draw from global
        entropy", which is the one thing a reproducibility contract cannot allow.

        The range is checked as well as the type. numpy accepts a seed in
        ``[0, 2**32 - 1]``, and a value outside it fails much later inside a
        splitter, where the error this library raises would blame
        ``validation_size`` for something ``random_state`` did.
        """
        import numbers

        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ConfigurationError(
                f"{name} must be an integer, got {type(value).__name__} "
                f"({value!r}). A generator object is mutable state rather than a "
                "seed -- every draw advances it, so two runs configured "
                "identically would not agree. Pass the integer you would have "
                "seeded that generator with."
            )
        if not 0 <= int(value) <= 2**32 - 1:
            raise ConfigurationError(
                f"{name} must lie between 0 and 2**32 - 1, got {value!r}. Outside "
                "that range numpy refuses it, and the refusal would arrive from a "
                "splitter several steps later."
            )

    @staticmethod
    def _require_open_unit_interval(name: str, value: float) -> None:
        if not 0.0 < float(value) < 1.0:
            raise ConfigurationError(f"{name} must lie strictly between 0 and 1, got {value!r}.")

    @staticmethod
    def _require_closed_unit_interval(name: str, value: float) -> None:
        if not 0.0 <= float(value) <= 1.0:
            raise ConfigurationError(f"{name} must lie between 0 and 1 inclusive, got {value!r}.")

    def replace(self, **changes: Any) -> KitConfig:
        """Return a new config with ``changes`` applied and re-validated."""
        unknown = set(changes) - {f.name for f in dataclasses.fields(self)}
        if unknown:
            raise ConfigurationError(f"Unknown configuration options: {sorted(unknown)}.")
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable mapping of every configured value.

        Settings added after the artifact's config fingerprint was fixed
        (:data:`_RECORDED_WHEN_CHANGED`) appear only when they differ from
        their default, so a default run keeps its fingerprint (the rule of
        NEW-CF-004); ``KitConfig(**config.to_dict())`` still round-trips.
        """
        values = dataclasses.asdict(self)
        for name in _RECORDED_WHEN_CHANGED:
            if values[name] == _DEFAULTS[name]:
                del values[name]
            elif isinstance(values[name], tuple):
                values[name] = list(values[name])
        return values


#: Settings recorded only when changed: the leakage grouping thresholds (D-111,
#: W9) and the W10 settings for numbers stored as text, missing-value markers,
#: sentinel codes and derived leaks (D-112..D-114).
_RECORDED_WHEN_CHANGED: tuple[str, ...] = (
    "leakage_group_min_features",
    "leakage_group_min_share",
    "numeric_text_coerce_ratio",
    "missing_value_markers",
    "sentinel_codes",
    "leakage_association_warning_threshold",
    "leakage_derived_r2_threshold",
    "reveal_category_labels",
)
_DEFAULTS: dict[str, Any] = dataclasses.asdict(KitConfig())
