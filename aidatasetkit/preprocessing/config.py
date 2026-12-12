"""Configuration for the preprocessing layer.

Separate from :class:`~aidatasetkit.core.config.KitConfig` because imputation
strategies and encoder policies are not modelling thresholds, and because this is
where an analyst exercises control: which columns are really identifiers, what
order an ordinal feature has, what to do with a category nobody saw during
training.

Every option here either states a fact the library cannot discover -- an ordering,
a semantic mapping -- or overrides a default the library chose conservatively.
Nothing here makes the library guess harder.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from aidatasetkit.core.exceptions import ConfigurationError
from aidatasetkit.core.types import jsonable

__all__ = [
    "NumericImputation",
    "CategoricalImputation",
    "NumericScaler",
    "HighCardinalityPolicy",
    "UnknownOrdinalPolicy",
    "NumericTextPolicy",
    "PreprocessingConfig",
]


class NumericImputation(StrEnum):
    """How a missing number is filled."""

    MEDIAN = "median"
    MEAN = "mean"
    CONSTANT = "constant"


class CategoricalImputation(StrEnum):
    """How a missing label is filled."""

    MOST_FREQUENT = "most_frequent"
    CONSTANT = "constant"


class NumericScaler(StrEnum):
    """Which scaler is used when the model asks for scaling."""

    STANDARD = "standard"
    MINMAX = "minmax"
    ROBUST = "robust"


class HighCardinalityPolicy(StrEnum):
    """What to do with a categorical column that has too many levels.

    ``REVIEW`` is the default and holds the column back. One-hot encoding a
    column with half a million levels produces half a million columns, and a
    memory failure is a poor way to learn that.
    """

    REVIEW = "review"
    ONEHOT = "onehot"
    #: One-hot of the ``top_levels`` most frequent levels in the training rows;
    #: every other level -- and a level never seen in training -- is pooled into
    #: one "infrequent" column (scikit-learn ``OneHotEncoder(max_categories=...,
    #: handle_unknown="infrequent_if_exist")``). Fitted on training rows only, so
    #: fold-safe; no target statistic is used (D-112).
    TOP_LEVELS = "top_levels"
    #: Each level replaced by its share of the training rows (frequency
    #: encoding), one numeric column per feature; a level unseen in training is
    #: 0. Fitted on training rows only -- inside each fold under
    #: ``cross_validate`` -- and no target statistic is used, so it cannot leak
    #: the label (04-C2, D-142). Target encoding is out of scope.
    FREQUENCY = "frequency"


class UnknownOrdinalPolicy(StrEnum):
    """What to do with an ordinal value that was never seen in training.

    ``ERROR`` is the default: an unknown value has no position in the ordering,
    and inventing one puts a number on the axis that means nothing.
    """

    ERROR = "error"
    ENCODE = "encode"


class NumericTextPolicy(StrEnum):
    """What to do with numbers stored as text.

    ``REVIEW`` is the default. Converting looks harmless and is not: the values
    that fail to parse become missing, and a column of sentinels turns into a
    column of imputed medians without anyone deciding that.
    """

    REVIEW = "review"
    CONVERT = "convert"


@dataclass(frozen=True, slots=True)
class PreprocessingConfig:
    """Strategies, policies, and analyst overrides.

    Attributes:
        numeric_imputation: Fill strategy for missing numbers.
        numeric_fill_value: Value used when ``numeric_imputation`` is constant.
        categorical_imputation: Fill strategy for missing labels.
        categorical_fill_value: Sentinel used when ``categorical_imputation`` is
            constant. If a real category already carries this value, the planner
            picks a non-colliding one and records it, so generated missings never
            merge with genuine data.
        numeric_scaler: Which scaler to use *if* the model requires scaling.
            Scaling is never applied merely because a column is numeric.
        ordinal_orders: The ordering of each ordinal feature, lowest first. The
            library never infers one.
        explicit_mappings: Analyst-supplied value-to-number mappings, replacing
            the encoder for those columns.
        numeric_features, nominal_features, ordinal_features: Role overrides.
        confirmed_id_columns: Columns the analyst confirms are identifiers. These
            are excluded outright rather than held for review.
        force_include: Columns to keep even when a default would hold them back.
        force_exclude: Columns to drop regardless of anything else.
        high_cardinality_policy: What to do with a many-levelled category.
        unknown_ordinal_policy: What to do with an unseen ordinal value.
        unknown_ordinal_value: Encoded value used when that policy is ``ENCODE``.
        numeric_text_policy: What to do with numbers stored as text.
        explicit_mapping_unknown_value: What an unmapped value becomes in a column
            with an explicit mapping. ``None`` -- the default -- makes an unmapped
            value an error naming the column and the offending values, rather
            than a number nobody chose.
        drop_exact_target_duplicates: Whether a feature the quality inspector
            proved equal to the target is excluded. True by default -- that
            finding is certain, not heuristic.
        top_levels: Levels kept as their own column under
            ``high_cardinality_policy="top_levels"`` (the rest are pooled).
            Recorded in :meth:`to_dict` only when changed.
        decomposition: ``"pca"``, ``"ica"`` or ``"umap"`` (extra ``embedding``)
            to reduce the prepared matrix before the model, fitted on the
            training rows only (inside each fold under ``cross_validate``);
            ``None`` (default) for none. See
            :mod:`aidatasetkit.preprocessing.decomposition` (W13, D-149).
        n_components: Components kept by ``decomposition``: a whole number, or
            for PCA a variance share in (0, 1); ``None`` means 0.95 for PCA.
        decomposition_seed: Seed of the decomposition. Default 42.
            The three are recorded in :meth:`to_dict` only when a decomposition
            is set, so a configuration without one keeps its identity.
    """

    numeric_imputation: NumericImputation = NumericImputation.MEDIAN
    numeric_fill_value: float = 0.0
    categorical_imputation: CategoricalImputation = CategoricalImputation.MOST_FREQUENT
    categorical_fill_value: str = "__missing__"
    numeric_scaler: NumericScaler = NumericScaler.STANDARD

    ordinal_orders: Mapping[Hashable, Sequence[Any]] = field(default_factory=dict)
    explicit_mappings: Mapping[Hashable, Mapping[Any, Any]] = field(default_factory=dict)

    numeric_features: tuple[Hashable, ...] = ()
    nominal_features: tuple[Hashable, ...] = ()
    ordinal_features: tuple[Hashable, ...] = ()
    confirmed_id_columns: tuple[Hashable, ...] = ()
    force_include: tuple[Hashable, ...] = ()
    force_exclude: tuple[Hashable, ...] = ()

    high_cardinality_policy: HighCardinalityPolicy = HighCardinalityPolicy.REVIEW
    unknown_ordinal_policy: UnknownOrdinalPolicy = UnknownOrdinalPolicy.ERROR
    unknown_ordinal_value: int = -1
    numeric_text_policy: NumericTextPolicy = NumericTextPolicy.REVIEW
    explicit_mapping_unknown_value: float | None = None
    drop_exact_target_duplicates: bool = True
    top_levels: int = 50
    decomposition: str | None = None
    n_components: int | float | None = None
    decomposition_seed: int = 42

    def __post_init__(self) -> None:
        object.__setattr__(self, "numeric_imputation", NumericImputation(self.numeric_imputation))
        object.__setattr__(
            self, "categorical_imputation", CategoricalImputation(self.categorical_imputation)
        )
        object.__setattr__(self, "numeric_scaler", NumericScaler(self.numeric_scaler))
        object.__setattr__(
            self, "high_cardinality_policy", HighCardinalityPolicy(self.high_cardinality_policy)
        )
        object.__setattr__(
            self, "unknown_ordinal_policy", UnknownOrdinalPolicy(self.unknown_ordinal_policy)
        )
        object.__setattr__(self, "numeric_text_policy", NumericTextPolicy(self.numeric_text_policy))
        from aidatasetkit.preprocessing.decomposition import check_decomposition

        check_decomposition(self.decomposition, self.n_components)
        if (isinstance(self.top_levels, bool) or not isinstance(self.top_levels, int)
                or self.top_levels < 1):
            raise ConfigurationError(
                f"top_levels must be a whole number of at least 1, got {self.top_levels!r}."
            )

        for name in (
            "numeric_features",
            "nominal_features",
            "ordinal_features",
            "confirmed_id_columns",
            "force_include",
            "force_exclude",
        ):
            value = getattr(self, name)
            if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
                raise ConfigurationError(
                    f"{name} must be a sequence of column labels, not a single "
                    f"{type(value).__name__}. Pass ({value!r},) to name one column."
                )
            object.__setattr__(self, name, tuple(value))

        for name in (
            "numeric_fill_value",
            "explicit_mapping_unknown_value",
            "unknown_ordinal_value",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError) as error:
                raise ConfigurationError(
                    f"{name} must be a number, got {value!r}."
                ) from error
            if not math.isfinite(number):
                # Imputing with an infinity puts a value in the matrix that no
                # estimator can fit, and NaN would make a fill value that fills
                # nothing -- and that compares unequal to itself, so a plan could
                # not even be matched against the configuration that made it.
                raise ConfigurationError(
                    f"{name} must be a finite number, got {value!r}. "
                    "Imputing with it would put a value in the feature matrix that "
                    "no model can be fitted on."
                )

        if not isinstance(self.categorical_fill_value, str) or not self.categorical_fill_value:
            raise ConfigurationError(
                "categorical_fill_value must be a non-empty string, got "
                f"{self.categorical_fill_value!r}."
            )
        for label, order in self.ordinal_orders.items():
            if isinstance(order, (str, bytes)) or not isinstance(order, Sequence):
                raise ConfigurationError(
                    f"The ordinal order for {label!r} must be a sequence of values "
                    "from lowest to highest."
                )
            if len(order) < 2:
                raise ConfigurationError(
                    f"The ordinal order for {label!r} needs at least two levels, got "
                    f"{list(order)}."
                )
            if len(set(map(str, order))) != len(order):
                raise ConfigurationError(
                    f"The ordinal order for {label!r} repeats a level: {list(order)}."
                )

        overlap = set(self.force_include) & set(self.force_exclude)
        if overlap:
            raise ConfigurationError(
                f"Columns cannot be both force-included and force-excluded: "
                f"{sorted(map(str, overlap))}."
            )

    def replace(self, **changes: Any) -> PreprocessingConfig:
        """Return a new configuration with ``changes`` applied and re-validated."""
        unknown = set(changes) - {f.name for f in dataclasses.fields(self)}
        if unknown:
            raise ConfigurationError(f"Unknown preprocessing options: {sorted(unknown)}.")
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable mapping of every configured value."""
        values = {
            field_.name: jsonable(getattr(self, field_.name))
            for field_ in dataclasses.fields(self)
        }
        # Added in W10: recorded only when changed, so a default configuration
        # keeps the mapping (and every plan identity built from it) it had.
        if self.top_levels == 50:
            del values["top_levels"]
        # Added in W13: recorded only when a decomposition is set (D-149).
        if self.decomposition is None:
            for key in ("decomposition", "n_components", "decomposition_seed"):
                del values[key]
        return values
