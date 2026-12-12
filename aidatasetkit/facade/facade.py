"""One entry point over the whole library, and nothing of its own.

Every method here delegates. The task comes from the detector, the summary from
the profiler, the statistics from the statistics engine, the findings from the
quality inspector, the plan from the planner, the split and the fit and the
metrics from the training layer, the labels from the target encoder. Not one line
of this module decides anything about data.

That is the point. A facade that reimplemented a check "for convenience" would be
a second AIDatasetKit hiding behind a friendlier name, and the two would disagree
eventually -- quietly, and in the direction nobody was watching.

What it does own is *sequence and state*: which results exist, which are stale,
and what a method needs before it can run. Loading a new frame discards
everything derived from the old one. Selecting a different model discards the fit
of the previous one. Those are the failures a session object exists to prevent.

.. rubric:: What it deliberately does not do

There is no ``run()``, no ``auto()``, no ``best_model()``. Comparison ranks;
choosing is a person's job, and a facade that quietly trained rank one would be
teaching that the ranking is an answer rather than a measurement. There is no
tuning and no persistence -- those are absent from the library, and a
convenience method cannot conjure them. Cross-validation (Gen II) is a stateless
delegate to :mod:`aidatasetkit.validation`: it takes a frame and touches no
session state, so it can never see the external test frame.

.. rubric:: The escape hatch

This class is optional. Every component it calls is public and composable, and an
analyst who wants the plan before the fit, or three preprocessors side by side,
should use them directly. The facade exists to shorten the syntax of the common
path, not to become the only path.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import pandas as pd

from aidatasetkit.contracts.relationship import SchemaCompatibilityPolicy
from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import (
    SchemaError,
    TrainingError,
    WorkflowStateError,
)
from aidatasetkit.core.limits import KitLimits
from aidatasetkit.core.types import (
    DatasetProfile,
    QualityReport,
    TargetProfile,
    TaskType,
)
from aidatasetkit.evidence import Verdict
from aidatasetkit.facade.state import FinalEvaluation, Stage
from aidatasetkit.ingestion import IngestionLimits, load_table
from aidatasetkit.models import ModelFactory
from aidatasetkit.preprocessing import (
    PreprocessingConfig,
    PreprocessingPlanner,
)
from aidatasetkit.prediction import PredictionResult, predict_frame
from aidatasetkit.profiling import DataProfiler, DataQualityInspector, TaskDetector
from aidatasetkit.profiling.task_detector import UNRESOLVED
from aidatasetkit.statistics import DescriptiveSummary, StatisticsEngine
from aidatasetkit.training import (
    ClusteringResult,
    ComparisonResult,
    DataSplit,
    ModelComparator,
    ModelTrainer,
    TrainingResult,
)

if TYPE_CHECKING:  # parameter and result types of the delegates (ARCH-004); imported lazily at runtime
    import os
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from pathlib import Path

    import numpy as np

    from aidatasetkit.anomaly import AnomalyResult as RowAnomalyResult
    from aidatasetkit.contracts.discovery import DiscoveryLimits, DiscoveryReport
    from aidatasetkit.contracts.relationship import (
        RelationshipContract,
        RelationshipValidationReport,
        RelationshipViolation,
    )
    from aidatasetkit.core.arrays import NanPolicy
    from aidatasetkit.evidence.agent_context import DeclaredRelationship, MultiDatasetLimits
    from aidatasetkit.evidence.context_types import (
        AnalyticalContext,
        AnalyticalKind,
        ContextLimits,
        SectionStatus,
    )
    from aidatasetkit.evidence.types import AuditArtifact
    from aidatasetkit.evidence.run_record import OperationRecord, OperationStatus, RunRecord
    from aidatasetkit.ingestion.structured import FlattenedRecords, FlattenLimits
    from aidatasetkit.segmentation.api import (
        SegmentAssignment,
        SegmentProfile,
        WeightedMetricResult,
    )
    from aidatasetkit.segmentation.scoring_inputs import Direction, ScoringInputs
    from aidatasetkit.statistics.association import CategoricalAssociationResult
    from aidatasetkit.statistics.bivariate import CorrelationMethod
    from aidatasetkit.statistics.comparison import ComparisonTestResult
    from aidatasetkit.statistics.eda_report import EdaReport
    from aidatasetkit.statistics.multivariate import MultivariateSummary
    from aidatasetkit.transform.cross_dataset import CrossDatasetAggregateResult
    from aidatasetkit.transform.join import JoinResult
    from aidatasetkit.transform.lineage import TransformPipelineResult
    from aidatasetkit.transform.multivalue import (
        MultiValueFrequencies,
        MultiValueLimits,
        MultiValuePolicy,
        MultiValueSplit,
    )
    from aidatasetkit.transform.scaling import FittedTableScaler
    from aidatasetkit.transform.types import TransformLimits, TransformResult
    from aidatasetkit.transform.validated_join import ValidatedJoinResult
    from aidatasetkit.optimization.space import SpaceLike
    from aidatasetkit.optimization.types import (
        Budget,
        CancelSignal,
        HoldoutSelectionResult,
        Method,
        NestedCrossValidationResult,
        SearchResult,
    )
    from aidatasetkit.validation.types import (
        CrossValidationResult,
        Strategy,
        ValidationRecommendation,
    )
    from aidatasetkit.diagnostics.types import (
        CalibratedModel,
        CalibrationReport,
        CostMatrix,
        SubgroupEvaluation,
        ThresholdEvaluation,
        ThresholdSelection,
    )
    from aidatasetkit.explain.types import (
        Explanation,
        ExplanationMethod,
        ExplanationStability,
        Level,
        PartialDependence,
        ShapExplanation,
    )
    from aidatasetkit.lifecycle.types import (
        BatchPrediction,
        LoadedModel,
        ModelCard,
        SavedModel,
    )
    from aidatasetkit.monitoring.types import (
        DriftReport,
        PerformanceCheck,
        PredictionDrift,
    )
    from aidatasetkit.governance.types import DataCard, FairnessReport
    from aidatasetkit.forecasting.types import BacktestReport, ModelForecast
    from aidatasetkit.training.weights import ClassWeightSpec
    from aidatasetkit.trends.compare import ComparisonResult as PeriodComparisonResult
    from aidatasetkit.trends.cross_dataset_compare import CrossDatasetCompareResult
    from aidatasetkit.trends.dataset_compare import DatasetComparisonResult
    from aidatasetkit.trends.financial import FinancialTrendResult
    from aidatasetkit.trends.forecast import BacktestResult, ForecastResult, MissingPolicy
    from aidatasetkit.trends.rolling import RollingResult
    from aidatasetkit.trends.segment_compare import SegmentComparisonResult
    from aidatasetkit.trends.signals import AnomalyResult, SeasonalityResult, TrendResult
    from aidatasetkit.trends.types import TemporalLimits, TemporalResult
    from aidatasetkit.visualization.dashboard import Dashboard, DashboardLimits, DashboardPanel
    from aidatasetkit.visualization.exports import ExportResult

__all__ = ["AIDataFacade", "RECORDED_OPERATIONS"]

_T = TypeVar("_T")

#: Public facade methods that append an operation record (G10-05, ARCH-003).
#:
#: Each of these appends one record per call: ``status="success"`` when it
#: returns, ``"failed"`` (or ``"refused"`` for a resource-limit refusal) when
#: it raises. Exceptions to "per call": ``profile`` and ``check_quality``
#: record only when they compute, not when they return a cached result or are
#: called before ``load``; ``transform``, ``transform_pipeline`` and
#: ``join_tables`` do not record the facade's own argument refusals
#: (non-DataFrame input, duplicate labels, wrong operation type) raised before
#: delegation. ``load`` records every refusal, including those checks. The log
#: survives a new ``load``. Every other public method -- the analytics
#: delegates (trends, statistics, segmentation, relationships, dashboards,
#: cross-dataset), the modelling steps after ``check_quality`` and the
#: read-only properties -- does **not** record. Their results carry their own
#: evidence; a caller who needs them in the run record builds the record from
#: the result. This is the scope under which G10-05 is certified.
RECORDED_OPERATIONS: frozenset[str] = frozenset(
    {
        "load",
        "profile",
        "check_quality",
        "transform",
        "transform_pipeline",
        "join_tables",
        "build_analytical_context",
    }
)


class AIDataFacade:
    """A guided path through the library, for one dataset and one question.

    Args:
        target: The column to predict. Required for every supervised task, and
            refused for ``task="clustering"``, which has no target at all.
        task: ``"classification"``, ``"regression"``, ``"clustering"``, or
            ``None`` to let the task detector decide from the target. A
            supervised hint is *checked* against the data, never accepted over it
            -- asking for classification on a column of prices is refused.

            ``"clustering"`` is different in kind: there is no target for a
            detector to read, so it cannot be inferred and must be asked for.
            Naming it changes which half of this object is available -- see
            :meth:`cluster`.
        id_column: A column identifying each row. It is not a feature and not an
            index; it is carried through to prediction output so an answer can be
            joined back to the row it belongs to.
        positive_label: Which class is the event of interest in a binary problem.
            Only ``0``/``1`` and ``False``/``True`` carry a conventional meaning;
            for ``"churn"``/``"stay"`` nothing in the data says which side
            matters, and precision, recall and ROC-AUC all invert if it is
            guessed.
        config: Shared thresholds and the seed. One authoritative configuration
            -- there is deliberately no ``AIDataFacade(random_state=...)``
            shortcut competing with :class:`~aidatasetkit.core.config.KitConfig`.
        preprocessing_config: Strategies for preparation itself.
        available_after_outcome: Columns you know are recorded only after the
            outcome. The quality check reports each one present as an error,
            ``declared_post_outcome_column``, which blocks training until it is
            dropped (D-141). Only you can know when a value becomes available.

    Example:
        >>> from aidatasetkit import AIDataFacade
        >>> ai = AIDataFacade(target="Churn", task="classification")
        >>> # ai.load(train_df, test_df)
        >>> # ai.check_quality()
        >>> # results = ai.compare_models()
        >>> # ai.select_model("logistic_regression")
        >>> # ai.train(); ai.evaluate(); ai.predict_test()
    """

    def __init__(
        self,
        *,
        target: str | None = None,
        task: TaskType | str | None = None,
        id_column: str | None = None,
        positive_label: Any = UNRESOLVED,
        config: KitConfig | None = None,
        preprocessing_config: PreprocessingConfig | None = None,
        available_after_outcome: Sequence[str] | None = None,
    ) -> None:
        self._is_clustering = self._asks_for_clustering(task)
        if self._is_clustering:
            if target is not None:
                raise SchemaError(
                    f"task='clustering' was asked for together with "
                    f"target={target!r}, and clustering has no target. Rather "
                    "than quietly ignoring the column or quietly clustering on "
                    "it -- two different results, neither of them what was "
                    "asked for -- this is refused. Drop target= to cluster on "
                    f"every column, or drop {target!r} from the frame first if "
                    "it should not take part."
                )
        elif not isinstance(target, str) or not target.strip():
            raise SchemaError(
                f"A target column name is required, got {target!r}. The facade "
                "is built around one question about one column. The single "
                "exception is task='clustering', which has no target. For the "
                "stateless analytics delegates alone (trends, statistics, "
                "segmentation, transforms, context), use "
                "AIDataFacade.for_analytics()."
            )
        self._analytics_only = False
        self._available_after_outcome = (
            None if available_after_outcome is None else list(available_after_outcome)
        )
        self._target = target
        self._task_hint = task
        self._id_column = id_column
        self._positive_label = positive_label
        self._config = config if config is not None else KitConfig()
        self._preprocessing = self._with_identifier_declared(
            preprocessing_config
            if preprocessing_config is not None
            else PreprocessingConfig(),
            id_column,
        )
        self._reset_everything()

    @classmethod
    def for_analytics(cls, *, config: KitConfig | None = None) -> AIDataFacade:
        """A session for the stateless analytics delegates only (ARCH-004).

        ``AIDataFacade()`` refuses a missing target because the guided
        modelling path is built around one question about one column. The
        delegates -- transforms, joins, relationships, trends, statistics,
        segmentation, dashboards and analytical contexts -- need no target and
        no loaded frame: each takes its data as an argument. This constructor
        gives a session for those without inventing a target.

        The modelling path stays closed: :meth:`load` raises
        :class:`~aidatasetkit.core.exceptions.WorkflowStateError`, and every
        step after it already requires a load. Operation records
        (:meth:`operation_records`, :meth:`run_record`) work as in any session.
        """
        session = cls.__new__(cls)
        session._is_clustering = False
        session._analytics_only = True
        session._target = None
        session._task_hint = None
        session._id_column = None
        session._available_after_outcome = None
        session._positive_label = UNRESOLVED
        session._config = config if config is not None else KitConfig()
        session._preprocessing = PreprocessingConfig()
        session._reset_everything()
        return session

    @staticmethod
    def _asks_for_clustering(task: TaskType | str | None) -> bool:
        """Whether the caller named clustering, without judging any other value.

        An unrecognised ``task`` is deliberately *not* rejected here. Refusing it
        at construction would move an error that :class:`TaskDetector` already
        raises, with a better message, from ``load`` to ``__init__`` -- so this
        answers only the one question it was asked and leaves every other value
        to the layer that owns it.
        """
        if task is None:
            return False
        try:
            return TaskType.coerce(task) is TaskType.CLUSTERING
        except Exception:  # noqa: BLE001 - not this method's error to raise
            return False

    @staticmethod
    def _with_identifier_declared(
        config: PreprocessingConfig, id_column: str | None
    ) -> PreprocessingConfig:
        """Tell the preprocessing layer which column is the identifier.

        Declaring ``id_column`` and then saying nothing to anybody was a hole with
        teeth. S4 has a contract for exactly this -- ``confirmed_id_columns`` --
        and the facade was not using it, so the column the caller had *named* as a
        record key was profiled, encoded and trained on like any other feature.
        On a frame where the id correlates with the target that is not a subtle
        loss of accuracy: a linear model scored R2 = 1.0 off the identifier alone.

        The heuristic in the quality layer catches many identifiers on its own,
        but it is a heuristic and it is allowed to be wrong. A column the caller
        has declared is not a guess, and it belongs in the field that says so.
        """
        if id_column is None:
            return config
        import dataclasses

        already = tuple(config.confirmed_id_columns)
        if id_column in already:
            return config
        return dataclasses.replace(
            config, confirmed_id_columns=already + (id_column,)
        )

    # ------------------------------------------------------------------ #
    # State
    # ------------------------------------------------------------------ #

    def _reset_everything(self) -> None:
        """Return to the state of a freshly constructed session."""
        self._train: pd.DataFrame | None = None
        self._test: pd.DataFrame | None = None
        self._target_profile: TargetProfile | None = None
        # The operation log is the session's audit trail, not state derived
        # from a frame: a new load must not erase what was done before it
        # (R3-B, ARCH-003). Created once, on the first reset.
        if not hasattr(self, "_operation_records"):
            self._operation_records: list[Any] = []
        self._reset_from_load()

    def _reset_from_load(self) -> None:
        """Discard everything derived from a loaded frame."""
        self._profile: DatasetProfile | None = None
        self._statistics: dict[Hashable, DescriptiveSummary] | None = None
        self._quality: QualityReport | None = None
        self._verdict: Verdict | None = None
        self._verdict_reasons: tuple[str, ...] = ()
        self._plans: dict[str, Any] | None = None
        self._comparison: ComparisonResult | None = None
        # Set by evaluate_final and cleared only here, by a new load. See
        # _refuse_if_frozen for what it forbids and why.
        self._frozen = False
        self._reset_from_selection()

    def _reset_from_selection(self) -> None:
        """Discard everything derived from a chosen model."""
        self._selected: str | None = None
        self._reset_from_training()

    def _reset_from_training(self) -> None:
        """Discard everything derived from a fit.

        ``_split`` and ``_trainer`` belong here too. They were written by
        ``train`` and cleared by nothing, so a session that loaded a second frame
        kept the first one's split object alive -- harmless only because every
        path that reads them also requires ``_training``, which is exactly the
        kind of "safe by accident" that stops being safe when somebody adds a
        method.
        """
        self._training: TrainingResult | None = None
        self._evaluation: Any = None
        self._predictions: PredictionResult | None = None
        self._split: DataSplit | None = None
        self._trainer: ModelTrainer | None = None
        self._clustering: ClusteringResult | None = None
        self._final: FinalEvaluation | None = None

    @property
    def stage(self) -> Stage:
        """Roughly where this session has got to. Reporting, not gatekeeping."""
        if self._train is None:
            return Stage.EMPTY
        # A clustering run fits and measures in one call, so it arrives at
        # EVALUATED directly. There is no held-out score behind that word here --
        # ClusteringRunner's docstring is explicit that the metrics are
        # in-sample -- it means the partition has been found and measured.
        if self._clustering is not None:
            return Stage.EVALUATED
        if self._final is not None:
            return Stage.FINAL_EVALUATED
        if self._evaluation is not None:
            return Stage.EVALUATED
        if self._training is not None:
            return Stage.TRAINED
        if self._selected is not None:
            return Stage.MODEL_SELECTED
        if self._comparison is not None:
            return Stage.COMPARED
        if self._plans is not None:
            return Stage.PREPARED
        return Stage.LOADED

    @property
    def status(self) -> dict[str, Any]:
        """A read-only summary of what this session holds.

        Deliberately free of estimators, preprocessors and data. It answers
        "where am I and what can I do next", which is what a person asks; it is
        not a handle onto internal state.
        """
        return {
            "stage": self.stage.value,
            "target": self._target,
            "id_column": self._id_column,
            "task": self._reported_task(),
            "train_rows": None if self._train is None else int(len(self._train)),
            "test_rows": None if self._test is None else int(len(self._test)),
            "profiled": self._profile is not None,
            "statistics_computed": self._statistics is not None,
            "quality_checked": self._quality is not None,
            "verdict": None if self._verdict is None else self._verdict.value,
            "prepared": self._plans is not None,
            "compared": self._comparison is not None,
            "selected_model": self._selected,
            "trained": self._training is not None,
            "evaluated": self._evaluation is not None,
            "predicted": self._predictions is not None,
            "validation_used_for_selection": self._validation_used_for_selection(),
            "final_evaluated": self._final is not None,
        }

    def _reported_task(self) -> str | None:
        """The task for :attr:`status`, without requiring data to be loaded.

        ``status`` is the one method that must answer at any stage, including
        before ``load``, so it cannot go through :attr:`task`.
        """
        if self._is_clustering:
            return TaskType.CLUSTERING.value
        if self._target_profile is None:
            return None
        return self._target_profile.task_type.value

    def _require(self, what: _T | None, operation: str, prerequisite: str) -> _T:
        """Refuse an operation whose prerequisite is missing, and say which.

        Returns ``what`` itself, narrowed to "not ``None``", so a caller binds
        the checked value and reads that rather than the optional attribute
        (mypy batch B2, R4-A). Nothing is copied or converted.
        """
        if what is None:
            raise WorkflowStateError(
                f"Cannot {operation} yet: {prerequisite}. Current stage is "
                f"{self.stage.value!r}."
            )
        return what

    def _require_supervised(self, operation: str) -> None:
        """Refuse a supervised operation on a clustering session.

        Raised as a workflow-state error rather than allowed to fail deeper: with
        ``self._target`` set to ``None``, ``self._train[self._target]`` raises a
        ``KeyError`` naming ``None``, which tells a caller nothing about what
        they did wrong.
        """
        if self._is_clustering:
            raise WorkflowStateError(
                f"Cannot {operation}: this session was created with "
                "task='clustering', which has no target and therefore nothing "
                "to predict, rank against, or score. Use cluster() instead. For "
                "a supervised run, create a session with a target."
            )

    def _require_clustering(self, operation: str) -> None:
        """Refuse a clustering operation on a supervised session."""
        if not self._is_clustering:
            raise WorkflowStateError(
                f"Cannot {operation}: this session was created with "
                f"target={self._target!r}, so it is a supervised run. Clustering "
                "ignores labels entirely, and running it here would quietly "
                "cluster on the target column as though it were a feature. "
                "Create a session with task='clustering' and no target."
            )

    # ------------------------------------------------------------------ #
    # General-purpose transforms (delegate only — no local analytics)
    # ------------------------------------------------------------------ #

    def transform(
        self,
        frame: pd.DataFrame,
        operation: Any,
        *,
        limits: Any | None = None,
        timeout_seconds: float | None = None,
    ) -> TransformResult:
        """Apply one declared :class:`~aidatasetkit.transform.TransformOperation`.

        Delegates to :func:`~aidatasetkit.transform.apply_transform`. Does not
        alter the session's loaded train/test frames. ``timeout_seconds`` is
        forwarded unchanged: a cooperative deadline, as in ``apply_transform``
        (expiry raises ``OperationTimeoutError``, recorded as refused).
        """
        from aidatasetkit.transform import TransformOperation, apply_transform

        if not isinstance(operation, TransformOperation):
            raise SchemaError(
                "transform() requires a TransformOperation from aidatasetkit.transform."
            )
        self._require_frame(frame, "transform")
        self._require_unique_columns(frame, "transform")
        try:
            result = apply_transform(
                frame, operation, limits=limits, timeout_seconds=timeout_seconds
            )
        except Exception as error:
            self._record_failure(
                "transform",
                error,
                parameters={
                    "operation_id": getattr(
                        operation, "operation_id", type(operation).__name__
                    )
                },
            )
            raise
        self._record_transform_success(result)
        return result

    def transform_pipeline(
        self,
        frame: pd.DataFrame,
        operations: Any,
        *,
        frames: dict[str, pd.DataFrame] | None = None,
        limits: Any | None = None,
    ) -> TransformPipelineResult:
        """Run an ordered transform pipeline with lineage evidence.

        Delegates to :class:`~aidatasetkit.transform.TransformPipeline`.
        """
        from aidatasetkit.transform import TransformLimits, TransformPipeline

        self._require_frame(frame, "transform_pipeline")
        self._require_unique_columns(frame, "transform_pipeline")
        if frames:
            for role, extra in frames.items():
                self._require_frame(extra, f"transform_pipeline:{role}")
                self._require_unique_columns(extra, f"transform_pipeline:{role}")
        pipeline = TransformPipeline(limits=limits if limits is not None else TransformLimits())
        try:
            result = pipeline.run(frame, operations, frames=frames)
        except Exception as error:
            self._record_failure(
                "transform_pipeline",
                error,
                parameters={"step_count": len(list(operations)) if operations is not None else 0},
            )
            raise
        self._record_mapping_success(
            "transform_pipeline",
            parameters={"step_count": len(getattr(result, "steps", ()) or ())},
            result=result.to_dict() if hasattr(result, "to_dict") else {"type": type(result).__name__},
        )
        return result

    def join_tables(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        operation: Any,
        *,
        limits: Any | None = None,
    ) -> JoinResult:
        """Join two frames via a declared join operation.

        Delegates to :func:`~aidatasetkit.transform.apply_join`.
        """
        from aidatasetkit.transform import TransformOperation, apply_join

        if not isinstance(operation, TransformOperation):
            raise SchemaError(
                "join_tables() requires a TransformOperation from aidatasetkit.transform."
            )
        self._require_frame(left, "join_left")
        self._require_frame(right, "join_right")
        self._require_unique_columns(left, "join_left")
        self._require_unique_columns(right, "join_right")
        try:
            result = apply_join(left, right, operation, limits=limits)
        except Exception as error:
            self._record_failure(
                "join_tables",
                error,
                parameters={
                    "operation_id": getattr(
                        operation, "operation_id", type(operation).__name__
                    ),
                    "left_rows": int(len(left)),
                    "right_rows": int(len(right)),
                },
            )
            raise
        output = getattr(result, "output", result)
        self._record_mapping_success(
            "join_tables",
            parameters={
                "operation_id": getattr(
                    operation, "operation_id", type(operation).__name__
                ),
                "left_rows": int(len(left)),
                "right_rows": int(len(right)),
            },
            result={
                "output_rows": int(len(output)) if hasattr(output, "__len__") else None,
                "status": "success",
            },
        )
        return result

    def validate_relationship(
        self, left: pd.DataFrame, right: pd.DataFrame, contract: RelationshipContract
    ) -> RelationshipValidationReport:
        """Delegate to :func:`~aidatasetkit.contracts.validate_relationship` (G7-W2)."""
        from aidatasetkit.contracts import validate_relationship

        self._require_frame(left, "relationship_left")
        self._require_frame(right, "relationship_right")
        self._require_unique_columns(left, "relationship_left")
        self._require_unique_columns(right, "relationship_right")
        return validate_relationship(left, right, contract)

    def check_dataset_schema_compatibility(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        *,
        left_on: Sequence[str],
        right_on: Sequence[str],
        policy: SchemaCompatibilityPolicy = SchemaCompatibilityPolicy.KEYS_ONLY,
    ) -> tuple[RelationshipViolation, ...]:
        """Delegate to :func:`~aidatasetkit.contracts.check_dataset_schema_compatibility`."""
        from aidatasetkit.contracts import check_dataset_schema_compatibility

        self._require_frame(left, "schema_compat_left")
        self._require_frame(right, "schema_compat_right")
        self._require_unique_columns(left, "schema_compat_left")
        self._require_unique_columns(right, "schema_compat_right")
        return check_dataset_schema_compatibility(
            left, right, left_on=left_on, right_on=right_on, policy=policy
        )

    def apply_validated_join(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        contract: RelationshipContract,
        *,
        limits: TransformLimits | KitLimits | None = None,
    ) -> ValidatedJoinResult:
        """Delegate to :func:`~aidatasetkit.transform.apply_validated_join` (G7-W2)."""
        from aidatasetkit.transform import apply_validated_join

        self._require_frame(left, "validated_join_left")
        self._require_frame(right, "validated_join_right")
        self._require_unique_columns(left, "validated_join_left")
        self._require_unique_columns(right, "validated_join_right")
        return apply_validated_join(left, right, contract, limits=limits)

    def discover_relationships(
        self,
        datasets: Mapping[str, pd.DataFrame],
        *,
        limits: DiscoveryLimits | KitLimits | None = None,
        include_composites: bool = True,
        min_overlap_rate: float = 0.05,
    ) -> DiscoveryReport:
        """Delegate to :func:`~aidatasetkit.contracts.discover_relationships` (G7-08)."""
        from aidatasetkit.contracts import discover_relationships

        if not isinstance(datasets, dict) or not datasets:
            raise SchemaError("discover_relationships requires a non-empty dataset map.")
        for role, frame in datasets.items():
            self._require_frame(frame, f"discover:{role}")
            self._require_unique_columns(frame, f"discover:{role}")
        return discover_relationships(
            datasets,
            limits=limits,
            include_composites=include_composites,
            min_overlap_rate=min_overlap_rate,
        )

    def cross_dataset_aggregate(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        contract: RelationshipContract,
        *,
        group_by: Sequence[str],
        aggregations: Sequence[Mapping[str, str]],
        fact_side: str = "right",
        unmatched_facts: str = "report",
        limits: TransformLimits | KitLimits | None = None,
    ) -> CrossDatasetAggregateResult:
        """Delegate to :func:`~aidatasetkit.transform.cross_dataset_aggregate` (G7-09)."""
        from aidatasetkit.transform import cross_dataset_aggregate

        self._require_frame(left, "cross_agg_left")
        self._require_frame(right, "cross_agg_right")
        self._require_unique_columns(left, "cross_agg_left")
        self._require_unique_columns(right, "cross_agg_right")
        return cross_dataset_aggregate(
            left,
            right,
            contract,
            group_by=group_by,
            aggregations=aggregations,
            fact_side=fact_side,
            unmatched_facts=unmatched_facts,
            limits=limits,
        )

    def cross_dataset_compare(
        self,
        baseline: pd.DataFrame,
        comparison: pd.DataFrame,
        *,
        value_columns: Sequence[str] | None = None,
        statistic: str = "sum",
        baseline_label: str = "baseline",
        comparison_label: str = "comparison",
        require_schema_compatibility: bool = True,
        unit_columns: Sequence[str] | None = None,
        limits: TemporalLimits | KitLimits | None = None,
    ) -> CrossDatasetCompareResult:
        """Delegate to :func:`~aidatasetkit.trends.cross_dataset_compare` (G7-10)."""
        from aidatasetkit.trends import cross_dataset_compare

        self._require_frame(baseline, "cross_compare_baseline")
        self._require_frame(comparison, "cross_compare_comparison")
        self._require_unique_columns(baseline, "cross_compare_baseline")
        self._require_unique_columns(comparison, "cross_compare_comparison")
        return cross_dataset_compare(
            baseline,
            comparison,
            value_columns=value_columns,
            statistic=statistic,
            baseline_label=baseline_label,
            comparison_label=comparison_label,
            require_schema_compatibility=require_schema_compatibility,
            unit_columns=unit_columns,
            limits=limits,
        )

    # ------------------------------------------------------------------ #
    # Temporal analytics (G5) — pure delegation
    # ------------------------------------------------------------------ #

    def aggregate_by_period(
        self,
        frame: pd.DataFrame,
        *,
        time_column: str,
        frequency: str,
        aggregations: Sequence[Mapping[str, str]],
        group_by: Sequence[str] | None = None,
        missing_groups: str = "keep",
        missing_periods: str = "omit",
        timezone_policy: str = "require_naive",
        invalid_time: str = "raise",
        timezone: str | None = None,
        naive_timezone: str | None = None,
        week_anchor: str = "MON",
        period_column: str = "period",
        closed_periods_only: bool = False,
        as_of: pd.Timestamp | None = None,
        limits: TemporalLimits | KitLimits | None = None,
        cadence: str | pd.Timedelta | None = None,
    ) -> TemporalResult:
        """Delegate to :func:`~aidatasetkit.trends.aggregate_by_period`."""
        from aidatasetkit.trends import aggregate_by_period

        self._require_frame(frame, "aggregate_by_period")
        self._require_unique_columns(frame, "aggregate_by_period")
        return aggregate_by_period(
            frame,
            time_column=time_column,
            frequency=frequency,
            aggregations=aggregations,
            group_by=group_by,
            missing_groups=missing_groups,
            missing_periods=missing_periods,
            timezone_policy=timezone_policy,
            invalid_time=invalid_time,
            timezone=timezone,
            naive_timezone=naive_timezone,
            week_anchor=week_anchor,
            period_column=period_column,
            closed_periods_only=closed_periods_only,
            as_of=as_of,
            limits=limits,
            cadence=cadence,
        )

    def compare_periods(
        self,
        frame: pd.DataFrame,
        *,
        value_column: str,
        baseline_period: str,
        comparison_period: str,
        period_column: str = "period",
        group_by: Sequence[str] | None = None,
        comparison_incomplete: bool = False,
        baseline_incomplete: bool = False,
        limits: TemporalLimits | KitLimits | None = None,
    ) -> PeriodComparisonResult:
        """Delegate to :func:`~aidatasetkit.trends.compare_periods`."""
        from aidatasetkit.trends import compare_periods

        self._require_frame(frame, "compare_periods")
        self._require_unique_columns(frame, "compare_periods")
        return compare_periods(
            frame,
            value_column=value_column,
            baseline_period=baseline_period,
            comparison_period=comparison_period,
            period_column=period_column,
            group_by=group_by,
            comparison_incomplete=comparison_incomplete,
            baseline_incomplete=baseline_incomplete,
            limits=limits,
        )

    def period_over_period(
        self,
        frame: pd.DataFrame,
        *,
        value_column: str,
        frequency: str,
        period_column: str = "period",
        group_by: Sequence[str] | None = None,
        lag: int = 1,
        week_anchor: str = "MON",
        comparison_incomplete: bool = False,
        baseline_incomplete: bool = False,
        limits: TemporalLimits | KitLimits | None = None,
    ) -> PeriodComparisonResult:
        """Delegate to :func:`~aidatasetkit.trends.period_over_period`."""
        from aidatasetkit.trends import period_over_period

        self._require_frame(frame, "period_over_period")
        self._require_unique_columns(frame, "period_over_period")
        return period_over_period(
            frame,
            value_column=value_column,
            frequency=frequency,
            period_column=period_column,
            group_by=group_by,
            lag=lag,
            week_anchor=week_anchor,
            comparison_incomplete=comparison_incomplete,
            baseline_incomplete=baseline_incomplete,
            limits=limits,
        )

    def rolling_metrics(
        self,
        frame: pd.DataFrame,
        *,
        value_column: str,
        window: int,
        metrics: Sequence[str] = ("mean",),
        min_periods: int | None = None,
        order_by: str,
        group_by: Sequence[str] | None = None,
        center: bool = False,
        limits: TemporalLimits | KitLimits | None = None,
    ) -> RollingResult:
        """Delegate to :func:`~aidatasetkit.trends.rolling_metrics`."""
        from aidatasetkit.trends import rolling_metrics

        self._require_frame(frame, "rolling_metrics")
        self._require_unique_columns(frame, "rolling_metrics")
        return rolling_metrics(
            frame,
            value_column=value_column,
            window=window,
            metrics=metrics,
            min_periods=min_periods,
            order_by=order_by,
            group_by=group_by,
            center=center,
            limits=limits,
        )

    def detect_trend(
        self,
        frame: pd.DataFrame,
        *,
        value_column: str,
        order_by: str,
        group_by: Sequence[str] | None = None,
        min_observations: int = 3,
        flat_epsilon: float = 1e-12,
        method: str = "ols_slope",
        limits: TemporalLimits | KitLimits | None = None,
    ) -> TrendResult:
        """Delegate to :func:`~aidatasetkit.trends.detect_trend`."""
        from aidatasetkit.trends import detect_trend

        self._require_frame(frame, "detect_trend")
        self._require_unique_columns(frame, "detect_trend")
        return detect_trend(
            frame,
            value_column=value_column,
            order_by=order_by,
            group_by=group_by,
            min_observations=min_observations,
            flat_epsilon=flat_epsilon,
            method=method,
            limits=limits,
        )

    def temporal_anomaly_candidates(
        self,
        frame: pd.DataFrame,
        *,
        value_column: str,
        order_by: str,
        group_by: Sequence[str] | None = None,
        method: str = "zscore",
        threshold: float = 3.0,
        min_observations: int = 8,
        limits: TemporalLimits | KitLimits | None = None,
    ) -> AnomalyResult:
        """Delegate to :func:`~aidatasetkit.trends.temporal_anomaly_candidates`."""
        from aidatasetkit.trends import temporal_anomaly_candidates

        self._require_frame(frame, "temporal_anomaly_candidates")
        self._require_unique_columns(frame, "temporal_anomaly_candidates")
        return temporal_anomaly_candidates(
            frame,
            value_column=value_column,
            order_by=order_by,
            group_by=group_by,
            method=method,
            threshold=threshold,
            min_observations=min_observations,
            limits=limits,
        )

    def seasonality_indicators(
        self,
        frame: pd.DataFrame,
        *,
        value_column: str,
        order_by: str,
        seasonal_period: int,
        group_by: Sequence[str] | None = None,
        min_cycles: int = 2,
        limits: TemporalLimits | KitLimits | None = None,
    ) -> SeasonalityResult:
        """Delegate to :func:`~aidatasetkit.trends.seasonality_indicators`."""
        from aidatasetkit.trends import seasonality_indicators

        self._require_frame(frame, "seasonality_indicators")
        self._require_unique_columns(frame, "seasonality_indicators")
        return seasonality_indicators(
            frame,
            value_column=value_column,
            order_by=order_by,
            seasonal_period=seasonal_period,
            group_by=group_by,
            min_cycles=min_cycles,
            limits=limits,
        )

    def compare_datasets(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        *,
        value_columns: Sequence[str] | None = None,
        statistic: str = "mean",
        left_label: str = "A",
        right_label: str = "B",
        limits: TemporalLimits | KitLimits | None = None,
    ) -> DatasetComparisonResult:
        """Delegate to :func:`~aidatasetkit.trends.compare_datasets` (G5-10)."""
        from aidatasetkit.trends import compare_datasets

        self._require_frame(left, "compare_datasets_left")
        self._require_frame(right, "compare_datasets_right")
        self._require_unique_columns(left, "compare_datasets_left")
        self._require_unique_columns(right, "compare_datasets_right")
        return compare_datasets(
            left,
            right,
            value_columns=value_columns,
            statistic=statistic,
            left_label=left_label,
            right_label=right_label,
            limits=limits,
        )

    def compare_segments(
        self,
        frame: pd.DataFrame,
        *,
        segment_column: str,
        segment_a: Any,
        segment_b: Any,
        value_columns: Sequence[str],
        statistic: str = "mean",
        weighted: bool = False,
        weight_column: str | None = None,
        limits: TemporalLimits | KitLimits | None = None,
    ) -> SegmentComparisonResult:
        """Delegate to :func:`~aidatasetkit.trends.compare_segments` (G5-11)."""
        from aidatasetkit.trends import compare_segments

        self._require_frame(frame, "compare_segments")
        self._require_unique_columns(frame, "compare_segments")
        return compare_segments(
            frame,
            segment_column=segment_column,
            segment_a=segment_a,
            segment_b=segment_b,
            value_columns=value_columns,
            statistic=statistic,
            weighted=weighted,
            weight_column=weight_column,
            limits=limits,
        )

    def forecast(
        self,
        frame: pd.DataFrame,
        *,
        value_column: str,
        order_by: str,
        method: str,
        horizon: int,
        train_cutoff: Any,
        seasonal_period: int | None = None,
        min_cycles: int = 2,
        frequency: str | None = None,
        week_anchor: str = "MON",
        missing_target: MissingPolicy = "raise",
        limits: TemporalLimits | KitLimits | None = None,
    ) -> ForecastResult:
        """Delegate to :func:`~aidatasetkit.trends.forecast`."""
        from aidatasetkit.trends import forecast

        self._require_frame(frame, "forecast")
        self._require_unique_columns(frame, "forecast")
        return forecast(
            frame,
            value_column=value_column,
            order_by=order_by,
            method=method,
            horizon=horizon,
            train_cutoff=train_cutoff,
            seasonal_period=seasonal_period,
            min_cycles=min_cycles,
            frequency=frequency,
            week_anchor=week_anchor,
            missing_target=missing_target,
            limits=limits,
        )

    def backtest_forecast(
        self,
        frame: pd.DataFrame,
        *,
        value_column: str,
        order_by: str,
        method: str,
        horizon: int = 1,
        seasonal_period: int | None = None,
        min_cycles: int = 2,
        frequency: str | None = None,
        week_anchor: str = "MON",
        missing_target: MissingPolicy = "raise",
        min_train: int | None = None,
        step: int = 1,
        limits: TemporalLimits | KitLimits | None = None,
    ) -> BacktestResult:
        """Delegate to :func:`~aidatasetkit.trends.backtest_forecast`."""
        from aidatasetkit.trends import backtest_forecast

        self._require_frame(frame, "backtest_forecast")
        self._require_unique_columns(frame, "backtest_forecast")
        return backtest_forecast(
            frame,
            value_column=value_column,
            order_by=order_by,
            method=method,
            horizon=horizon,
            seasonal_period=seasonal_period,
            min_cycles=min_cycles,
            frequency=frequency,
            week_anchor=week_anchor,
            missing_target=missing_target,
            min_train=min_train,
            step=step,
            limits=limits,
        )

    def categorical_association(
        self, frame: pd.DataFrame, row: str, column: str, *, correction: bool = True
    ) -> CategoricalAssociationResult:
        """Delegate to :func:`~aidatasetkit.statistics.categorical_association` (G4-07)."""
        from aidatasetkit.statistics import categorical_association

        self._require_frame(frame, "categorical_association")
        return categorical_association(frame, row, column, correction=correction)

    def multivariate_summary(
        self,
        frame: pd.DataFrame,
        columns: list[str] | tuple[str, ...] | None = None,
        *,
        method: CorrelationMethod = "pearson",
        include_vif: bool = True,
    ) -> MultivariateSummary:
        """Delegate to :func:`~aidatasetkit.statistics.multivariate_summary` (G4-08)."""
        from aidatasetkit.statistics import multivariate_summary

        self._require_frame(frame, "multivariate_summary")
        return multivariate_summary(
            frame, columns, method=method, include_vif=include_vif
        )

    def ttest_independent(
        self,
        a: Any,
        b: Any,
        *,
        equal_var: bool = False,
        nan_policy: NanPolicy = "omit",
    ) -> ComparisonTestResult:
        """Delegate to :func:`~aidatasetkit.statistics.ttest_independent` (G4-09)."""
        from aidatasetkit.statistics import ttest_independent

        return ttest_independent(a, b, equal_var=equal_var, nan_policy=nan_policy)

    def mann_whitney_u(
        self,
        a: Any,
        b: Any,
        *,
        alternative: Literal["two-sided", "less", "greater"] = "two-sided",
        nan_policy: NanPolicy = "omit",
    ) -> ComparisonTestResult:
        """Delegate to :func:`~aidatasetkit.statistics.mann_whitney_u` (G4-09)."""
        from aidatasetkit.statistics import mann_whitney_u

        return mann_whitney_u(a, b, alternative=alternative, nan_policy=nan_policy)

    def cross_validate(
        self,
        frame: pd.DataFrame,
        *,
        target: str,
        model: Any,
        strategy: Strategy | str = "auto",
        n_splits: int | None = None,
        n_repeats: int | None = None,
        group_column: str | None = None,
        time_column: str | None = None,
        task: TaskType | str | None = None,
        positive_label: Any = UNRESOLVED,
        model_params: dict[str, Any] | None = None,
        metrics: Sequence[str] | None = None,
        config: KitConfig | None = None,
        preprocessing_config: PreprocessingConfig | None = None,
        class_weight: ClassWeightSpec | None = None,
        available_after_outcome: Sequence[str] | None = None,
        n_jobs: int | None = None,
    ) -> CrossValidationResult:
        """Delegate to :func:`~aidatasetkit.validation.cross_validate` (G2-VAL-01..09, G2-IMB-01).

        ``n_jobs`` fits folds in parallel processes with an identical result (W13, D-152).
        """
        from aidatasetkit.validation import cross_validate

        return cross_validate(
            frame,
            target=target,
            model=model,
            strategy=strategy,
            n_splits=n_splits,
            n_repeats=n_repeats,
            group_column=group_column,
            time_column=time_column,
            task=task,
            positive_label=positive_label,
            model_params=model_params,
            metrics=metrics,
            config=config,
            preprocessing_config=preprocessing_config,
            class_weight=class_weight,
            available_after_outcome=self._declared(available_after_outcome, frame),
            n_jobs=n_jobs,
        )

    def detect_anomalies(
        self,
        frame: pd.DataFrame,
        method: str = "isolation_forest",
        contamination: Any = "auto",
        *,
        columns: Sequence[Hashable] | None = None,
        top_k: int = 3,
        random_state: int = 42,
        **params: Any,
    ) -> RowAnomalyResult:
        """Delegate to :func:`~aidatasetkit.anomaly.detect_anomalies` (W13, D-150, D-151).

        Unlike the function, the facade leaves out the session's target, its
        declared id column and its ``available_after_outcome`` columns when
        ``columns`` is not given: an extreme target value or a row number is
        not an anomalous record (Gate 8 W13, D2). Only those names are read
        from the session, never its data. Pass ``columns=`` to choose exactly.
        ``**params`` are the detector's own parameters, as on the target.
        """
        from aidatasetkit.anomaly import detect_anomalies

        if columns is None:
            frame = frame.drop(columns=self._anomaly_exclusions(frame))
        return detect_anomalies(
            frame, method, contamination, columns=columns, top_k=top_k,
            random_state=random_state, **params,
        )

    def _anomaly_exclusions(self, frame: pd.DataFrame) -> list[Hashable]:
        """The session's target, id and post-outcome columns present in ``frame``."""
        names = [self._target, self._id_column, *(self._available_after_outcome or ())]
        return [name for name in dict.fromkeys(names) if name is not None and name in frame.columns]

    def _declared(
        self, columns: Sequence[str] | None, frame: Any
    ) -> list[str] | None:
        """The call's post-outcome declaration, else the session's (D-141).

        A column declared on the facade is left out of every fitting call
        without repeating it (Gate 8, W12); pass ``[]`` to declare none. An
        explicit list is checked strictly by the callee. The session's list was
        checked against the loaded frame, so on another frame only the columns
        it has are applied.
        """
        if columns is not None:
            return list(columns)
        if self._available_after_outcome is None or not isinstance(frame, pd.DataFrame):
            return None
        return [c for c in self._available_after_outcome if c in frame.columns]

    def recommend_validation(
        self,
        frame: pd.DataFrame,
        target: str,
        *,
        time_column: str | None = None,
        group_column: str | None = None,
        task: TaskType | str | None = None,
        positive_label: Any = UNRESOLVED,
        config: KitConfig | None = None,
    ) -> ValidationRecommendation:
        """Delegate to :func:`~aidatasetkit.validation.recommend_validation` (G2-GUI-02)."""
        from aidatasetkit.validation import recommend_validation

        return recommend_validation(
            frame,
            target,
            time_column=time_column,
            group_column=group_column,
            task=task,
            positive_label=positive_label,
            config=config,
        )

    def tune(
        self,
        frame: pd.DataFrame,
        *,
        target: str,
        model: Any,
        space: SpaceLike | None = None,
        method: Method | str = "grid",
        budget: Budget | None = None,
        metric: str | None = None,
        strategy: Strategy | str = "auto",
        n_splits: int | None = None,
        n_repeats: int | None = None,
        group_column: str | None = None,
        time_column: str | None = None,
        task: TaskType | str | None = None,
        positive_label: Any = UNRESOLVED,
        fixed_params: Mapping[str, Any] | None = None,
        compare_to_defaults: bool = True,
        cancel: CancelSignal | None = None,
        config: KitConfig | None = None,
        preprocessing_config: PreprocessingConfig | None = None,
        available_after_outcome: Sequence[str] | None = None,
    ) -> SearchResult:
        """Delegate to :func:`~aidatasetkit.optimization.tune` (G2-OPT-01..06).

        Stateless: it searches only the frame passed in and never reads the
        session's test frame.
        """
        from aidatasetkit.optimization import tune

        return tune(
            frame,
            target=target,
            model=model,
            space=space,
            method=method,
            budget=budget,
            metric=metric,
            strategy=strategy,
            n_splits=n_splits,
            n_repeats=n_repeats,
            group_column=group_column,
            time_column=time_column,
            task=task,
            positive_label=positive_label,
            fixed_params=fixed_params,
            compare_to_defaults=compare_to_defaults,
            cancel=cancel,
            config=config,
            preprocessing_config=preprocessing_config,
            available_after_outcome=self._declared(available_after_outcome, frame),
        )

    def nested_cross_validate(
        self,
        frame: pd.DataFrame,
        *,
        target: str,
        model: Any,
        space: SpaceLike | None = None,
        method: Method | str = "grid",
        budget: Budget | None = None,
        metric: str | None = None,
        outer: Strategy | str = "auto",
        inner: Strategy | str = "auto",
        outer_splits: int | None = None,
        inner_splits: int | None = 3,
        group_column: str | None = None,
        time_column: str | None = None,
        task: TaskType | str | None = None,
        positive_label: Any = UNRESOLVED,
        fixed_params: Mapping[str, Any] | None = None,
        cancel: CancelSignal | None = None,
        config: KitConfig | None = None,
        preprocessing_config: PreprocessingConfig | None = None,
        available_after_outcome: Sequence[str] | None = None,
    ) -> NestedCrossValidationResult:
        """Delegate to :func:`~aidatasetkit.optimization.nested_cross_validate` (G2-VAL-06)."""
        from aidatasetkit.optimization import nested_cross_validate

        return nested_cross_validate(
            frame,
            target=target,
            model=model,
            space=space,
            method=method,
            budget=budget,
            metric=metric,
            outer=outer,
            inner=inner,
            outer_splits=outer_splits,
            inner_splits=inner_splits,
            group_column=group_column,
            time_column=time_column,
            task=task,
            positive_label=positive_label,
            fixed_params=fixed_params,
            cancel=cancel,
            config=config,
            preprocessing_config=preprocessing_config,
            available_after_outcome=self._declared(available_after_outcome, frame),
        )

    def select_then_evaluate(
        self,
        dev_frame: pd.DataFrame,
        holdout_frame: pd.DataFrame,
        *,
        target: str,
        model: Any,
        space: SpaceLike | None = None,
        method: Method | str = "grid",
        budget: Budget | None = None,
        metric: str | None = None,
        strategy: Strategy | str = "auto",
        n_splits: int | None = None,
        n_repeats: int | None = None,
        group_column: str | None = None,
        time_column: str | None = None,
        task: TaskType | str | None = None,
        positive_label: Any = UNRESOLVED,
        fixed_params: Mapping[str, Any] | None = None,
        compare_to_defaults: bool = True,
        cancel: CancelSignal | None = None,
        config: KitConfig | None = None,
        preprocessing_config: PreprocessingConfig | None = None,
        available_after_outcome: Sequence[str] | None = None,
    ) -> HoldoutSelectionResult:
        """Delegate to :func:`~aidatasetkit.optimization.select_then_evaluate` (G2-OPT-05).

        Stateless: both frames are arguments; the session's own test frame is
        never read, so it stays reserved for :meth:`evaluate_final`.
        """
        from aidatasetkit.optimization import select_then_evaluate

        return select_then_evaluate(
            dev_frame,
            holdout_frame,
            target=target,
            model=model,
            space=space,
            method=method,
            budget=budget,
            metric=metric,
            strategy=strategy,
            n_splits=n_splits,
            n_repeats=n_repeats,
            group_column=group_column,
            time_column=time_column,
            task=task,
            positive_label=positive_label,
            fixed_params=fixed_params,
            compare_to_defaults=compare_to_defaults,
            cancel=cancel,
            config=config,
            preprocessing_config=preprocessing_config,
            available_after_outcome=self._declared(available_after_outcome, dev_frame),
        )

    def permutation_importance(
        self,
        result: TrainingResult | pd.DataFrame,
        frame: pd.DataFrame | str,
        *,
        target: str,
        scoring: str | Callable[..., float] | None = None,
        n_repeats: int = 5,
        random_state: int = 42,
        level: Level | str = "original",
        task: TaskType | str | None = None,
        strategy: Strategy | str = "auto",
        group_column: str | None = None,
        time_column: str | None = None,
        available_after_outcome: Sequence[str] | None = None,
    ) -> Explanation:
        """Delegate to :func:`~aidatasetkit.explain.permutation_importance` (G2-EXP-01).

        Stateless: ``frame`` must be held-out rows; training rows are refused.
        Also ``(frame, model_name, target=...)`` like ``cross_validate``: one
        held-out split, the model fitted on its training side (D-135).
        """
        from aidatasetkit.explain import permutation_importance

        return permutation_importance(
            result,
            frame,
            target=target,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state,
            level=level,
            task=task,
            strategy=strategy,
            group_column=group_column,
            time_column=time_column,
            available_after_outcome=self._declared(available_after_outcome, result),
        )

    def partial_dependence(
        self,
        result: TrainingResult,
        frame: pd.DataFrame,
        *,
        feature: str,
        ice: bool = True,
        grid_resolution: int = 20,
        percentiles: tuple[float, float] = (0.05, 0.95),
        target_class: Any = None,
        max_ice_rows: int = 100,
        random_state: int = 42,
    ) -> PartialDependence:
        """Delegate to :func:`~aidatasetkit.explain.partial_dependence` (G2-EXP-02)."""
        from aidatasetkit.explain import partial_dependence

        return partial_dependence(
            result,
            frame,
            feature=feature,
            ice=ice,
            grid_resolution=grid_resolution,
            percentiles=percentiles,
            target_class=target_class,
            max_ice_rows=max_ice_rows,
            random_state=random_state,
        )

    def native_importance(
        self, result: TrainingResult, *, level: Level | str = "original"
    ) -> Explanation:
        """Delegate to :func:`~aidatasetkit.explain.native_importance` (G2-EXP-03)."""
        from aidatasetkit.explain import native_importance

        return native_importance(result, level=level)

    def shap_values(
        self,
        result: TrainingResult,
        frame: pd.DataFrame,
        *,
        background: pd.DataFrame | None = None,
        level: Level | str = "original",
        target_class: Any = None,
        max_rows: int = 200,
        background_rows: int = 50,
        random_state: int = 42,
    ) -> ShapExplanation:
        """Delegate to :func:`~aidatasetkit.explain.shap_values` (G2-EXP-04, extra ``explain``)."""
        from aidatasetkit.explain import shap_values

        return shap_values(
            result,
            frame,
            background=background,
            level=level,
            target_class=target_class,
            max_rows=max_rows,
            background_rows=background_rows,
            random_state=random_state,
        )

    def explanation_stability(
        self,
        frame: pd.DataFrame,
        *,
        target: str,
        model: Any,
        method: ExplanationMethod | str = "permutation",
        level: Level | str = "original",
        strategy: Strategy | str = "auto",
        n_splits: int | None = None,
        n_repeats: int | None = None,
        group_column: str | None = None,
        time_column: str | None = None,
        task: TaskType | str | None = None,
        positive_label: Any = UNRESOLVED,
        model_params: dict[str, Any] | None = None,
        class_weight: ClassWeightSpec | None = None,
        scoring: str | Callable[..., float] | None = None,
        permutation_repeats: int = 5,
        threshold: float = 0.7,
        config: KitConfig | None = None,
        preprocessing_config: PreprocessingConfig | None = None,
    ) -> ExplanationStability:
        """Delegate to :func:`~aidatasetkit.explain.explanation_stability` (G2-EXP-05)."""
        from aidatasetkit.explain import explanation_stability

        return explanation_stability(
            frame,
            target=target,
            model=model,
            method=method,
            level=level,
            strategy=strategy,
            n_splits=n_splits,
            n_repeats=n_repeats,
            group_column=group_column,
            time_column=time_column,
            task=task,
            positive_label=positive_label,
            model_params=model_params,
            class_weight=class_weight,
            scoring=scoring,
            permutation_repeats=permutation_repeats,
            threshold=threshold,
            config=config,
            preprocessing_config=preprocessing_config,
        )

    def calibration_report(
        self,
        result: TrainingResult,
        frame: pd.DataFrame,
        *,
        target: str,
        n_bins: int = 10,
        strategy: str = "uniform",
    ) -> CalibrationReport:
        """Delegate to :func:`~aidatasetkit.diagnostics.calibration_report` (G2-CAL-01)."""
        from aidatasetkit.diagnostics import calibration_report

        return calibration_report(
            result,
            frame,
            target=target,
            n_bins=n_bins,
            strategy=strategy,
        )

    def calibrate_probabilities(
        self,
        train_frame: pd.DataFrame,
        *,
        target: str,
        model: Any,
        method: str = "sigmoid",
        cv: int = 5,
        task: TaskType | str | None = None,
        positive_label: Any = UNRESOLVED,
        model_params: dict[str, Any] | None = None,
        class_weight: ClassWeightSpec | None = None,
        config: KitConfig | None = None,
        preprocessing_config: PreprocessingConfig | None = None,
    ) -> CalibratedModel:
        """Delegate to :func:`~aidatasetkit.diagnostics.calibrate_probabilities` (G2-CAL-02).

        Stateless: only ``train_frame`` is read; the session's test frame never is.
        """
        from aidatasetkit.diagnostics import calibrate_probabilities

        return calibrate_probabilities(
            train_frame,
            target=target,
            model=model,
            method=method,
            cv=cv,
            task=task,
            positive_label=positive_label,
            model_params=model_params,
            class_weight=class_weight,
            config=config,
            preprocessing_config=preprocessing_config,
        )

    def select_threshold(
        self,
        result: TrainingResult,
        frame: pd.DataFrame,
        *,
        target: str,
        costs: CostMatrix | Mapping[str, float] | None = None,
    ) -> ThresholdSelection:
        """Delegate to :func:`~aidatasetkit.diagnostics.select_threshold` (G2-CAL-03).

        Stateless: the threshold is chosen on the validation frame passed in,
        never on the session's test frame.
        """
        from aidatasetkit.diagnostics import select_threshold

        return select_threshold(
            result,
            frame,
            target=target,
            costs=costs,
        )

    def apply_threshold(
        self,
        selection: ThresholdSelection,
        result: TrainingResult,
        frame: pd.DataFrame,
        *,
        target: str,
    ) -> ThresholdEvaluation:
        """Delegate to :func:`~aidatasetkit.diagnostics.apply_threshold` (G2-CAL-03)."""
        from aidatasetkit.diagnostics import apply_threshold

        return apply_threshold(
            selection,
            result,
            frame,
            target=target,
        )

    def evaluate_subgroups(
        self,
        result: TrainingResult,
        frame: pd.DataFrame,
        *,
        target: str,
        by: str,
        min_group_rows: int = 30,
        max_groups: int = 20,
    ) -> SubgroupEvaluation:
        """Delegate to :func:`~aidatasetkit.diagnostics.evaluate_subgroups` (G2-EVA-01)."""
        from aidatasetkit.diagnostics import evaluate_subgroups

        return evaluate_subgroups(
            result,
            frame,
            target=target,
            by=by,
            min_group_rows=min_group_rows,
            max_groups=max_groups,
        )

    def save_model(
        self,
        model: Any,
        path: str | os.PathLike[str],
        *,
        metadata: Mapping[str, Any] | None = None,
        evidence: Iterable[Any] | None = None,
        overwrite: bool = False,
    ) -> SavedModel:
        """Delegate to :func:`~aidatasetkit.lifecycle.save_model` (G2-LIF-01)."""
        from aidatasetkit.lifecycle import save_model

        return save_model(model, path, metadata=metadata, evidence=evidence, overwrite=overwrite)

    def load_model(
        self,
        path: str | os.PathLike[str],
        *,
        trusted: Iterable[str] | None = None,
        expected_sha256: str | None = None,
        allow_version_mismatch: bool = False,
        max_model_bytes: int = 1024 * 1024 * 1024,
    ) -> LoadedModel:
        """Delegate to :func:`~aidatasetkit.lifecycle.load_model` (G2-LIF-02)."""
        from aidatasetkit.lifecycle import load_model

        return load_model(
            path,
            trusted=trusted,
            expected_sha256=expected_sha256,
            allow_version_mismatch=allow_version_mismatch,
            max_model_bytes=max_model_bytes,
        )

    def predict_batch(
        self,
        model: Any,
        rows: Any,
        *,
        chunk_size: int = 10_000,
        id_column: str | None = None,
        with_probabilities: bool = False,
        options: Any = None,
        limits: Any = None,
    ) -> BatchPrediction:
        """Delegate to :func:`~aidatasetkit.lifecycle.predict_batch` (G2-LIF-03/04)."""
        from aidatasetkit.lifecycle import predict_batch

        return predict_batch(
            model,
            rows,
            chunk_size=chunk_size,
            id_column=id_column,
            with_probabilities=with_probabilities,
            options=options,
            limits=limits,
        )

    def model_card(self, source: Any) -> ModelCard:
        """Delegate to :func:`~aidatasetkit.lifecycle.model_card` (G2-LIF-05)."""
        from aidatasetkit.lifecycle import model_card

        return model_card(source)

    def detect_drift(
        self,
        reference: Any,
        current: pd.DataFrame,
        *,
        columns: Iterable[Any] | None = None,
        exclude: Iterable[Any] = (),
        bins: int = 10,
        max_categories: int = 50,
        thresholds: Mapping[str, float] | None = None,
        prediction: PredictionDrift | None = None,
        performance: PerformanceCheck | None = None,
        top_n: int = 5,
        feature_importance: Mapping[str, float] | None = None,
        major_share: float = 0.5,
    ) -> DriftReport:
        """Delegate to :func:`~aidatasetkit.monitoring.detect_drift` (G2-MON-01/03).

        Recommends; never retrains.
        """
        from aidatasetkit.monitoring import detect_drift

        return detect_drift(
            reference,
            current,
            columns=columns,
            exclude=exclude,
            bins=bins,
            max_categories=max_categories,
            thresholds=thresholds,
            prediction=prediction,
            performance=performance,
            top_n=top_n,
            feature_importance=feature_importance,
            major_share=major_share,
        )

    def prediction_drift(
        self,
        model: Any,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        *,
        bins: int = 10,
        thresholds: Mapping[str, float] | None = None,
    ) -> PredictionDrift:
        """Delegate to :func:`~aidatasetkit.monitoring.prediction_drift` (G2-MON-02)."""
        from aidatasetkit.monitoring import prediction_drift

        return prediction_drift(model, reference, current, bins=bins, thresholds=thresholds)

    def check_performance(
        self,
        model: Any,
        frame: pd.DataFrame,
        *,
        target: str,
        baseline: Any = None,
        metric: str | None = None,
        confidence_level: float = 0.95,
        n_resamples: int = 1000,
        random_state: int = 0,
        min_rows: int = 30,
    ) -> PerformanceCheck:
        """Delegate to :func:`~aidatasetkit.monitoring.check_performance` (G2-MON-02)."""
        from aidatasetkit.monitoring import check_performance

        return check_performance(
            model,
            frame,
            target=target,
            baseline=baseline,
            metric=metric,
            confidence_level=confidence_level,
            n_resamples=n_resamples,
            random_state=random_state,
            min_rows=min_rows,
        )

    def fairness_report(
        self,
        model: Any,
        frame: pd.DataFrame,
        *,
        target: str,
        sensitive: str,
        min_group_rows: int = 30,
        max_groups: int = 20,
        min_group_positives: int = 30,
    ) -> FairnessReport:
        """Delegate to :func:`~aidatasetkit.governance.fairness_report` (G2-GOV-01)."""
        from aidatasetkit.governance import fairness_report

        return fairness_report(
            model,
            frame,
            target=target,
            sensitive=sensitive,
            min_group_rows=min_group_rows,
            max_groups=max_groups,
            min_group_positives=min_group_positives,
        )

    def data_card(
        self,
        data: Any,
        *,
        name: str | None = None,
        load_metadata: Any = None,
        redact_values: bool = True,
        config: KitConfig | None = None,
    ) -> DataCard:
        """Delegate to :func:`~aidatasetkit.governance.data_card` (G2-GOV-02)."""
        from aidatasetkit.governance import data_card

        return data_card(
            data,
            name=name,
            load_metadata=load_metadata,
            redact_values=redact_values,
            config=config,
        )

    def fit_forecast(
        self,
        frame: pd.DataFrame,
        *,
        value_column: Hashable,
        time_column: Hashable,
        model: Any,
        horizon: int,
        seasonal_period: int | None = None,
        frequency: str | None = None,
        week_anchor: str = "MON",
        interval: float = 0.9,
        evaluate: bool = True,
        evaluation_origins: int = 12,
        random_state: int = 0,
    ) -> ModelForecast:
        """Delegate to :func:`~aidatasetkit.forecasting.fit_forecast` (G2-FOR-01/02/05)."""
        from aidatasetkit.forecasting import fit_forecast

        return fit_forecast(
            frame,
            value_column=value_column,
            time_column=time_column,
            model=model,
            horizon=horizon,
            seasonal_period=seasonal_period,
            frequency=frequency,
            week_anchor=week_anchor,
            interval=interval,
            evaluate=evaluate,
            evaluation_origins=evaluation_origins,
            random_state=random_state,
        )

    def rolling_backtest(
        self,
        frame: pd.DataFrame,
        *,
        value_column: Hashable,
        time_column: Hashable,
        model: Any,
        horizon: int = 1,
        step: int = 1,
        min_train_size: int | None = None,
        window: str = "expanding",
        seasonal_period: int | None = None,
        frequency: str | None = None,
        week_anchor: str = "MON",
        interval: float = 0.9,
        max_origins: int = 200,
        random_state: int = 0,
    ) -> BacktestReport:
        """Delegate to :func:`~aidatasetkit.forecasting.rolling_backtest` (G2-FOR-03/05)."""
        from aidatasetkit.forecasting import rolling_backtest

        return rolling_backtest(
            frame,
            value_column=value_column,
            time_column=time_column,
            model=model,
            horizon=horizon,
            step=step,
            min_train_size=min_train_size,
            window=window,
            seasonal_period=seasonal_period,
            frequency=frequency,
            week_anchor=week_anchor,
            interval=interval,
            max_origins=max_origins,
            random_state=random_state,
        )

    def build_eda_report(
        self,
        *,
        quality: QualityReport | None = None,
        multivariate: MultivariateSummary | None = None,
        title: str = "Exploratory data analysis",
    ) -> EdaReport:
        """Delegate to :func:`~aidatasetkit.statistics.build_eda_report` (G4-13).

        The profile argument is this session's :meth:`profile`.
        """
        from aidatasetkit.statistics import build_eda_report

        return build_eda_report(
            self.profile(), quality=quality, multivariate=multivariate, title=title
        )

    def assign_categorical_segments(
        self, frame: pd.DataFrame, column: str, *, segment_column: str = "segment"
    ) -> SegmentAssignment:
        """Delegate to segmentation.assign_categorical_segments (G6-01)."""
        from aidatasetkit.segmentation import assign_categorical_segments

        self._require_frame(frame, "assign_categorical_segments")
        return assign_categorical_segments(frame, column, segment_column=segment_column)

    def assign_numeric_bins(
        self,
        frame: pd.DataFrame,
        column: str,
        *,
        bins: int | Sequence[float] = 5,
        labels: Sequence[str] | None = None,
        segment_column: str = "segment",
    ) -> SegmentAssignment:
        """Delegate to segmentation.assign_numeric_bins (G6-02)."""
        from aidatasetkit.segmentation import assign_numeric_bins

        self._require_frame(frame, "assign_numeric_bins")
        return assign_numeric_bins(
            frame, column, bins=bins, labels=labels, segment_column=segment_column
        )

    def assign_rule_segments(
        self,
        frame: pd.DataFrame,
        rules: Sequence[Mapping[str, Any]],
        *,
        segment_column: str = "segment",
        default_segment: str = "other",
    ) -> SegmentAssignment:
        """Delegate to segmentation.assign_rule_segments (G6-03)."""
        from aidatasetkit.segmentation import assign_rule_segments

        self._require_frame(frame, "assign_rule_segments")
        return assign_rule_segments(
            frame,
            rules,
            segment_column=segment_column,
            default_segment=default_segment,
        )

    def profile_segments(
        self,
        assignment: SegmentAssignment | pd.DataFrame,
        labels: Any = None,
        *,
        value_columns: Sequence[str] | None = None,
    ) -> tuple[SegmentProfile, ...]:
        """Delegate to segmentation.profile_segments (G6-05); also (frame, labels)."""
        from aidatasetkit.segmentation import profile_segments

        return profile_segments(assignment, labels, value_columns=value_columns)

    def compare_assigned_segments(
        self,
        assignment: SegmentAssignment,
        *,
        value_columns: Sequence[str],
        segment_a: str,
        segment_b: str,
    ) -> SegmentComparisonResult:
        """Delegate to segmentation.compare_assigned_segments (G6-06)."""
        from aidatasetkit.segmentation import compare_assigned_segments

        return compare_assigned_segments(
            assignment,
            value_columns=value_columns,
            segment_a=segment_a,
            segment_b=segment_b,
        )

    def scale_frame(
        self, frame: pd.DataFrame, columns: Sequence[str], *, method: str = "standard"
    ) -> tuple[pd.DataFrame, FittedTableScaler]:
        """Delegate to segmentation.scale_frame (G6-08)."""
        from aidatasetkit.segmentation import scale_frame

        self._require_frame(frame, "scale_frame")
        return scale_frame(frame, columns, method=method)

    def percentile_ranks(
        self,
        values: Any,
        *,
        method: Literal["average", "min", "max", "dense", "ordinal"] = "average",
    ) -> np.ndarray:
        """Delegate to segmentation.percentile_ranks (G6-09)."""
        from aidatasetkit.segmentation import percentile_ranks

        return percentile_ranks(values, method=method)

    def weighted_metric(
        self, values: Any, weights: Any, *, metric: Literal["mean", "sum"] = "mean"
    ) -> WeightedMetricResult:
        """Delegate to segmentation.weighted_metric (G6-10)."""
        from aidatasetkit.segmentation import weighted_metric

        return weighted_metric(values, weights, metric=metric)

    def composite_metric(
        self,
        components: Mapping[str, float],
        weights: Mapping[str, float],
        *,
        name: str = "composite",
        reduce: Literal["weighted_sum", "weighted_mean"] = "weighted_sum",
    ) -> WeightedMetricResult:
        """Delegate to segmentation.composite_metric (G6-11)."""
        from aidatasetkit.segmentation import composite_metric

        return composite_metric(components, weights, name=name, reduce=reduce)

    def deterministic_score(
        self,
        frame: pd.DataFrame,
        weights: Mapping[str, float],
        *,
        score_column: str = "score",
        missing: Literal["refuse", "zero"] = "refuse",
    ) -> pd.DataFrame:
        """Delegate to segmentation.deterministic_score (G6-12)."""
        from aidatasetkit.segmentation import deterministic_score

        self._require_frame(frame, "deterministic_score")
        return deterministic_score(
            frame, weights, score_column=score_column, missing=missing
        )

    def financial_trend(
        self,
        frame: pd.DataFrame,
        *,
        time_column: str,
        frequency: str,
        revenue_column: str,
        cost_column: str,
        currency_column: str | None = None,
        group_by: Sequence[str] | None = None,
        missing_groups: str = "keep",
        missing_periods: str = "omit",
        limits: TemporalLimits | KitLimits | None = None,
    ) -> FinancialTrendResult:
        """Delegate to trends.financial_trend (G12-06)."""
        from aidatasetkit.trends import financial_trend

        self._require_frame(frame, "financial_trend")
        return financial_trend(
            frame,
            time_column=time_column,
            frequency=frequency,
            revenue_column=revenue_column,
            cost_column=cost_column,
            currency_column=currency_column,
            group_by=group_by,
            missing_groups=missing_groups,
            missing_periods=missing_periods,
            limits=limits,
        )

    def prepare_scoring_inputs(
        self,
        frame: pd.DataFrame,
        criteria: Mapping[str, Direction],
        *,
        method: str = "percentile",
        missing: str = "refuse",
    ) -> ScoringInputs:
        """Delegate to segmentation.prepare_scoring_inputs (G12-05)."""
        from aidatasetkit.segmentation import prepare_scoring_inputs

        self._require_frame(frame, "prepare_scoring_inputs")
        return prepare_scoring_inputs(frame, criteria, method=method, missing=missing)

    def build_dashboard(
        self,
        title: str,
        panels: Sequence[DashboardPanel],
        *,
        limits: DashboardLimits | None = None,
        notes: Sequence[str] = (),
    ) -> Dashboard:
        """Delegate to visualization.dashboard.build_dashboard (G12-09)."""
        from aidatasetkit.visualization.dashboard import build_dashboard

        return build_dashboard(title, panels, limits=limits, notes=notes)

    def export_dashboard_json(self, dashboard: Dashboard, path: str | Path) -> ExportResult:
        """Delegate to visualization.dashboard.export_dashboard_json (G12-09)."""
        from aidatasetkit.visualization.dashboard import export_dashboard_json

        return export_dashboard_json(dashboard, path)

    def build_multi_dataset_context(
        self,
        datasets: Mapping[str, pd.DataFrame],
        *,
        relationships: Sequence[DeclaredRelationship] = (),
        discover: bool = True,
        discovery_limits: DiscoveryLimits | None = None,
        limits: MultiDatasetLimits | None = None,
        **sections: Any,
    ) -> AnalyticalContext:
        """Delegate to evidence.build_multi_dataset_context (G12-13).

        ``**sections`` mirrors the target, which forwards them to
        :func:`~aidatasetkit.evidence.build_analytical_context`.
        """
        from aidatasetkit.evidence import build_multi_dataset_context

        if isinstance(datasets, dict):
            for role, frame in datasets.items():
                self._require_frame(frame, f"context:{role}")
                self._require_unique_columns(frame, f"context:{role}")
        return build_multi_dataset_context(
            datasets,
            relationships=relationships,
            discover=discover,
            discovery_limits=discovery_limits,
            limits=limits,
            **sections,
        )

    def flatten_records(
        self,
        records: Iterable[Mapping[str, Any]],
        *,
        separator: str = ".",
        list_join: str | None = None,
        limits: FlattenLimits | KitLimits | None = None,
    ) -> FlattenedRecords:
        """Delegate to ingestion.flatten_records (G12-01, G12-07)."""
        from aidatasetkit.ingestion import flatten_records

        return flatten_records(
            records, separator=separator, list_join=list_join, limits=limits
        )

    def split_multi_value(
        self,
        frame: pd.DataFrame,
        column: str,
        *,
        policy: MultiValuePolicy | None = None,
        id_column: str | None = None,
        limits: MultiValueLimits | KitLimits | None = None,
    ) -> MultiValueSplit:
        """Delegate to transform.split_multi_value (G12-04)."""
        from aidatasetkit.transform import split_multi_value

        self._require_frame(frame, "split_multi_value")
        return split_multi_value(
            frame, column, policy=policy, id_column=id_column, limits=limits
        )

    def multi_value_frequencies(
        self,
        frame: pd.DataFrame,
        column: str,
        *,
        by: str | None = None,
        policy: MultiValuePolicy | None = None,
        limits: MultiValueLimits | KitLimits | None = None,
        top: int | None = None,
    ) -> MultiValueFrequencies:
        """Delegate to transform.multi_value_frequencies (G12-04)."""
        from aidatasetkit.transform import multi_value_frequencies

        self._require_frame(frame, "multi_value_frequencies")
        return multi_value_frequencies(
            frame, column, by=by, policy=policy, limits=limits, top=top
        )

    def refuse_postgresql(self, *_args: Any, **_kwargs: Any) -> None:
        """Delegate to ingestion.refuse_postgresql (G1-15).

        Accepts and ignores any arguments, as the target does: it always raises.
        """
        from aidatasetkit.ingestion import refuse_postgresql

        return refuse_postgresql(*_args, **_kwargs)

    def build_analytical_context(
        self,
        *,
        audit: AuditArtifact | Mapping[str, Any] | None = None,
        statistics: Any = None,
        temporal: Any = None,
        forecasts: Any = None,
        segments: Any = None,
        comparisons: Any = None,
        relationships: Any = None,
        visualization_plan: Any = None,
        section_status: Mapping[str, SectionStatus | str] | None = None,
        section_kind: Mapping[str, AnalyticalKind | str] | None = None,
        section_errors: Mapping[str, str] | None = None,
        limitations: Sequence[str] = (),
        warnings: Sequence[str] = (),
        provenance: Mapping[str, Any] | None = None,
        limits: ContextLimits | None = None,
        redact_values: bool = True,
        created_at: str | None = None,
    ) -> AnalyticalContext:
        """Delegate to :func:`~aidatasetkit.evidence.build_analytical_context` (G9).

        Assembles a trustworthy analytical context from existing producer
        results. Does not recompute analytics, render charts, or call external
        AI providers.
        """
        from aidatasetkit.evidence import build_analytical_context

        try:
            context = build_analytical_context(
                audit=audit,
                statistics=statistics,
                temporal=temporal,
                forecasts=forecasts,
                segments=segments,
                comparisons=comparisons,
                relationships=relationships,
                visualization_plan=visualization_plan,
                section_status=section_status,
                section_kind=section_kind,
                section_errors=section_errors,
                limitations=limitations,
                warnings=warnings,
                provenance=provenance,
                limits=limits,
                redact_values=redact_values,
                created_at=created_at,
            )
        except Exception as error:
            self._record_failure("build_analytical_context", error, parameters={})
            raise
        self._record_mapping_success(
            "build_analytical_context",
            parameters={"redact_values": redact_values},
            result={
                "schema_version": getattr(context, "schema_version", None),
                "serialized_bytes": context.serialized_size_bytes()
                if hasattr(context, "serialized_size_bytes")
                else None,
            },
        )
        return context

    def operation_records(self) -> tuple[OperationRecord, ...]:
        """Return privacy-safe operation records accumulated in this session (G10-05)."""
        return tuple(self._operation_records)

    def run_record(self) -> RunRecord:
        """Return a :class:`~aidatasetkit.evidence.run_record.RunRecord` for this session."""
        from aidatasetkit.evidence.run_record import RunRecord

        return RunRecord(operations=tuple(self._operation_records))

    def _record_transform_success(self, result: Any) -> None:
        from aidatasetkit.evidence.run_record import operation_from_transform_result

        self._operation_records.append(operation_from_transform_result(result))

    def _record_mapping_success(
        self,
        operation: str,
        *,
        parameters: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        from aidatasetkit.evidence.run_record import operation_from_mapping

        self._operation_records.append(
            operation_from_mapping(
                operation,
                status="success",
                parameters=parameters,
                result=result,
            )
        )

    def _record_failure(
        self,
        operation: str,
        error: BaseException,
        *,
        parameters: dict[str, Any],
        withhold_message: bool = False,
    ) -> None:
        import dataclasses

        from aidatasetkit.evidence.run_record import operation_from_mapping
        from aidatasetkit.core.exceptions import LibraryResourceLimitError

        status: OperationStatus = (
            "refused" if isinstance(error, LibraryResourceLimitError) else "failed"
        )
        record = operation_from_mapping(
            operation,
            status=status,
            parameters=parameters,
            error=error,
        )
        if withhold_message:
            record = dataclasses.replace(
                record,
                error_message=(
                    f"{type(error).__name__} raised; message withheld from the "
                    "run record because it may quote data values."
                ),
            )
        self._operation_records.append(record)

    # ------------------------------------------------------------------ #
    # Load
    # ------------------------------------------------------------------ #

    def load(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame | None = None,
        *,
        limits: IngestionLimits | KitLimits | None = None,
    ) -> AIDataFacade:
        """Take ownership of a training frame, and optionally a test frame.

        Loading means loading. Nothing is profiled, prepared, fitted or measured
        here; the only work done is resolving the task, because every later step
        needs one answer to that and re-deriving it per step is how two parts of a
        run come to disagree.

        **This invalidates everything.** A session that kept a model trained on
        the previous frame would answer questions about data it had never seen.

        Args:
            train: Features and target together. Stored by reference and never
                modified; every internal operation reads or copies.
            test: Optional external rows for final prediction. It may or may not
                carry the target -- inference does not need the answer. It never
                takes part in fitting, comparison, ranking or evaluation.

        Returns:
            ``self``, so a load can be chained.

        Raises:
            SchemaError: If a frame is not a DataFrame, the target is absent from
                the training frame, or a declared identifier column is missing.
            TrainingError: If the training frame has no rows.
            WorkflowStateError: If the session came from :meth:`for_analytics`.
        """
        try:
            return self._load(train, test, limits=limits)
        except Exception as error:
            # The message is withheld: a task-detection refusal can quote
            # target labels, and the run record must not carry data values.
            self._record_failure(
                "load",
                error,
                parameters={
                    "has_test": test is not None,
                    "limits_applied": limits is not None,
                },
                withhold_message=True,
            )
            raise

    def _load(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame | None,
        *,
        limits: IngestionLimits | KitLimits | None,
    ) -> AIDataFacade:
        """The body of :meth:`load`; refusals are recorded by the caller."""
        if self._analytics_only:
            raise WorkflowStateError(
                "This session was created with AIDataFacade.for_analytics() and "
                "has no target, so it cannot load a frame for the modelling path. "
                "Create AIDataFacade(target=...) or AIDataFacade(task='clustering')."
            )
        if limits is not None:
            load_table(train, limits=limits)
            if test is not None:
                load_table(test, limits=limits)
        self._require_frame(train, "train")
        if not self._is_clustering and self._target not in train.columns:
            raise SchemaError(
                f"The target {self._target!r} is not a column of the training "
                f"frame. Available: {[str(c) for c in list(train.columns)[:20]]}."
            )
        if not len(train):
            raise TrainingError("The training frame has no rows.")
        if self._id_column is not None and self._id_column not in train.columns:
            raise SchemaError(
                f"The identifier column {self._id_column!r} is not in the training "
                "frame. Declare the one that is there, or drop id_column."
            )
        if test is not None:
            self._require_frame(test, "test")
            if not len(test):
                raise TrainingError(
                    "The test frame has no rows. A session that accepted it would "
                    "report a test set it could never predict for."
                )
            self._require_unique_columns(test, "test")
            if self._id_column is not None and self._id_column not in test.columns:
                raise SchemaError(
                    f"The identifier column {self._id_column!r} is not in the test "
                    "frame, so a prediction could not be joined back to its row."
                )
        self._require_unique_columns(train, "train")

        # Resolved before anything is stored, so a frame whose target cannot be
        # typed leaves the previous session intact rather than half-replaced.
        #
        # A clustering session has no target to resolve and keeps `None` here.
        # That is the honest record: a TargetProfile invented to fill the field
        # would put a task type nobody detected into the audit artifact, and
        # every consumer of it would be reading a fabrication.
        target_profile = (
            None
            if self._is_clustering
            else TaskDetector(self._config).detect(
                train[self._target],
                hint=self._task_hint,
                target_name=self._target,
                positive_label=self._positive_label,
            )
        )

        self._reset_everything()
        self._train = train
        self._test = test
        self._target_profile = target_profile
        self._record_mapping_success(
            "load",
            parameters={
                "has_test": test is not None,
                "limits_applied": limits is not None,
            },
            result={
                "train_rows": int(len(train)),
                "train_columns": int(train.shape[1]),
                "test_rows": None if test is None else int(len(test)),
                "task": None
                if target_profile is None
                else str(getattr(target_profile, "task", None)),
            },
        )
        return self

    @staticmethod
    def _require_frame(frame: Any, role: str) -> None:
        if not isinstance(frame, pd.DataFrame):
            raise SchemaError(
                f"The {role} data must be a pandas DataFrame, got "
                f"{type(frame).__name__}."
            )

    @staticmethod
    def _require_unique_columns(frame: pd.DataFrame, role: str) -> None:
        """Refuse duplicate labels here rather than deep inside a transformer.

        ``frame[label]`` returns a frame rather than a series when the label
        repeats, and every component downstream misbehaves differently. Left to
        surface on its own it arrived as a third-party message naming no column.
        """
        labels = list(frame.columns)
        duplicated = sorted({str(l) for l in labels if labels.count(l) > 1})
        if duplicated:
            raise SchemaError(
                f"The {role} frame has duplicate column label(s) {duplicated}. "
                "Rename them before loading -- selecting one of them returns two "
                "columns, and every step after that reads the wrong thing."
            )

    @property
    def task(self) -> TaskType:
        """The task this session is running.

        For a supervised session this is what the detector resolved from the
        target column. For a clustering session it is what the caller asked for,
        because there is no column to resolve it from.
        """
        self._require(self._train, "report the task", "no data is loaded")
        if self._is_clustering:
            return TaskType.CLUSTERING
        return self._require(
            self._target_profile, "report the task", "no data is loaded"
        ).task_type

    # ------------------------------------------------------------------ #
    # Reading the data
    # ------------------------------------------------------------------ #

    def profile(self) -> DatasetProfile:
        """Describe the shape of the training data.

        Delegates to :class:`~aidatasetkit.profiling.profiler.DataProfiler`.
        Computed once and returned unchanged on repeat calls -- it is a reading of
        a frame that cannot change while it is loaded, so recomputing it would
        cost time and return the same answer.

        Does not check quality, prepare anything, or fit anything.
        """
        train = self._require(self._train, "profile", "no data is loaded")
        if self._profile is None:
            try:
                self._profile = DataProfiler(self._config).profile(train)
            except Exception as error:
                self._record_failure("profile", error, parameters={})
                raise
            self._record_mapping_success(
                "profile",
                parameters={},
                result={
                    "row_count": int(self._profile.row_count),
                    "column_count": int(self._profile.column_count),
                },
            )
        return self._profile

    def statistics(self) -> dict[Hashable, DescriptiveSummary]:
        """Describe every numeric column quantitatively, keyed by the column's label.

        Keys are the frame's real column labels (RV4-001, R5-B): columns ``0``
        and ``"0"`` get two summaries. Before R5-B keys were ``str(label)``, so
        one of two such columns was dropped silently; a non-string label is now
        its own key (``stats[0]``, not ``stats["0"]``).

        A thin adapter over :class:`~aidatasetkit.statistics.engine.StatisticsEngine`,
        which works one column at a time. The facade chooses *which* columns --
        the numeric ones, from the profile -- and computes nothing itself.

        The values handed to the engine are prepared exactly as the profiler
        prepares them: missing dropped, non-finite dropped. An earlier version
        passed the raw column with ``nan_policy="omit"``, which kept infinities --
        so a column holding one produced a mean of ``inf`` here and a finite mean
        in the profile, two different answers to one question from one library.

        Cached like :meth:`profile`.
        """
        train = self._require(self._train, "compute statistics", "no data is loaded")
        if self._statistics is None:
            import numpy as np

            from aidatasetkit.core.types import ColumnKind

            summaries: dict[Hashable, DescriptiveSummary] = {}
            for name in self.profile().columns_of_kind(ColumnKind.NUMERIC):
                present = train[name].dropna()
                finite = present[
                    np.isfinite(present.to_numpy(dtype="float64", na_value=np.nan))
                ]
                if finite.empty:
                    continue
                summaries[name] = StatisticsEngine(finite).describe()
            self._statistics = summaries
        return dict(self._statistics)

    def check_quality(self, *, anomaly_scan: bool = False) -> QualityReport:
        """Look for the problems that quietly ruin a model.

        ``anomaly_scan=True`` (opt-in, W13, D-150) also runs Isolation Forest
        over the numeric feature columns and, when it flags rows, adds the
        ``possible_anomalous_rows`` finding (info, requires review) to the
        report it returns. The cached report, later calls without the flag and
        the audit are not changed, and neither is the verdict. The target, the
        id column and declared post-outcome columns are not scanned.

        Delegates to
        :class:`~aidatasetkit.profiling.quality.DataQualityInspector`, **with the
        target named**. That is not incidental: the target-dependent checks --
        leakage above all -- go silent without it, and a feature exactly equal to
        the target would pass unnoticed. S7's adversarial review found precisely
        that defect one layer down, and a regression test holds this door shut.

        Also records the run's verdict through the existing
        :func:`~aidatasetkit.evidence.policy.decide_verdict`, so the facade does
        not grow a second opinion about what counts as a blocker.

        Cached like :meth:`profile`.
        """
        train = self._require(self._train, "check quality", "no data is loaded")
        if self._quality is None:
            try:
                report = DataQualityInspector(self._config).inspect(
                    train, profile=self.profile(), target=self._target,
                    id_column=self._id_column,
                    available_after_outcome=self._available_after_outcome,
                )
            except Exception as error:
                self._record_failure("check_quality", error, parameters={})
                raise
            self._quality = report
            self._verdict, self._verdict_reasons = self._decide(train, report)
            self._record_mapping_success(
                "check_quality",
                parameters={"target": self._target},
                result={
                    "issue_count": int(len(getattr(report, "issues", ()) or ())),
                    "verdict": None if self._verdict is None else self._verdict.value,
                },
            )
        if anomaly_scan:
            # Returned only: the cached report, later default calls and the
            # audit stay as they were (Gate 8 W13, N1).
            return self._with_anomaly_finding(train, self._quality)
        return self._quality

    def _with_anomaly_finding(self, train: pd.DataFrame, report: QualityReport) -> QualityReport:
        """``report`` plus ``possible_anomalous_rows``, if the forest flags rows (W13)."""
        from aidatasetkit.anomaly import anomaly_finding, detect_anomalies
        from aidatasetkit.core.exceptions import ValidationError as _ValidationError

        if any(issue.code == "possible_anomalous_rows" for issue in report.issues):
            return report
        features = train.drop(columns=self._anomaly_exclusions(train))
        try:
            result = detect_anomalies(features, random_state=self._config.random_state)
        except _ValidationError:
            return report  # fewer than two numeric columns: nothing to scan
        finding = anomaly_finding(result)
        if finding is None:
            return report
        return QualityReport(issues=(*report.issues, finding))

    def _decide(
        self, train: pd.DataFrame, report: QualityReport
    ) -> tuple[Verdict, tuple[str, ...]]:
        """Ask the evidence layer for the verdict it would record.

        Built through :class:`~aidatasetkit.evidence.builder.AuditBuilder` rather
        than by calling :func:`decide_verdict` directly, because the policy takes
        three inputs and an earlier version passed one. Rule 3 -- *a feature the
        planner held back is REVIEW_REQUIRED* -- reads the preprocessing
        decisions, so omitting them made the facade's verdict quietly **laxer**
        than the audit artifact's on identical data. Two verdicts in one library
        disagreeing about the same frame is precisely the failure this project
        exists to make impossible.

        Now there is one path to a verdict, and it is the one the CLI writes into
        ``audit.json``.
        """
        from aidatasetkit.evidence import AuditBuilder

        artifact = AuditBuilder(dataset_name=None).build(
            train,
            profile=self.profile(),
            quality=report,
            target=self._target_profile,
            plan=self._plan_for_verdict(train),
        )
        return artifact.verdict, tuple(artifact.verdict_reasons)

    def _plan_for_verdict(self, train: pd.DataFrame) -> Any:
        """A plan for the verdict to read held-back features from.

        Any capability profile will do: the decisions that reach the verdict --
        a held-back identifier, an infinity, a many-levelled category -- are taken
        before the profile is consulted, so every profile agrees about them.
        """
        planner = PreprocessingPlanner(self._preprocessing)
        from aidatasetkit.core.types import PreprocessingProfile

        try:
            return planner.plan(
                train,
                self.profile(),
                PreprocessingProfile(
                    requires_scaling=False,
                    supports_sparse_input=False,
                    handles_missing_values=False,
                ),
                quality=self._quality,
                target=self._target,
            )
        except Exception:  # noqa: BLE001 - a plan that cannot be built is not a verdict input
            return None

    @property
    def verdict(self) -> Verdict:
        """The readiness verdict, once quality has been checked."""
        return self._require(
            self._verdict, "report the verdict", "quality has not been checked"
        )

    @property
    def verdict_reasons(self) -> tuple[str, ...]:
        """Why the verdict is what it is."""
        self._require(
            self._verdict, "report the verdict", "quality has not been checked"
        )
        return self._verdict_reasons

    # ------------------------------------------------------------------ #
    # Preparation
    # ------------------------------------------------------------------ #

    def prepare(self) -> dict[str, Any]:
        """Check that this data *can* be prepared, and work out how.

        **It fits nothing.** That is not a limitation, it is the contract: a
        preprocessor fitted here would have seen every row, and the training layer
        has not drawn its train/evaluation split yet. Fitting before that split is
        the single most effective way to destroy a model's evaluation, and a
        convenience method must not be the thing that does it.

        What it does is real work all the same. Preprocessing depends on model
        *capabilities*, and the twenty-four built-in models need five distinct
        pipelines between them, so there is no one prepared matrix to hand back.
        This derives the plan for each distinct capability profile the task's
        models require, which surfaces any planning failure now rather than in the
        middle of a comparison, and records what would happen to each column.

        For a supervised task the plans are derived from the **training side of
        the split**, which is the frame ``train()`` and ``compare_models()`` will
        actually plan against. Planning on every loaded row instead would report
        decisions that differ from the ones taken later -- a column constant in
        the training half but varying in the held-out half is decided differently
        by the two -- and a preview that does not match what happens is worse than
        no preview. A clustering run draws no split, so its preview is derived
        from every loaded row, for the same reason: that is what it will do.

        Returns:
            A mapping of capability-profile key to
            :class:`~aidatasetkit.preprocessing.types.PreprocessingPlan`.

        Raises:
            WorkflowStateError: If no data is loaded.
        """
        train = self._require(self._train, "prepare", "no data is loaded")
        if self._plans is not None:
            return dict(self._plans)

        # A clustering run draws no split -- three of the six clusterers cannot
        # label a row they were not fitted on, so there is no held-out side for
        # one to attach to -- and its runner fits on every loaded row. Planning
        # here on the same rows is therefore not a laxer preview, it is the
        # matching one; planning on a split half would report decisions that the
        # run never takes.
        if self._is_clustering:
            rows = train
        else:
            from aidatasetkit.training import split_rows

            target = self._require(self._target, "prepare", "no data is loaded")
            rows = split_rows(train[target], self.task, self._config).take(train)

        planner = PreprocessingPlanner(self._preprocessing)
        profile = DataProfiler(self._config).profile(rows)
        quality = DataQualityInspector(self._config).inspect(
            rows, profile=profile, target=self._target, id_column=self._id_column
        )

        plans: dict[str, Any] = {}
        for name in ModelFactory.available(task=self.task):
            capabilities = ModelFactory.registration(name).capabilities
            key = capabilities.preprocessing_profile().key
            if key in plans:
                continue
            plans[key] = planner.plan(
                rows,
                profile,
                capabilities.preprocessing_profile(),
                quality=quality,
                target=self._target,
            )
        self._plans = plans
        return dict(plans)

    # ------------------------------------------------------------------ #
    # Modelling
    # ------------------------------------------------------------------ #

    def _without_declared(self, frame: pd.DataFrame, target: str) -> pd.DataFrame:
        """``frame`` without the session's post-outcome columns (D-141, Gate 8 W12)."""
        from aidatasetkit.validation.runner import without_declared

        return without_declared(frame, target, self._available_after_outcome)

    def compare_models(
        self,
        models: list[str] | tuple[str, ...] | None = None,
        *,
        ranking_metric: str | None = None,
        model_params: dict[str, dict[str, Any]] | None = None,
    ) -> ComparisonResult:
        """Run several models across one experimental boundary.

        A thin call into :class:`~aidatasetkit.training.comparison.ModelComparator`.
        The split, the capability-driven preparation, the metrics, the ranking and
        the failure isolation all belong to it; this method chooses nothing.

        **This is not hyperparameter optimization.** Comparing ten models is
        exactly ten fits at their published defaults.

        **It does not select a model.** A ranking is a measurement under one
        dataset, one split and one metric; deciding what to do about it is yours.

        Repeat calls re-run the comparison and replace the previous result, and
        invalidate any model selected from it -- a leaderboard from a comparison
        that no longer exists is worse than none.

        Raises:
            WorkflowStateError: If no data is loaded, or quality has not been
                checked and the data is blocked.
            TrainingError: If the run cannot proceed.
        """
        train = self._require(self._train, "compare models", "no data is loaded")
        self._require_supervised("compare models")
        target = self._require(self._target, "compare models", "no data is loaded")
        self._refuse_if_frozen("compare models")
        self._refuse_if_blocked("compare models")

        result = ModelComparator(
            config=self._config,
            preprocessing_config=self._preprocessing,
        ).compare(
            self._without_declared(train, target),
            target=target,
            models=models,
            task=self.task,
            positive_label=self._positive_label,
            ranking_metric=ranking_metric,
            model_params=model_params,
        )
        if not result.succeeded:
            # The comparator raises when every model fails for one shared reason,
            # and returns normally when they fail for different ones. That second
            # case is still a comparison of nothing: storing it would install a
            # result with an empty ranking *and* discard a perfectly good previous
            # fit, on the strength of a run in which nothing was measured.
            reasons = "; ".join(
                f"{o.model_name}: {o.failure_reason}" for o in result.failed
            )
            raise TrainingError(
                f"All {len(result.outcomes)} model(s) failed, so there is nothing "
                f"to compare -- {reasons}"
            )

        # Stored only after it succeeds. A failed comparison leaves the previous
        # one in place rather than installing a half-built result.
        self._comparison = result
        self._reset_from_selection()
        return result

    @property
    def comparison(self) -> ComparisonResult:
        """The most recent comparison."""
        return self._require(
            self._comparison, "report a comparison", "no comparison has been run"
        )

    def select_model(self, model: str) -> str:
        """Choose the model to train. A human decision, recorded.

        Resolves aliases and validates the choice against the resolved target
        through :class:`~aidatasetkit.models.factory.ModelFactory`, so a regressor
        cannot be selected for a classification target.

        **Selecting does not train.** The two are separate because they are
        separate decisions, and because a facade that fitted on selection would
        make "have a look at that model" cost a fit.

        Choosing a different model discards the previous fit, its evaluation and
        its predictions.

        Args:
            model: A canonical name or an alias. Most short aliases name a family
                and need no task here -- the facade already knows it.

        Returns:
            The canonical name, which is what every later step records.
        """
        self._require_supervised("select a model")
        target_profile = self._require(
            self._target_profile, "select a model", "no data is loaded"
        )
        self._refuse_if_frozen("select a model")
        entry = ModelFactory.registration(model, task=self.task)
        entry.require_available()
        # Checked against the resolved target, not merely the task family, so a
        # binary-only model meets a multiclass target here rather than inside a
        # fit several steps later.
        entry.capabilities.validate_for(target_profile)

        if entry.canonical_name == self._selected:
            # Re-affirming the current choice is not a change, and discarding a
            # fit for it would punish saying the same thing twice. The docstring
            # promises "a different model"; this is what makes that true.
            return entry.canonical_name
        self._reset_from_selection()
        self._selected = entry.canonical_name
        return self._selected

    @property
    def selected_model(self) -> str:
        """The canonical name of the chosen model."""
        return self._require(
            self._selected, "report the selected model", "no model has been selected"
        )

    def train(self, **model_params: Any) -> TrainingResult:
        """Fit the selected model on the training rows.

        Delegates to :class:`~aidatasetkit.training.trainer.ModelTrainer`, which
        draws the split, prepares according to the model's capabilities, fits the
        preprocessor on training rows alone and then fits the estimator.

        Repeat calls refit and replace, discarding the previous evaluation and
        predictions along with the previous fit.

        Args:
            **model_params: Estimator parameters, passed through unchanged.
                Nothing here searches or tunes.

        Raises:
            WorkflowStateError: If no model has been selected, or the data is
                blocked.
        """
        train = self._require(self._train, "train", "no data is loaded")
        self._require_supervised("train")
        target = self._require(self._target, "train", "no data is loaded")
        target_profile = self._require(self._target_profile, "train", "no data is loaded")
        selected = self._require(self._selected, "train", "no model has been selected")
        self._refuse_if_frozen("train")
        self._refuse_if_blocked("train")

        from aidatasetkit.training import split_rows

        split = split_rows(train[target], self.task, self._config)
        trainer = ModelTrainer(
            config=self._config, preprocessing_config=self._preprocessing
        )
        training = trainer.train(
            split.take(self._without_declared(train, target)),
            target=target,
            model=selected,
            target_profile=target_profile,
            model_params=model_params or None,
        )
        # Only now. A fit that raised must not leave a session marked trained.
        self._reset_from_training()
        self._training = training
        self._split = split
        self._trainer = trainer
        return training

    @property
    def training(self) -> TrainingResult:
        """The most recent training result."""
        return self._require(
            self._training, "report a training result", "no model has been trained"
        )

    def evaluate(self) -> Any:
        """Measure the trained model on the validation rows.

        The validation rows are the held-out side of the split the training layer
        drew -- **not** the training rows, and **not** the external test frame.
        The model was not fitted on them. But if :meth:`compare_models` ranked
        models on the same split -- the same seed and fraction draw the same rows
        -- then these rows also *chose* the model, and this score is a
        development measurement, optimistic by however much the ranking
        exploited them. :attr:`status` reports that as
        ``validation_used_for_selection``. The independent estimate is
        :meth:`evaluate_final`, on an external test frame nothing else touched.

        Repeat calls recompute against the same held-out rows and return the same
        answer.

        Raises:
            WorkflowStateError: If no model has been trained.
        """
        self._require_supervised("evaluate")
        training = self._require(self._training, "evaluate", "no model has been trained")
        # Set together with _training by train(), so these never refuse on
        # their own; binding them narrows the optional attributes for mypy.
        trainer = self._require(self._trainer, "evaluate", "no model has been trained")
        split = self._require(self._split, "evaluate", "no model has been trained")
        train = self._require(self._train, "evaluate", "no model has been trained")
        target = self._require(self._target, "evaluate", "no model has been trained")
        evaluation = trainer.evaluate(
            training,
            split.take(train, evaluation=True),
            target=target,
        )
        self._evaluation = evaluation
        return evaluation

    @property
    def evaluation(self) -> Any:
        """The most recent evaluation report."""
        return self._require(
            self._evaluation, "report an evaluation", "no evaluation has been run"
        )

    def evaluate_final(self) -> FinalEvaluation:
        """Measure the trained model, once, on the external test frame.

        This is the one independent estimate a session produces. The test frame
        has taken part in nothing before this call: not in profiling or the
        quality verdict (both read the training frame), not in planning or
        fitting a preprocessor (fitted on the training side of the split), not in
        comparison or ranking (validation rows only), not in selection (a
        person's choice from that ranking), and not in fitting the estimator.
        The session performs no threshold search, and :meth:`cross_validate`,
        :meth:`tune`, :meth:`nested_cross_validate` and
        :meth:`select_then_evaluate` are stateless -- each reads only the frames
        it is handed and never the session's test frame -- so there is no other
        route by which it could.

        **Calling this freezes the experiment.** A score seen on the test rows
        that could still send you back to compare, select or retrain would make
        those rows part of development, and the next score on them would no
        longer be a test. After this call :meth:`compare_models`,
        :meth:`select_model` and :meth:`train` refuse until new data is loaded.
        Repeat calls return the same result without measuring again.

        The fitted preprocessor is applied, never refitted. Test rows that are
        exact copies of training rows are counted and reported, because a model
        scored on rows it may have learned is not being tested on them.

        Raises:
            WorkflowStateError: If no model has been trained, or no test frame
                was loaded.
            TrainingError: If the test frame does not carry the target.
        """
        self._require_supervised("run the final evaluation")
        training = self._require(
            self._training, "run the final evaluation", "no model has been trained"
        )
        test = self._require(
            self._test,
            "run the final evaluation",
            "no test frame was loaded -- pass one to load(train, test)",
        )
        if self._final is not None:
            return self._final

        # Set together with _training by train(), so these never refuse on
        # their own; binding them narrows the optional attributes for mypy.
        trainer = self._require(
            self._trainer, "run the final evaluation", "no model has been trained"
        )
        selected = self._require(
            self._selected, "run the final evaluation", "no model has been trained"
        )
        train = self._require(
            self._train, "run the final evaluation", "no model has been trained"
        )
        target = self._require(
            self._target, "run the final evaluation", "no model has been trained"
        )
        report = trainer.evaluate(training, test, target=target)
        final = FinalEvaluation(
            model_name=selected,
            report=report,
            test_rows=int(len(test)),
            rows_also_in_training=_rows_shared_with(test, train),
            validation_used_for_selection=self._validation_used_for_selection(),
        )
        # Only now: an evaluation that raised leaves the session unfrozen.
        self._final = final
        self._frozen = True
        return final

    @property
    def final_evaluation(self) -> FinalEvaluation:
        """The final evaluation, once it has been run."""
        return self._require(
            self._final, "report the final evaluation", "evaluate_final has not been run"
        )

    def _validation_used_for_selection(self) -> bool:
        """Whether the trained model's validation rows also ranked the comparison.

        Row identity, not configuration, decides it: the two splits are compared
        by fingerprint, so a comparison run under a different seed or fraction is
        correctly reported as not having seen these rows.
        """
        if self._comparison is None or self._split is None:
            return False
        return self._comparison.split.fingerprint == self._split.fingerprint

    def _refuse_if_frozen(self, operation: str) -> None:
        """Stop anything that could choose or refit a model after the final test."""
        if self._frozen:
            raise WorkflowStateError(
                f"Cannot {operation}: the final evaluation has been run, so the "
                "test rows have been seen. Choosing or refitting a model now would "
                "make them part of development, and a later score on them would "
                "not be a test. Load new data to start a new experiment."
            )

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #

    def predict_test(self, *, with_probabilities: bool = False) -> PredictionResult:
        """Predict for the external test frame.

        Delegates to :func:`~aidatasetkit.prediction.predictor.predict_frame`. The
        fitted preprocessor is *applied*, never refitted, so an unseen category in
        the test data follows the vocabulary learned in training and does not join
        it. Nothing here can change what the model knows.

        Classification predictions come back as the original labels. Regression
        predictions are quantities and pass through no encoder at all.

        Args:
            with_probabilities: Attach class probabilities when the model declares
                it can produce them, with the original class labels as column
                names.

        Raises:
            WorkflowStateError: If no model has been trained, or no test frame was
                loaded.
        """
        self._require_supervised("predict for the test frame")
        training = self._require(self._training, "predict", "no model has been trained")
        test = self._require(
            self._test,
            "predict for test data",
            "no test frame was loaded -- pass one to load(train, test)",
        )
        predictions = predict_frame(
            training,
            test,
            id_column=self._id_column,
            with_probabilities=with_probabilities,
        )
        self._predictions = predictions
        return predictions

    def predict(
        self, frame: pd.DataFrame, *, with_probabilities: bool = False
    ) -> PredictionResult:
        """Predict for any frame, without storing the result.

        The same delegation as :meth:`predict_test`, for rows that are not the
        loaded test set. Nothing is recorded on the session, because a prediction
        for an arbitrary frame is not part of this session's story.
        """
        self._require_supervised("predict")
        training = self._require(self._training, "predict", "no model has been trained")
        # Delegated whole, rather than pre-inspecting the frame here. An earlier
        # version wrote ``self._id_column in frame.columns``, which did two wrong
        # things at once: a non-DataFrame died on ``.columns`` with a bare
        # AttributeError before the prediction layer's own typed guard could
        # speak, and a frame missing the declared identifier silently came back
        # with no ids at all -- a result nobody could join to anything, reported
        # as a success. Both are the prediction layer's decisions to make.
        return predict_frame(
            training,
            frame,
            id_column=self._id_column,
            with_probabilities=with_probabilities,
        )

    @property
    def predictions(self) -> PredictionResult:
        """The most recent stored test predictions."""
        return self._require(
            self._predictions, "report predictions", "predict_test has not been run"
        )

    # ------------------------------------------------------------------ #
    # Clustering
    # ------------------------------------------------------------------ #

    def cluster(self, model: str, **model_params: Any) -> ClusteringResult:
        """Find a partition of the loaded rows, and measure its geometry.

        Available only on a session created with ``task="clustering"``. A thin
        call into :class:`~aidatasetkit.training.clustering.ClusteringRunner`,
        which owns the preparation, the fit and the metrics; this method chooses
        nothing.

        **The model is named, never chosen.** There is no ``cluster()`` without
        an argument that would pick one, and no search over ``k``. Both would be
        the library answering the question the analyst came to ask.

        **The metrics it returns are in-sample**, computed on the same rows the
        model was fitted on. That is a real limitation and the runner's docstring
        explains why it is not the leakage this library exists to prevent. Take a
        high silhouette as a description of this partition, not as evidence that
        it will reproduce on the next batch.

        Repeat calls refit and replace the previous result.

        Args:
            model: A canonical name or an alias -- ``kmeans``, ``dbscan``,
                ``birch`` and so on. Must be a clustering model.
            **model_params: Estimator parameters, passed through unchanged.
                ``n_clusters`` belongs here, and its default is inherited from
                scikit-learn rather than chosen for the data.

        Returns:
            A :class:`~aidatasetkit.training.clustering.ClusteringResult`.

        Raises:
            WorkflowStateError: If this is a supervised session, no data is
                loaded, or the data is blocked.
            IncompatibleModelError: If the named model is not a clusterer.
        """
        self._require_clustering("cluster")
        train = self._require(self._train, "cluster", "no data is loaded")
        # The same gate every supervised fit passes. Clustering does not make
        # BLOCKED data safe: a column of infinities or a frame that is 90%
        # missing wrecks a distance exactly as it wrecks a coefficient, and a
        # convenience method that skipped the check for the unsupervised half
        # would be a bypass in all but name.
        self._refuse_if_blocked("cluster")

        from aidatasetkit.training import ClusteringRunner

        runner = ClusteringRunner(
            config=self._config, preprocessing_config=self._preprocessing
        )
        result = runner.run(
            train,
            model=model,
            model_params=model_params or None,
            established=(self.profile(), self._quality),
        )
        # Only now, exactly as ``train`` does it. Resetting first would mean a
        # call that raised -- a misnamed model, a frame with no usable features --
        # discarded a perfectly good previous partition on its way out.
        self._reset_from_training()
        self._clustering = result
        return result

    @property
    def clustering(self) -> ClusteringResult:
        """The most recent clustering result."""
        return self._require(
            self._clustering, "report a clustering", "cluster() has not been run"
        )

    # ------------------------------------------------------------------ #
    # Safety
    # ------------------------------------------------------------------ #

    def _refuse_if_blocked(self, operation: str) -> None:
        """Stop a run whose data the existing safety contract calls blocked.

        The verdict is recomputed here rather than read from the cache. The
        session holds the caller's frame by reference, so a frame edited after
        ``check_quality()`` -- a leaky column added, a constant introduced -- would
        otherwise be trained on under a verdict describing the data as it used to
        be. Re-inspecting costs a few milliseconds and removes the only route by
        which BLOCKED data could reach a fit.

        Quality is checked here even if the user never asked, because a facade
        that trained without looking would make the safety step optional in
        practice whatever the documentation said.

        There is deliberately **no override parameter**. The library has never had
        one -- nothing in it trained until now -- and inventing a bypass in the
        convenience layer would make the easy path the one that skips the check.
        An analyst who has read the findings and decided to proceed anyway can use
        the training layer directly; that route is public, documented, and
        requires saying so explicitly.
        """
        # The profile is refreshed first, because the quality report and the
        # verdict are both read from it -- a stale profile would make a fresh
        # inspection describe the old frame anyway.
        # Every caller has already required a loaded frame; this binds it.
        train = self._require(self._train, operation, "no data is loaded")
        self._profile = DataProfiler(self._config).profile(train)
        self._quality = DataQualityInspector(self._config).inspect(
            train, profile=self._profile, target=self._target,
            id_column=self._id_column,
            available_after_outcome=self._available_after_outcome,
        )
        self._verdict, self._verdict_reasons = self._decide(train, self._quality)
        if self._verdict is not Verdict.BLOCKED:
            return
        reasons = "; ".join(self._verdict_reasons) or "see check_quality()"
        raise WorkflowStateError(
            f"Cannot {operation}: this data is BLOCKED by the quality checks -- "
            f"{reasons}. Resolve the findings, or use aidatasetkit.training "
            "directly if you have read them and intend to proceed anyway. There "
            "is no override here, because a bypass on the convenient path is a "
            "bypass everybody takes."
        )


def _rows_shared_with(test: pd.DataFrame, train: pd.DataFrame) -> int | None:
    """How many test rows are exact copies of some training row.

    Compared on the columns the two frames share, in the training frame's order,
    by pandas' row hash -- values and dtypes both. A test row identical to a
    training row is one the model may have memorised, so the count bounds how
    optimistic a final score can be for that reason. ``None`` when the frames
    share no column or hold a value that cannot be hashed; the count is then
    unknown rather than zero.
    """
    shared = [column for column in train.columns if column in test.columns]
    if not shared:
        return None
    try:
        seen = set(pd.util.hash_pandas_object(train[shared], index=False).tolist())
        hashes = pd.util.hash_pandas_object(test[shared], index=False).tolist()
    except TypeError:
        return None
    return sum(1 for value in hashes if value in seen)
