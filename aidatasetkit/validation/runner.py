"""Cross-validating one model: folds from scikit-learn, fits from the trainer.

The order, per fold:

1. take the fold's training and evaluation rows positionally;
2. profile and inspect the **training rows only** (``ModelTrainer.establish``);
3. fit the model with ``ModelTrainer.train`` on the training rows -- which
   plans and fits the preprocessor and the target encoder there and nowhere
   else;
4. score it with ``ModelTrainer.evaluate`` on the evaluation rows -- which
   *applies* the fitted preprocessor and never refits it;
5. do the same for the task's baseline model from the registry, on the same
   rows.

So the training layer's guarantee, "nothing is fitted on evaluation rows",
holds inside every fold, because the fold is just another call to the same
public path.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import CrossValidationError
from aidatasetkit.core.types import TargetProfile, TaskType
from aidatasetkit.evaluation import (
    CLASSIFICATION_METRICS,
    OPTIONAL_CLASSIFICATION_METRICS,
    DEFAULT_RANKING_METRIC,
    REGRESSION_METRICS,
    EvaluationReport,
)
from aidatasetkit.models import ModelFactory
from aidatasetkit.preprocessing import BlueprintCache, PreprocessingConfig
from aidatasetkit.profiling import TaskDetector
from aidatasetkit.profiling.quality import declared_post_outcome_columns
from aidatasetkit.profiling.task_detector import UNRESOLVED
from aidatasetkit.training import ClassWeightSpec, ModelTrainer
from aidatasetkit.validation.advisor import recommend_validation, require_columns
from aidatasetkit.validation.external import ResolvedModel, resolve_model
from aidatasetkit.validation.leakage import (
    deterministic_leakage_columns,
    duplicate_rows_across_boundary,
    duplicates_expected_by_chance,
    row_hashes,
    target_leakage_signals,
)
from aidatasetkit.validation.structure import date_like_columns
from aidatasetkit.validation.strategies import FoldRequest, coerce_strategy, plan_folds
from aidatasetkit.validation.summary import (
    GuidanceFacts,
    cross_validation_guidance,
    fold_warnings,
    summarise_metric,
)
from aidatasetkit.validation.types import (
    CrossValidationResult,
    FoldAssignment,
    FoldOutcome,
    LeakageReport,
    SplitPlan,
    Strategy,
)

__all__ = [
    "baseline_for", "cross_validate", "plan_validation", "resolve_target_profile", "tuning_advice",
]

_DEFAULT_SPLITS = 5


def cross_validate(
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
    """Estimate how one model performs on unseen rows, fold by fold.

    Args:
        frame: Features, target, and any group or time column. Read, never
            modified. ``group_column`` and ``time_column`` decide the folds and
            are **not** used as features.
        target: The label column.
        model: A registered model name or alias, or an estimator object with
            ``fit``/``predict``/``get_params``/``set_params`` (cloned per fold;
            the library's preprocessing is still applied to its input).
        strategy: ``"auto"`` (ask :func:`recommend_validation`), ``"kfold"``,
            ``"stratified"``, ``"group"``, ``"time_series"`` or ``"repeated"``.
        n_splits: Folds per pass. ``None``: the advisor's value for ``"auto"``,
            otherwise 5.
        n_repeats: Repeats for ``"repeated"`` (default 3). Refused elsewhere.
        group_column: Rows sharing a value are kept on one side of every fold.
        time_column: Datetime or numeric order column for ``"time_series"``.
        task: Optional task hint, checked by the task detector.
        positive_label: Event class for binary metrics (see the task detector).
        model_params: Estimator parameters, passed unchanged.
        metrics: Metrics to summarise, from the task's policy. The first is the
            primary metric; by default the whole policy, primary ``f1`` or
            ``rmse``. A classification run may also name the opt-in metrics
            ``"average_precision"`` and ``"roc_auc_ovr"`` (D-120); they are
            computed only when named.
        config: Seed, shuffle and thresholds.
        preprocessing_config: Preparation strategies, as for training.
        class_weight: ``None`` (unweighted), ``"balanced"`` or a mapping from
            class label to weight, applied to the model in every training fold
            (G2-IMB-01; see ``ModelTrainer.train``). The baseline stays
            unweighted. Refused for regression and for a model that accepts
            neither ``class_weight`` nor ``sample_weight``.
        available_after_outcome: Columns you know are recorded only after the
            outcome (a refund date, a final status). They are left out of every
            fold's inputs and a caveat names them (D-141). Only you can know
            when a value becomes available; no name heuristic adds to the list.
        n_jobs: Folds fitted in parallel worker processes (loky, through
            ``sklearn.utils.parallel``); ``None`` or
            1 (default) runs them one after the other, -1 uses every core. Each
            fold is fitted from its own rows and seed, so the result is
            identical whatever ``n_jobs`` is (W13, 06-H6, D-152); each worker
            keeps the parent's BLAS/OpenMP thread count, because some solvers
            (lbfgs) give different digits with a different count. Only the
            time and the memory (one copy of the frame per worker) change.

    Returns:
        A :class:`~aidatasetkit.validation.types.CrossValidationResult`.

    Raises:
        CrossValidationError: If the strategy is invalid for this data; the
            message names the fact and the fix.
    """
    _check_n_jobs(n_jobs)
    settings = config if config is not None else KitConfig()
    declared = declared_after_outcome(
        frame, target, available_after_outcome, (group_column, time_column)
    )
    profile, plan = _profile_and_plan(
        frame, target, strategy, n_splits, n_repeats, group_column, time_column,
        task, positive_label, settings,
    )
    chosen, primary = _resolve_metrics(metrics, profile.task_type)
    # A group key the advisor detected (D-115) identifies rows; like a declared
    # group_column it decides the folds and is not a feature.
    roles = {group_column, time_column, plan.group_column, plan.time_column, *declared}
    model_frame = frame.drop(columns=[c for c in frame.columns if c in roles])
    resolved = resolve_model(model, profile)
    run = _FoldRunner(
        model_frame, target, profile, resolved, model_params, settings,
        preprocessing_config if preprocessing_config is not None else PreprocessingConfig(),
        class_weight,
        detected_group=group_column is None and plan.group_column is not None,
        extra_metrics=tuple(m for m in chosen if m in OPTIONAL_CLASSIFICATION_METRICS),
    )
    folds = _run_folds(run, plan.folds, n_jobs)
    return _assemble(frame, target, profile, plan, folds, run, chosen, primary, settings,
                     declared)


def plan_validation(
    frame: pd.DataFrame,
    *,
    target: str,
    strategy: Strategy | str = "auto",
    n_splits: int | None = None,
    n_repeats: int | None = None,
    group_column: str | None = None,
    time_column: str | None = None,
    task: TaskType | str | None = None,
    positive_label: Any = UNRESOLVED,
    config: KitConfig | None = None,
) -> SplitPlan:
    """The folds :func:`cross_validate` would use, without fitting anything.

    Same arguments, same checks and the same refusals as
    :func:`cross_validate`; nothing is trained. Useful to look at the folds
    first, and used by the optimisation engine to draw the outer folds of a
    nested cross-validation.

    Raises:
        CrossValidationError: If the strategy is invalid for this data.
    """
    settings = config if config is not None else KitConfig()
    return _profile_and_plan(
        frame, target, strategy, n_splits, n_repeats, group_column, time_column,
        task, positive_label, settings,
    )[1]


def _profile_and_plan(
    frame: pd.DataFrame,
    target: str,
    strategy: Strategy | str,
    n_splits: int | None,
    n_repeats: int | None,
    group_column: str | None,
    time_column: str | None,
    task: Any,
    positive_label: Any,
    config: KitConfig,
) -> tuple[TargetProfile, SplitPlan]:
    require_columns(frame, target, group_column, time_column)
    profile = resolve_target_profile(frame, target, task, positive_label, config)
    request = _fold_request(
        frame, target, strategy, n_splits, n_repeats, group_column, time_column,
        task, positive_label, config,
    )
    return profile, plan_folds(frame, frame[target], profile.task_type, request, config)


def resolve_target_profile(
    frame: pd.DataFrame, target: str, task: Any, positive_label: Any, config: KitConfig
) -> TargetProfile:
    """The task detector's verdict on ``frame[target]``, after the W1 refusals.

    Refuses a target with missing values and a frame with no feature column,
    exactly as :func:`cross_validate` does.

    Raises:
        CrossValidationError: For a missing target value or no feature.
    """
    missing = int(frame[target].isna().sum())
    if missing:
        raise CrossValidationError(
            f"The target {target!r} has {missing} missing value(s); those rows can "
            "neither train nor be scored. Drop or fill them deliberately first."
        )
    if frame.shape[1] < 2:
        raise CrossValidationError("The frame holds only the target; there are no features.")
    return TaskDetector(config).detect(
        frame[target], hint=task, target_name=target, positive_label=positive_label
    )


def _resolve_metrics(
    metrics: Sequence[str] | None, task_type: TaskType
) -> tuple[tuple[str, ...], str]:
    policy = CLASSIFICATION_METRICS if task_type is TaskType.CLASSIFICATION else REGRESSION_METRICS
    if metrics is None:
        return tuple(policy), DEFAULT_RANKING_METRIC[task_type]
    if task_type is TaskType.CLASSIFICATION:
        policy = policy + OPTIONAL_CLASSIFICATION_METRICS
    if isinstance(metrics, str):
        metrics = (metrics,)
    chosen = tuple(dict.fromkeys(str(name) for name in metrics))
    unknown = [name for name in chosen if name not in policy]
    if not chosen or unknown:
        raise CrossValidationError(
            f"metrics={list(metrics)!r}: a {task_type.value} run measures "
            f"{list(policy)}; {unknown or 'none'} cannot be summarised."
        )
    return chosen, chosen[0]


def _fold_request(
    frame: pd.DataFrame,
    target: str,
    strategy: Strategy | str,
    n_splits: int | None,
    n_repeats: int | None,
    group_column: str | None,
    time_column: str | None,
    task: Any,
    positive_label: Any,
    config: KitConfig,
) -> FoldRequest:
    """Turn ``strategy="auto"`` into the advisor's answer; validate the rest."""
    if str(strategy).strip().lower() == "auto":
        advice = recommend_validation(
            frame, target, time_column=time_column, group_column=group_column,
            task=task, positive_label=positive_label, config=config,
        )
        detected = advice.facts.get("group_column") if advice.strategy is Strategy.GROUP else None
        return FoldRequest(
            strategy=advice.strategy,
            n_splits=n_splits if n_splits is not None else advice.n_splits,
            n_repeats=n_repeats if n_repeats is not None else (
                advice.n_repeats if advice.strategy is Strategy.REPEATED else None
            ),
            group_column=group_column if group_column is not None else detected,
            time_column=time_column,
        )
    return FoldRequest(
        strategy=coerce_strategy(strategy),
        n_splits=n_splits if n_splits is not None else _DEFAULT_SPLITS,
        n_repeats=n_repeats,
        group_column=group_column,
        time_column=time_column,
    )


def baseline_for(task_type: TaskType) -> str:
    """The registry's baseline model for ``task_type`` (first by name)."""
    names = [
        entry["canonical_name"]
        for entry in ModelFactory.catalog(task=task_type, include_unavailable=False)
        if entry["is_baseline"]
    ]
    if not names:
        raise CrossValidationError(
            f"No baseline model is registered for {task_type.value}; every result must "
            "carry one, so the run is refused."
        )
    return str(names[0])


@dataclass
class _FoldRunner:
    """Trains and scores the model and the baseline on each fold."""

    frame: pd.DataFrame
    target: str
    profile: TargetProfile
    resolved: ResolvedModel
    model_params: dict[str, Any] | None
    config: KitConfig
    preprocessing: PreprocessingConfig
    class_weight: ClassWeightSpec | None = None
    detected_group: bool = False
    extra_metrics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        cache = BlueprintCache()
        self.trainer = ModelTrainer(
            config=self.config, preprocessing_config=self.preprocessing,
            cache=cache, registry=self.resolved.registry,
        )
        self.baseline_trainer = ModelTrainer(
            config=self.config, preprocessing_config=self.preprocessing, cache=cache
        )
        self.baseline = baseline_for(self.profile.task_type)
        self.hashes = row_hashes(self.frame)
        self.quality_reports: list[Any] = []
        self.model_name = self.resolved.name

    def fold(self, assignment: FoldAssignment) -> FoldOutcome:
        train = assignment.take(self.frame)
        evaluation = assignment.take(self.frame, evaluation=True)
        established = self.trainer.establish(train, self.target)
        self.quality_reports.append(established[1])
        fitted = self.trainer.train(
            train, target=self.target, model=self.resolved.name,
            target_profile=self.profile, model_params=self.model_params,
            established=established, class_weight=self.class_weight,
        )
        self.model_name = fitted.model_name
        report = self.trainer.evaluate(
            fitted, evaluation, target=self.target, extra_metrics=self.extra_metrics
        )
        baseline = self.baseline_trainer.train(
            train, target=self.target, model=self.baseline,
            target_profile=self.profile, established=established,
        )
        baseline_report = self.baseline_trainer.evaluate(
            baseline, evaluation, target=self.target, extra_metrics=self.extra_metrics
        )
        return FoldOutcome(
            assignment=assignment,
            metrics=_values(report),
            baseline_metrics=_values(baseline_report),
            unavailable={m.name: str(m.reason) for m in report.unavailable},
            duplicate_rows_across_boundary=duplicate_rows_across_boundary(
                self.hashes, assignment
            ),
            training=fitted,
        )


def _check_n_jobs(n_jobs: Any) -> int:
    if n_jobs is None:
        return 1
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs == 0 or n_jobs < -1:
        raise CrossValidationError(
            f"n_jobs must be None, a positive whole number or -1 (every core), got {n_jobs!r}."
        )
    return n_jobs


def _one_fold(
    run: _FoldRunner, assignment: FoldAssignment, threads: dict[str, int] | None = None
) -> tuple[FoldOutcome, Any, str]:
    if threads:
        # A worker gets the parent's BLAS/OpenMP thread counts, not loky's
        # reduced share: solvers such as lbfgs sum in a thread-dependent order,
        # and experiment 17 measured different folds otherwise (D-152).
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=threads):
            outcome = run.fold(assignment)
    else:
        outcome = run.fold(assignment)
    return outcome, run.quality_reports[-1], run.model_name


def _parent_threads() -> dict[str, int]:
    from threadpoolctl import threadpool_info

    threads: dict[str, int] = {}
    for pool in threadpool_info():
        api = str(pool.get("user_api"))
        threads[api] = max(threads.get(api, 1), int(pool.get("num_threads") or 1))
    return threads


def _run_folds(
    run: _FoldRunner, assignments: Sequence[FoldAssignment], n_jobs: int | None
) -> list[FoldOutcome]:
    """Fit every fold, in order or in parallel worker processes (W13, D-152).

    In parallel, each worker gets its own copy of the runner, so what a fold
    records on it (the quality report, the model name) is sent back and set
    here in fold order: the result is the one a sequential run produces.
    """
    workers = _check_n_jobs(n_jobs)
    if workers == 1 or len(assignments) < 2:
        return [run.fold(assignment) for assignment in assignments]
    # Through scikit-learn's wrapper: the package never imports joblib itself
    # (its load is a pickle entry point the offline scan refuses).
    from sklearn.utils.parallel import Parallel, delayed

    threads = _parent_threads()
    done = Parallel(n_jobs=workers, backend="loky")(
        delayed(_one_fold)(run, assignment, threads) for assignment in assignments
    )
    run.quality_reports.extend(report for _, report, _ in done)
    run.model_name = done[-1][2]
    return [outcome for outcome, _, _ in done]


def _values(report: EvaluationReport) -> dict[str, float | None]:
    return {metric.name: metric.value if metric.is_available else None for metric in report}


def _assemble(
    frame: pd.DataFrame,
    target: str,
    profile: TargetProfile,
    plan: SplitPlan,
    folds: list[FoldOutcome],
    run: _FoldRunner,
    chosen: tuple[str, ...],
    primary: str,
    config: KitConfig,
    declared: tuple[str, ...] = (),
) -> CrossValidationResult:
    seed = int(config.random_state)
    summaries = tuple(summarise_metric(name, folds, seed) for name in chosen)
    boundary = tuple(f.duplicate_rows_across_boundary for f in folds)
    sampled, observed, expected = (
        duplicates_expected_by_chance(run.frame, seed) if sum(boundary) else (0, 0, None)
    )
    leakage = LeakageReport(
        duplicate_rows_per_fold=boundary,
        target_leakage_signals=target_leakage_signals(run.quality_reports),
        deterministic_columns=deterministic_leakage_columns(run.quality_reports),
        duplicate_rows_sampled=sampled,
        duplicate_rows_observed=observed,
        duplicate_rows_expected_by_chance=expected,
    )
    classification = profile.task_type is TaskType.CLASSIFICATION
    minority = _minority(profile) if classification else (None, None)
    primary_summary = next(s for s in summaries if s.name == primary)
    held_back, converted = _feature_fate(folds)
    roles = {target, plan.group_column, plan.time_column}
    dates = () if plan.time_column is not None else date_like_columns(frame, roles)
    notes = _validation_notes(plan, dates, detected_group=run.detected_group)
    if declared:
        notes += (
            f"Column(s) {list(declared)} were declared available only after the "
            "outcome (available_after_outcome) and were left out of every fold's "
            "inputs. Only you can know when a value becomes available; the "
            "library does not guess it from names.",
        )
    guidance = cross_validation_guidance(GuidanceFacts(
        model=run.model_name,
        baseline=run.baseline,
        primary=primary_summary,
        plan=plan,
        smallest_fold=min(len(f.assignment.evaluation_positions) for f in folds),
        leakage=leakage,
        minority_ratio=minority[0],
        minority_count=minority[1],
        minority_to_majority=_minority_to_majority(profile) if classification else None,
        imbalance_threshold=float(config.imbalance_threshold),
        held_back=held_back,
        converted=converted,
        input_count=int(run.frame.shape[1] - 1),
        validation_notes=notes,
        unused_datetime=_unused_datetime(frame, target, plan),
        class_weighted=run.class_weight is not None,
        neural_network=any(
            f.training is not None and _is_neural_network(f.training.estimator) for f in folds
        ),
    ))
    return CrossValidationResult(
        task_type=profile.task_type,
        target_name=str(target),
        model_name=run.model_name,
        external_model=run.resolved.external,
        baseline_model=run.baseline,
        plan=plan,
        folds=tuple(folds),
        summaries=summaries,
        primary_metric=primary,
        leakage=leakage,
        warnings=fold_warnings(folds, leakage, plan, classification, chosen)
        + _held_back_warnings(held_back, converted) + notes,
        guidance=guidance,
        held_back_features=held_back,
        converted_features=converted,
        validation_notes=notes,
        config_summary={
            "random_state": seed,
            "shuffle": bool(config.shuffle),
            "preprocessing": run.preprocessing.to_dict(),
            "class_weight": _requested_weights(run.class_weight),
        },
    )


def _feature_fate(folds: list[FoldOutcome]) -> tuple[dict[str, str], tuple[str, ...]]:
    """Columns held back or excluded in any fold, with the reason; columns converted.

    The reason is the one recorded in the most folds (ties: the first seen), so
    a column held back in some folds only is still named (D-112).
    """
    reasons: dict[str, dict[str, int]] = {}
    converted: dict[str, None] = {}
    for fold in folds:
        training = fold.training
        if training is None:
            continue
        for column, reason in training.held_back_reasons.items():
            counts = reasons.setdefault(column, {})
            counts[reason] = counts.get(reason, 0) + 1
        for column in training.converted_features:
            converted[column] = None
    held = {
        column: max(counts, key=lambda r: counts[r]) for column, counts in reasons.items()
    }
    return held, tuple(c for c in converted if c not in held)


def _held_back_warnings(held: dict[str, str], converted: tuple[str, ...]) -> tuple[str, ...]:
    warnings = tuple(
        f"Column {column!r} was not used by the model ({reason})."
        for column, reason in held.items()
    )
    if converted:
        warnings += (
            f"Text column(s) {list(converted)} were converted to numbers; the values "
            "that do not parse became missing.",
        )
    return warnings


def declared_after_outcome(
    frame: pd.DataFrame,
    target: str,
    columns: Sequence[str] | None,
    roles: tuple[str | None, ...] = (),
) -> tuple[str, ...]:
    """The validated post-outcome declaration for a fitting entry point (D-141).

    Shared by every entry point that fits a model, so a column declared once is
    left out everywhere; an unknown name is refused (Gate 8, W12).

    Raises:
        CrossValidationError: For a non-list, the target or a role column, or a
            name that is not a column.
    """
    return tuple(
        str(c) for c in declared_post_outcome_columns(
            frame, columns, target, roles=roles, error=CrossValidationError
        )
    )


def without_declared(
    frame: pd.DataFrame,
    target: str,
    columns: Sequence[str] | None,
    roles: tuple[str | None, ...] = (),
) -> pd.DataFrame:
    """``frame`` without its declared post-outcome columns (D-141, Gate 8 W12).

    The entry points that tune or refit a model call this first, so a column
    declared once never reaches a fit. The caller's frame is not modified.
    """
    declared = declared_after_outcome(frame, target, columns, roles)
    return frame.drop(columns=list(declared)) if declared else frame


def _validation_notes(
    plan: SplitPlan, dates: tuple[str, ...], *, detected_group: bool
) -> tuple[str, ...]:
    """Loud notes about the structure the folds did or did not follow (D-115)."""
    notes: list[str] = []
    if plan.strategy is Strategy.GROUP and plan.group_column and detected_group:
        notes.append(
            f"Folds were grouped by {plan.group_column!r}, detected as a group key "
            "(its name identifies an entity and its values repeat); it is not used "
            "as a feature. Pass strategy= explicitly to choose otherwise."
        )
    if dates and plan.strategy is not Strategy.TIME_SERIES:
        notes.append(
            f"Date-like column(s) {list(dates)} were not used to order the folds; if "
            "the rows are a sequence in time, these shuffled scores are optimistic. "
            "Pass time_column= to validate forward in time."
        )
    return tuple(notes)


def _minority_to_majority(profile: TargetProfile) -> float | None:
    counts = profile.class_counts
    if not counts or max(counts.values()) <= 0:
        return None
    return float(min(counts.values())) / float(max(counts.values()))


def _is_neural_network(estimator: Any) -> bool:
    """Whether a fitted estimator declares itself a neural network (W7 MLPs do)."""
    return getattr(estimator, "model_family", None) == "neural_network"


def _requested_weights(spec: ClassWeightSpec | None) -> Any:
    if spec is None or isinstance(spec, str):
        return spec
    return {str(label): float(weight) for label, weight in dict(spec).items()}


def _minority(profile: TargetProfile) -> tuple[float | None, int | None]:
    counts = profile.class_counts
    if not counts:
        return None, None
    smallest = int(min(counts.values()))
    return smallest / float(sum(counts.values())), smallest


def _unused_datetime(frame: pd.DataFrame, target: str, plan: SplitPlan) -> tuple[str, ...]:
    roles = {target, plan.group_column, plan.time_column}
    return tuple(
        str(column) for column in frame.columns
        if column not in roles and pd.api.types.is_datetime64_any_dtype(frame[column])
    )


def tuning_advice(results: Sequence[CrossValidationResult]) -> tuple[str, ...]:
    """Boosting-tuning advice across several cross-validations (W13, 02-F4, D-155).

    Reads each result's mean ROC-AUC (available when ``"roc_auc"`` was among
    its metrics) and returns the advice of
    :func:`aidatasetkit.training.comparison.boosting_tuning_advice`: a
    gradient-boosting model more than 0.1 below the best linear model is told
    to tune ``learning_rate``, ``max_leaf_nodes`` and ``class_weight`` with
    ``optimize()``. Advice only.
    """
    from aidatasetkit.training.comparison import boosting_tuning_advice

    scores: dict[str, float | None] = {}
    for result in results:
        try:
            scores[result.model_name] = result.summary_for("roc_auc").mean
        except (KeyError, ValueError, CrossValidationError):
            scores[result.model_name] = None
    return boosting_tuning_advice(scores)
