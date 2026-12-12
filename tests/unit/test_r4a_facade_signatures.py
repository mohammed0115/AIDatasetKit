"""R4-A: every facade delegate declares its target's parameters (ARCH-004).

The delegates used to accept ``**kwargs: Any`` and forward them, so neither an
IDE nor mypy could see a single parameter name. They now spell out the target's
parameters. Oracle: :func:`inspect.signature` and :func:`typing.get_type_hints`
on the *target* function -- the facade must declare the same parameters (name,
kind, default, resolved type), less only the argument the facade supplies
itself (``build_eda_report``'s ``profile``).

Behaviour checks: a call with no optional argument and a call with every
argument passes the same values to the target as calling the target directly.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import typing
from collections.abc import Callable

import pandas as pd
import pytest

from aidatasetkit.facade import AIDataFacade
from aidatasetkit.facade import facade as facade_module

# facade method -> (module, target function, parameters the facade supplies)
DELEGATES: dict[str, tuple[str, str, frozenset[str]]] = {
    "validate_relationship": ("aidatasetkit.contracts", "validate_relationship", frozenset()),
    "check_dataset_schema_compatibility": (
        "aidatasetkit.contracts", "check_dataset_schema_compatibility", frozenset(),
    ),
    "apply_validated_join": ("aidatasetkit.transform", "apply_validated_join", frozenset()),
    "discover_relationships": ("aidatasetkit.contracts", "discover_relationships", frozenset()),
    "cross_dataset_aggregate": ("aidatasetkit.transform", "cross_dataset_aggregate", frozenset()),
    "cross_dataset_compare": ("aidatasetkit.trends", "cross_dataset_compare", frozenset()),
    "aggregate_by_period": ("aidatasetkit.trends", "aggregate_by_period", frozenset()),
    "compare_periods": ("aidatasetkit.trends", "compare_periods", frozenset()),
    "period_over_period": ("aidatasetkit.trends", "period_over_period", frozenset()),
    "rolling_metrics": ("aidatasetkit.trends", "rolling_metrics", frozenset()),
    "detect_trend": ("aidatasetkit.trends", "detect_trend", frozenset()),
    "temporal_anomaly_candidates": (
        "aidatasetkit.trends", "temporal_anomaly_candidates", frozenset(),
    ),
    "seasonality_indicators": ("aidatasetkit.trends", "seasonality_indicators", frozenset()),
    "compare_datasets": ("aidatasetkit.trends", "compare_datasets", frozenset()),
    "compare_segments": ("aidatasetkit.trends", "compare_segments", frozenset()),
    "forecast": ("aidatasetkit.trends", "forecast", frozenset()),
    "backtest_forecast": ("aidatasetkit.trends", "backtest_forecast", frozenset()),
    "financial_trend": ("aidatasetkit.trends", "financial_trend", frozenset()),
    "categorical_association": (
        "aidatasetkit.statistics", "categorical_association", frozenset(),
    ),
    "multivariate_summary": ("aidatasetkit.statistics", "multivariate_summary", frozenset()),
    "ttest_independent": ("aidatasetkit.statistics", "ttest_independent", frozenset()),
    "mann_whitney_u": ("aidatasetkit.statistics", "mann_whitney_u", frozenset()),
    "build_eda_report": (
        "aidatasetkit.statistics", "build_eda_report", frozenset({"profile"}),
    ),
    "assign_categorical_segments": (
        "aidatasetkit.segmentation", "assign_categorical_segments", frozenset(),
    ),
    "assign_numeric_bins": ("aidatasetkit.segmentation", "assign_numeric_bins", frozenset()),
    "assign_rule_segments": ("aidatasetkit.segmentation", "assign_rule_segments", frozenset()),
    "profile_segments": ("aidatasetkit.segmentation", "profile_segments", frozenset()),
    "compare_assigned_segments": (
        "aidatasetkit.segmentation", "compare_assigned_segments", frozenset(),
    ),
    "scale_frame": ("aidatasetkit.segmentation", "scale_frame", frozenset()),
    "percentile_ranks": ("aidatasetkit.segmentation", "percentile_ranks", frozenset()),
    "weighted_metric": ("aidatasetkit.segmentation", "weighted_metric", frozenset()),
    "composite_metric": ("aidatasetkit.segmentation", "composite_metric", frozenset()),
    "deterministic_score": ("aidatasetkit.segmentation", "deterministic_score", frozenset()),
    "prepare_scoring_inputs": (
        "aidatasetkit.segmentation", "prepare_scoring_inputs", frozenset(),
    ),
    "build_dashboard": ("aidatasetkit.visualization.dashboard", "build_dashboard", frozenset()),
    "export_dashboard_json": (
        "aidatasetkit.visualization.dashboard", "export_dashboard_json", frozenset(),
    ),
    "build_multi_dataset_context": (
        "aidatasetkit.evidence", "build_multi_dataset_context", frozenset(),
    ),
    "build_analytical_context": (
        "aidatasetkit.evidence", "build_analytical_context", frozenset(),
    ),
    "flatten_records": ("aidatasetkit.ingestion", "flatten_records", frozenset()),
    "split_multi_value": ("aidatasetkit.transform", "split_multi_value", frozenset()),
    "multi_value_frequencies": ("aidatasetkit.transform", "multi_value_frequencies", frozenset()),
    "refuse_postgresql": ("aidatasetkit.ingestion", "refuse_postgresql", frozenset()),
    # Gen II W1: validation engine delegates.
    "cross_validate": ("aidatasetkit.validation", "cross_validate", frozenset()),
    "recommend_validation": ("aidatasetkit.validation", "recommend_validation", frozenset()),
    # Gen II W2: optimisation engine delegates.
    "tune": ("aidatasetkit.optimization", "tune", frozenset()),
    "nested_cross_validate": ("aidatasetkit.optimization", "nested_cross_validate", frozenset()),
    "select_then_evaluate": ("aidatasetkit.optimization", "select_then_evaluate", frozenset()),
    # Gen II W3: explainability and diagnostics delegates.
    "permutation_importance": ("aidatasetkit.explain", "permutation_importance", frozenset()),
    "partial_dependence": ("aidatasetkit.explain", "partial_dependence", frozenset()),
    "native_importance": ("aidatasetkit.explain", "native_importance", frozenset()),
    "shap_values": ("aidatasetkit.explain", "shap_values", frozenset()),
    "explanation_stability": ("aidatasetkit.explain", "explanation_stability", frozenset()),
    "calibration_report": ("aidatasetkit.diagnostics", "calibration_report", frozenset()),
    "calibrate_probabilities": ("aidatasetkit.diagnostics", "calibrate_probabilities", frozenset()),
    "select_threshold": ("aidatasetkit.diagnostics", "select_threshold", frozenset()),
    "apply_threshold": ("aidatasetkit.diagnostics", "apply_threshold", frozenset()),
    "evaluate_subgroups": ("aidatasetkit.diagnostics", "evaluate_subgroups", frozenset()),
    # Gen II W4: model lifecycle delegates.
    "save_model": ("aidatasetkit.lifecycle", "save_model", frozenset()),
    "load_model": ("aidatasetkit.lifecycle", "load_model", frozenset()),
    "predict_batch": ("aidatasetkit.lifecycle", "predict_batch", frozenset()),
    "model_card": ("aidatasetkit.lifecycle", "model_card", frozenset()),
    # Gen II W5: monitoring and governance delegates.
    "detect_drift": ("aidatasetkit.monitoring", "detect_drift", frozenset()),
    "prediction_drift": ("aidatasetkit.monitoring", "prediction_drift", frozenset()),
    "check_performance": ("aidatasetkit.monitoring", "check_performance", frozenset()),
    "fairness_report": ("aidatasetkit.governance", "fairness_report", frozenset()),
    "data_card": ("aidatasetkit.governance", "data_card", frozenset()),
    # Gen II W6: forecasting delegates.
    "fit_forecast": ("aidatasetkit.forecasting", "fit_forecast", frozenset()),
    "rolling_backtest": ("aidatasetkit.forecasting", "rolling_backtest", frozenset()),
    # Gen II W13: anomaly detection delegate.
    "detect_anomalies": ("aidatasetkit.anomaly", "detect_anomalies", frozenset()),
}

#: Public methods that call a library function but are deliberately not a
#: parameter-for-parameter mirror of it. Each reason is part of the contract.
NOT_MIRRORED: dict[str, str] = {
    "transform": "accepts any object as `operation` and refuses a non-TransformOperation "
    "with SchemaError; forwards limits and timeout_seconds unchanged (timeout_seconds "
    "since R5-B, NEW-R4A-001; see tests/unit/test_r5b_facade_transform_timeout.py)",
    "join_tables": "accepts any object as `operation` and refuses a non-TransformOperation "
    "with SchemaError",
    "transform_pipeline": "builds a TransformPipeline (limits) and runs it (frame, "
    "operations, frames): two targets, not one",
}


def _target(method: str) -> Callable[..., typing.Any]:
    module, name, _ = DELEGATES[method]
    return typing.cast(Callable[..., typing.Any], getattr(importlib.import_module(module), name))


def _facade_namespace() -> dict[str, typing.Any]:
    """The facade module's globals plus its TYPE_CHECKING-only imports."""
    namespace = dict(vars(facade_module))
    block = next(
        node for node in ast.parse(inspect.getsource(facade_module)).body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING"
    )
    exec(compile(ast.Module(body=block.body, type_ignores=[]), "<type-checking>", "exec"), namespace)  # noqa: S102
    return namespace


def _parameters(function: Callable[..., typing.Any], skip: frozenset[str]) -> list[inspect.Parameter]:
    return [
        p for p in inspect.signature(function).parameters.values()
        if p.name != "self" and p.name not in skip
    ]


@pytest.mark.parametrize("method", sorted(DELEGATES))
def test_the_facade_declares_the_targets_parameters(method: str) -> None:
    skip = DELEGATES[method][2]
    facade_params = _parameters(getattr(AIDataFacade, method), frozenset())
    target_params = _parameters(_target(method), skip)
    shape = [(p.name, p.kind, p.default) for p in facade_params]
    assert shape == [(p.name, p.kind, p.default) for p in target_params]


@pytest.mark.parametrize("method", sorted(DELEGATES))
def test_the_facade_declares_the_targets_parameter_types(method: str) -> None:
    skip = DELEGATES[method][2]
    facade_hints = typing.get_type_hints(
        getattr(AIDataFacade, method), globalns=_facade_namespace()
    )
    target_hints = typing.get_type_hints(_target(method))
    # A parameter the target leaves unannotated (refuse_postgresql's
    # *_args/**_kwargs) has no type to mirror.
    names = [p.name for p in _parameters(_target(method), skip) if p.name in target_hints]
    assert {n: facade_hints.get(n) for n in names} == {n: target_hints.get(n) for n in names}


def test_every_delegate_is_classified() -> None:
    """A new public method that forwards to the library must be listed here."""
    calls_library: set[str] = set()
    for name, member in inspect.getmembers(AIDataFacade, inspect.isfunction):
        if name.startswith("_"):
            continue
        imported = {
            alias.name
            for node in ast.walk(ast.parse(inspect.getsource(member).strip()))
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        if imported:
            calls_library.add(name)
    # The session's own steps import helpers but delegate nothing one-to-one.
    own_steps = {"run_record", "statistics", "prepare", "train", "cluster"}
    assert calls_library == set(DELEGATES) | set(NOT_MIRRORED) | own_steps


def test_no_public_method_forwards_bare_keyword_arguments() -> None:
    """``**kwargs`` survives only where the target itself declares it."""
    with_var_keyword = sorted(
        name
        for name, member in inspect.getmembers(AIDataFacade, inspect.isfunction)
        if not name.startswith("_")
        and any(
            p.kind is inspect.Parameter.VAR_KEYWORD
            for p in inspect.signature(member).parameters.values()
        )
    )
    # train/cluster: **model_params are estimator parameters, documented as such.
    assert with_var_keyword == [
        "build_multi_dataset_context",  # target: **sections
        "cluster",
        "detect_anomalies",  # target: **params, the detector's own parameters
        "refuse_postgresql",  # target: **_kwargs, always raises
        "train",
    ]
    for method in ("build_multi_dataset_context", "detect_anomalies", "refuse_postgresql"):
        assert any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in _parameters(_target(method), frozenset())
        )


def test_train_and_cluster_return_their_result_types() -> None:
    from aidatasetkit.training import ClusteringResult, TrainingResult

    namespace = _facade_namespace()
    for name, kind in (
        ("train", TrainingResult),
        ("training", TrainingResult),
        ("cluster", ClusteringResult),
        ("clustering", ClusteringResult),
    ):
        member = getattr(AIDataFacade, name)
        function = member.fget if isinstance(member, property) else member
        assert typing.get_type_hints(function, globalns=namespace)["return"] is kind, name


# --------------------------------------------------------------------------- #
# Behaviour: the explicit forwarding passes what the caller passed
# --------------------------------------------------------------------------- #

FRAME = pd.DataFrame(
    {
        "d": pd.date_range("2024-01-01", periods=12, freq="MS"),
        "v": [1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 8.0, 7.0, 9.0, 11.0, 10.0, 12.0],
        "g": ["a", "b"] * 6,
    }
)


def test_defaults_reach_the_target_unchanged() -> None:
    from aidatasetkit.trends import detect_trend

    session = AIDataFacade.for_analytics()
    via_facade = session.detect_trend(FRAME, value_column="v", order_by="d")
    direct = detect_trend(FRAME, value_column="v", order_by="d")
    assert via_facade.to_dict() == direct.to_dict()


def test_every_argument_reaches_the_target() -> None:
    from aidatasetkit.trends import aggregate_by_period

    kwargs: dict[str, typing.Any] = {
        "time_column": "d",
        "frequency": "quarter",
        "aggregations": [{"column": "v", "fn": "sum", "name": "t"}],
        "group_by": ["g"],
        "period_column": "q",
        "week_anchor": "MON",
    }
    session = AIDataFacade.for_analytics()
    via_facade = session.aggregate_by_period(FRAME, **kwargs)
    direct = aggregate_by_period(FRAME, **kwargs)
    pd.testing.assert_frame_equal(via_facade.frame, direct.frame)
    assert list(via_facade.frame.columns) == list(direct.frame.columns)
    assert "q" in via_facade.frame.columns


def test_positional_arguments_the_target_accepts_are_accepted() -> None:
    session = AIDataFacade.for_analytics()
    by_keyword = session.categorical_association(FRAME, row="g", column="g")
    by_position = session.categorical_association(FRAME, "g", "g")
    assert by_keyword.to_dict() == by_position.to_dict()


def test_an_unknown_keyword_is_still_a_type_error() -> None:
    session = AIDataFacade.for_analytics()
    extra: dict[str, typing.Any] = {"no_such_option": 1}
    with pytest.raises(TypeError, match="no_such_option"):
        session.detect_trend(FRAME, value_column="v", order_by="d", **extra)


def test_build_analytical_context_records_the_redaction_choice() -> None:
    session = AIDataFacade.for_analytics()
    session.build_analytical_context(redact_values=False)
    session.build_analytical_context()
    records = session.operation_records()
    assert [r.parameters["redact_values"] for r in records] == [False, True]
