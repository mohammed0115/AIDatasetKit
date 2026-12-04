"""Compare facade delegate signatures with their targets. Candidate tree."""
import importlib
import inspect

import aidatasetkit

print("FILE", aidatasetkit.__file__)
from aidatasetkit.facade.facade import AIDataFacade

DELEGATES = {
    "validate_relationship": ("aidatasetkit.contracts", "validate_relationship", frozenset()),
    "check_dataset_schema_compatibility": ("aidatasetkit.contracts", "check_dataset_schema_compatibility", frozenset()),
    "apply_validated_join": ("aidatasetkit.transform", "apply_validated_join", frozenset()),
    "discover_relationships": ("aidatasetkit.contracts", "discover_relationships", frozenset()),
    "cross_dataset_aggregate": ("aidatasetkit.transform", "cross_dataset_aggregate", frozenset()),
    "cross_dataset_compare": ("aidatasetkit.trends", "cross_dataset_compare", frozenset()),
    "aggregate_by_period": ("aidatasetkit.trends", "aggregate_by_period", frozenset()),
    "compare_periods": ("aidatasetkit.trends", "compare_periods", frozenset()),
    "period_over_period": ("aidatasetkit.trends", "period_over_period", frozenset()),
    "rolling_metrics": ("aidatasetkit.trends", "rolling_metrics", frozenset()),
    "detect_trend": ("aidatasetkit.trends", "detect_trend", frozenset()),
    "temporal_anomaly_candidates": ("aidatasetkit.trends", "temporal_anomaly_candidates", frozenset()),
    "seasonality_indicators": ("aidatasetkit.trends", "seasonality_indicators", frozenset()),
    "compare_datasets": ("aidatasetkit.trends", "compare_datasets", frozenset()),
    "compare_segments": ("aidatasetkit.trends", "compare_segments", frozenset()),
    "forecast": ("aidatasetkit.trends", "forecast", frozenset()),
    "backtest_forecast": ("aidatasetkit.trends", "backtest_forecast", frozenset()),
    "financial_trend": ("aidatasetkit.trends", "financial_trend", frozenset()),
    "categorical_association": ("aidatasetkit.statistics", "categorical_association", frozenset()),
    "multivariate_summary": ("aidatasetkit.statistics", "multivariate_summary", frozenset()),
    "ttest_independent": ("aidatasetkit.statistics", "ttest_independent", frozenset()),
    "mann_whitney_u": ("aidatasetkit.statistics", "mann_whitney_u", frozenset()),
    "build_eda_report": ("aidatasetkit.statistics", "build_eda_report", frozenset({"profile"})),
    "assign_categorical_segments": ("aidatasetkit.segmentation", "assign_categorical_segments", frozenset()),
    "assign_numeric_bins": ("aidatasetkit.segmentation", "assign_numeric_bins", frozenset()),
    "assign_rule_segments": ("aidatasetkit.segmentation", "assign_rule_segments", frozenset()),
    "profile_segments": ("aidatasetkit.segmentation", "profile_segments", frozenset()),
    "compare_assigned_segments": ("aidatasetkit.segmentation", "compare_assigned_segments", frozenset()),
    "scale_frame": ("aidatasetkit.segmentation", "scale_frame", frozenset()),
    "percentile_ranks": ("aidatasetkit.segmentation", "percentile_ranks", frozenset()),
    "weighted_metric": ("aidatasetkit.segmentation", "weighted_metric", frozenset()),
    "composite_metric": ("aidatasetkit.segmentation", "composite_metric", frozenset()),
    "deterministic_score": ("aidatasetkit.segmentation", "deterministic_score", frozenset()),
    "prepare_scoring_inputs": ("aidatasetkit.segmentation", "prepare_scoring_inputs", frozenset()),
    "build_dashboard": ("aidatasetkit.visualization.dashboard", "build_dashboard", frozenset()),
    "export_dashboard_json": ("aidatasetkit.visualization.dashboard", "export_dashboard_json", frozenset()),
    "build_multi_dataset_context": ("aidatasetkit.evidence", "build_multi_dataset_context", frozenset()),
    "build_analytical_context": ("aidatasetkit.evidence", "build_analytical_context", frozenset()),
    "flatten_records": ("aidatasetkit.ingestion", "flatten_records", frozenset()),
    "split_multi_value": ("aidatasetkit.transform", "split_multi_value", frozenset()),
    "multi_value_frequencies": ("aidatasetkit.transform", "multi_value_frequencies", frozenset()),
    "refuse_postgresql": ("aidatasetkit.ingestion", "refuse_postgresql", frozenset()),
}


def describe(func, skip: frozenset[str]) -> list[tuple]:
    rows = []
    for name, param in inspect.signature(func).parameters.items():
        if name in {"self", *skip}:
            continue
        default = inspect.Parameter.empty if param.default is inspect.Parameter.empty else repr(param.default)
        rows.append((name, param.kind.name, default, str(param.annotation)))
    return rows


mismatches = []
for method, (module, target, skip) in sorted(DELEGATES.items()):
    facade = getattr(AIDataFacade, method)
    function = getattr(importlib.import_module(module), target)
    left, right = describe(facade, skip), describe(function, skip)
    if left != right:
        mismatches.append((method, left, right))

print("CHECKED", len(DELEGATES))
print("MISMATCHES", len(mismatches))
for method, left, right in mismatches:
    print("METHOD", method)
    print(" FACADE", left)
    print(" TARGET", right)

import pandas as pd

session = AIDataFacade.for_analytics()
try:
    session.multivariate_summary("not-a-frame", not_a_parameter=1)
    print("INVALID", "returned")
except Exception as error:
    print("INVALID", type(error).__name__, str(error).splitlines()[0][:180])
