"""P13: every public name the API guide promises is importable where it says."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDE = (ROOT / "docs" / "api-guide.md").read_text(encoding="utf-8")

PROMISED = {
    "aidatasetkit": ["AIDataFacade", "KitConfig"],
    "aidatasetkit.ingestion": ["load_table", "IngestionLimits", "flatten_records"],
    "aidatasetkit.contracts": [
        "SchemaContract", "check_schema_contract", "load_schema_contract",
        "RelationshipContract", "validate_relationship", "discover_relationships",
        "DiscoveryLimits",
    ],
    "aidatasetkit.profiling": ["DataProfiler", "DataQualityInspector", "profile_delimited_chunks"],
    "aidatasetkit.transform": [
        "apply_transform", "TransformPipeline", "split_multi_value", "multi_value_frequencies",
        "apply_validated_join", "cross_dataset_aggregate", "TransformLimits",
        "MultiValueLimits", "MultiValuePolicy",
    ],
    "aidatasetkit.statistics": [
        "StatisticsEngine", "correlation", "ttest_independent", "mann_whitney_u",
        "categorical_association", "multivariate_summary", "build_eda_report",
    ],
    "aidatasetkit.trends": [
        "aggregate_by_period", "period_over_period", "detect_trend", "seasonality_indicators",
        "compare_segments", "financial_trend", "forecast", "backtest_forecast",
        "cross_dataset_compare", "TemporalLimits",
    ],
    "aidatasetkit.segmentation": [
        "assign_categorical_segments", "assign_numeric_bins", "assign_rule_segments",
        "profile_segments", "percentile_ranks", "prepare_scoring_inputs", "deterministic_score",
    ],
    "aidatasetkit.evidence": [
        "AuditBuilder", "render_report", "build_analytical_context", "result_payload",
        "build_multi_dataset_context", "validate_analytical_context", "ContextLimits",
        "MultiDatasetLimits", "ARTIFACT_SCHEMA_VERSION", "CONTEXT_SCHEMA_VERSION",
    ],
    "aidatasetkit.visualization": ["VisualizationService", "VisualizationConfig"],
    "aidatasetkit.visualization.exports": ["export_csv", "export_excel", "export_pdf_report"],
    "aidatasetkit.visualization.dashboard": [
        "build_dashboard", "export_dashboard_json", "DashboardLimits", "DASHBOARD_SCHEMA_VERSION",
    ],
    "aidatasetkit.core.exceptions": [
        "AIDatasetKitError", "ValidationError", "LibraryResourceLimitError", "IngestionError",
        "SchemaError", "MissingDependencyError", "EvidenceError", "RowLimitError",
        "TransformResourceLimitError", "ContextResourceLimitError",
    ],
}


@pytest.mark.parametrize(("module", "names"), sorted(PROMISED.items()))
def test_promised_names_exist(module: str, names: list[str]) -> None:
    loaded = importlib.import_module(module)
    missing = [name for name in names if not hasattr(loaded, name)]
    assert not missing, f"{module} lacks {missing}"


def test_every_promised_name_is_in_the_guide() -> None:
    for names in PROMISED.values():
        for name in names:
            assert name in GUIDE, name


def test_schema_versions_in_the_guide_match_the_code() -> None:
    from aidatasetkit.evidence import ARTIFACT_SCHEMA_VERSION, CONTEXT_SCHEMA_VERSION
    from aidatasetkit.visualization.dashboard import DASHBOARD_SCHEMA_VERSION

    rows = dict(re.findall(r"\| ([A-Z][^|]+?) \| (\d+\.\d+) \|", GUIDE))
    assert rows["Audit artifact (`audit.json`)"] == ARTIFACT_SCHEMA_VERSION
    assert rows["Analytical context"] == CONTEXT_SCHEMA_VERSION
    assert rows["Dashboard JSON"] == DASHBOARD_SCHEMA_VERSION


def test_readme_points_to_the_guide_and_current_schema() -> None:
    from aidatasetkit.evidence import ARTIFACT_SCHEMA_VERSION

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/api-guide.md" in readme
    assert f"currently `{ARTIFACT_SCHEMA_VERSION}`" in readme
