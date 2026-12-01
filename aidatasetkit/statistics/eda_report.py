"""Human-readable EDA report builder (G4-13)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aidatasetkit.core.types import DatasetProfile, QualityReport
from aidatasetkit.statistics.multivariate import MultivariateSummary

__all__ = ["EdaReport", "build_eda_report"]


@dataclass(frozen=True, slots=True)
class EdaReport:
    kind: str
    title: str
    markdown: str
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "title": self.title,
            "markdown": self.markdown,
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
        }


def build_eda_report(
    profile: DatasetProfile,
    *,
    quality: QualityReport | None = None,
    multivariate: MultivariateSummary | None = None,
    title: str = "Exploratory data analysis",
) -> EdaReport:
    lines = [f"# {title}", "", "## Dataset", ""]
    lines.append(f"- Rows: {profile.row_count}")
    lines.append(f"- Columns: {profile.column_count}")
    lines.append(f"- Duplicate rows: {profile.duplicate_row_count}")
    lines.append(f"- Total missing cells: {profile.total_missing_count}")
    lines.extend(["", "## Columns", ""])
    for column in profile.column_profiles:
        lines.append(
            f"- `{column.name}` ({column.detected_kind.value}): "
            f"missing={column.missing_count}, unique={column.unique_count}"
        )
        if column.numeric is not None:
            numeric = column.numeric
            lines.append(
                f"  - numeric: mean={numeric.mean}, std={numeric.std}, "
                f"skew={numeric.skewness}, kurtosis={numeric.kurtosis}, "
                f"zeros={numeric.zero_count}, negatives={numeric.negative_count}"
            )
        if column.text is not None:
            text = column.text
            lines.append(
                f"  - text lengths: min={text.min_length}, max={text.max_length}, "
                f"mean={text.mean_length}, empty_strings={text.empty_string_count}"
            )
    if quality is not None:
        lines.extend(["", "## Quality findings", ""])
        if not quality.issues:
            lines.append("- None")
        for issue in quality.issues:
            lines.append(
                f"- `{issue.code}` [{issue.severity.value}] "
                f"column={issue.column!r} affected_rows={issue.affected_row_count}: "
                f"{issue.message}"
            )
    if multivariate is not None:
        lines.extend(["", "## Multivariate summary", ""])
        lines.append(f"- Status: {multivariate.status}")
        lines.append(f"- Method: {multivariate.correlation_method}")
        lines.append(f"- Columns: {', '.join(multivariate.columns)}")
    assumptions = (
        "Observed profile facts are descriptive, not causal.",
        "Quality findings require analyst review unless severity=error certainty applies.",
    )
    limitations = (
        "This report is text/markdown only; it is not an interactive dashboard.",
    )
    return EdaReport(
        kind="eda_report",
        title=title,
        markdown="\n".join(lines) + "\n",
        assumptions=assumptions,
        limitations=limitations,
    )
