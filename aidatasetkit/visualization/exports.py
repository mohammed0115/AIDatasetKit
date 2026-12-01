"""Table and report export helpers (G8-13/15/16/17/18)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from aidatasetkit.core.exceptions import MissingDependencyError, ValidationError

__all__ = [
    "ExportResult",
    "export_csv",
    "export_excel",
    "export_pdf_report",
    "write_markdown_report",
]


@dataclass(frozen=True, slots=True)
class ExportResult:
    kind: str
    status: str
    path: str
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "status": self.status,
            "path": self.path,
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
        }


def export_csv(frame: pd.DataFrame, path: str | Path) -> ExportResult:
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("export_csv requires a DataFrame.")
    target = Path(path)
    frame.to_csv(target, index=False)
    return ExportResult(
        kind="csv_export",
        status="ok",
        path=str(target),
        assumptions=("CSV encodes the current frame values only.",),
        limitations=(),
    )


def export_excel(frame: pd.DataFrame, path: str | Path) -> ExportResult:
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("export_excel requires a DataFrame.")
    try:
        import openpyxl  # noqa: F401
    except ImportError as error:
        raise MissingDependencyError(
            "Excel export requires optional dependency openpyxl "
            "(install aidatasetkit[excel])."
        ) from error
    target = Path(path)
    frame.to_excel(target, index=False)
    return ExportResult(
        kind="excel_export",
        status="ok",
        path=str(target),
        assumptions=("Excel export uses openpyxl when installed.",),
        limitations=(),
    )


def write_markdown_report(
    path: str | Path,
    *,
    title: str,
    sections: Sequence[tuple[str, str]],
    chart_paths: Sequence[str] = (),
) -> ExportResult:
    """G8-13/G8-18: markdown report with optional chart path references."""
    target = Path(path)
    lines = [f"# {title}", ""]
    for heading, body in sections:
        lines.extend([f"## {heading}", "", body, ""])
    if chart_paths:
        lines.extend(["## Charts", ""])
        for chart_path in chart_paths:
            lines.append(f"![chart]({chart_path})")
            lines.append("")
            lines.append(f"Referenced chart path: `{chart_path}`")
            lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")
    return ExportResult(
        kind="markdown_report",
        status="ok",
        path=str(target),
        assumptions=("Charts are referenced by path; no SaaS frontend is generated.",),
        limitations=(),
    )


def export_pdf_report(
    path: str | Path,
    *,
    title: str,
    body_lines: Sequence[str],
) -> ExportResult:
    """G8-17: PDF via matplotlib PdfPages when viz extra is installed."""
    try:
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.figure import Figure
    except ImportError as error:
        raise MissingDependencyError(
            "PDF export requires optional dependency matplotlib "
            "(install aidatasetkit[viz])."
        ) from error

    target = Path(path)
    figure = Figure(figsize=(8.5, 11.0))
    axes = figure.add_subplot(111)
    axes.axis("off")
    text = title + "\n\n" + "\n".join(body_lines)
    axes.text(0.05, 0.95, text, va="top", ha="left", wrap=True, fontsize=10)
    with PdfPages(target) as pdf:
        pdf.savefig(figure)
    return ExportResult(
        kind="pdf_export",
        status="ok",
        path=str(target),
        assumptions=("PDF text pages are generated from provided lines only.",),
        limitations=("This is a simple text PDF, not a layout engine.",),
    )
