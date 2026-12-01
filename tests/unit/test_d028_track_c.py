"""Focused acceptance for D-028 Track C (G8 residuals)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from aidatasetkit.visualization.exports import (
    export_csv,
    export_excel,
    export_pdf_report,
    write_markdown_report,
)
from aidatasetkit.visualization.service import VisualizationService
from aidatasetkit.visualization.types import ChartType


def test_g8_line_and_time_series_prepare() -> None:
    frame = pd.DataFrame(
        {
            "x": [1, 2, 3, 4],
            "y": [10.0, 12.0, 11.0, 15.0],
            "ts": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
            ),
        }
    )
    service = VisualizationService()
    line = service.line(frame, "x", "y")
    assert line.spec.chart_type is ChartType.LINE
    assert line.data["y"] == [10.0, 12.0, 11.0, 15.0]
    series = service.time_series(frame, "ts", "y")
    assert series.spec.chart_type is ChartType.TIME_SERIES
    assert series.data["analytical_source"] == "observed_frame_values"


def test_g8_save_and_exports(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    frame = pd.DataFrame({"x": [1, 2, 3], "y": [3.0, 2.0, 5.0], "branch": ["N", "S", "N"]})
    service = VisualizationService()
    image = tmp_path / "line.png"
    service.save_chart(
        frame,
        service.line(frame, "x", "y").spec,
        str(image),
    )
    assert image.exists() and image.stat().st_size > 0

    csv_path = tmp_path / "out.csv"
    assert export_csv(frame, csv_path).status == "ok"
    assert csv_path.exists()

    md_path = tmp_path / "report.md"
    report = write_markdown_report(
        md_path,
        title="Branch report",
        sections=[("Summary", "Observed facts only.")],
        chart_paths=[str(image)],
    )
    assert report.status == "ok"
    text = md_path.read_text(encoding="utf-8")
    assert str(image) in text

    pdf_path = tmp_path / "report.pdf"
    pdf = export_pdf_report(
        pdf_path, title="Branch PDF", body_lines=["Observed spend by branch."]
    )
    assert pdf.status == "ok"
    assert pdf_path.exists()

    openpyxl = pytest.importorskip("openpyxl")
    assert openpyxl is not None
    xlsx_path = tmp_path / "out.xlsx"
    assert export_excel(frame, xlsx_path).status == "ok"
