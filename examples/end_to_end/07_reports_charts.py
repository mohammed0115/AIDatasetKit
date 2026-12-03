"""An HTML audit report, a chart specification and a dashboard export."""

import json
import tempfile
from pathlib import Path

from _data import orders

from aidatasetkit.evidence import AuditBuilder, render_report
from aidatasetkit.profiling import DataProfiler, DataQualityInspector
from aidatasetkit.trends import financial_trend
from aidatasetkit.visualization import VisualizationService
from aidatasetkit.visualization.dashboard import (
    build_dashboard,
    export_dashboard_json,
    panel_from_financial,
)

frame = orders()
profile = DataProfiler().profile(frame)
quality = DataQualityInspector().inspect(frame, profile=profile)
artifact = AuditBuilder(dataset_name="orders").build(frame, profile=profile, quality=quality)
html = render_report(artifact.to_dict())
print("report bytes", len(html), "verdict", artifact.verdict.value)

chart = VisualizationService().time_series(frame, "ordered_at", "revenue")
print("chart", chart.chart_type.value, sorted(chart.describe()["spec"])[:3])

fin = financial_trend(frame, time_column="ordered_at", frequency="month",
                      revenue_column="revenue", cost_column="cost", currency_column="currency")
dashboard = build_dashboard("Revenue", [panel_from_financial(fin, panel_id="fin", title="Margin")])
with tempfile.TemporaryDirectory() as folder:
    result = export_dashboard_json(dashboard, Path(folder) / "dashboard.json")
    doc = json.loads(Path(result.path).read_text(encoding="utf-8"))
print("dashboard panels", len(doc["panels"]), result.assumptions[0][:20])
assert doc["panels"][0]["units"]["revenue"] == "SAR"
