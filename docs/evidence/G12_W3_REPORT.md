# G12-W3 Report — Visualization and Command-Centre Exports

```text
DIRECTIVE              = CTO-033 §11 / CTO-034 §6
WAVE                   = G12-W3
STARTING_SHA           = df0d43731989054fcbd3baa23d12fdb1caa1590d
CANDIDATE_BRANCH       = g12-functional-closure
CAPABILITY_IDS         = G12-09
STATUS                 = IMPLEMENTED_UNCERTIFIED
GATE                   = PASS (internal acceptance)
```

## Gap and resolution

Matrix gap: "No line/time-series, no chart export, no dashboard format". G8 already provides line and time-series preparation (`VisualizationService.line`, `.time_series`), chart rendering/saving (`save_chart`) and table/report exports (CSV, Excel, Markdown, PDF). The remaining gap is the **dashboard format**.

New `aidatasetkit/visualization/dashboard.py` (dashboard schema `1.0`, separate from audit 1.6 / context 1.0 / run-record 1.0):

| Element | Behaviour |
|---|---|
| Panels | `line`, `bar`, `table`, `kpi`; built by `panel_from_temporal`, `panel_from_financial`, `panel_from_comparison`, `panel_from_frequencies`. |
| No recomputation | Panels copy the declared columns of an existing result (`TemporalResult`, `FinancialTrendResult`, `SegmentComparisonResult`, `MultiValueFrequencies`); a test checks panel cells equal the source table cell by cell. |
| Labels and units | Every value column has a unit (`SAR`, `ratio`, `count`, `share`); units for undeclared columns refused. |
| Missing values | `NaN`/`NA`/`NaT` → `null`; non-finite numbers refused. |
| Stable ordering | Rows in result order; panels in given order; JSON keys sorted; digest stable across runs (tested). |
| Privacy-safe default | Only declared columns exported (test: an e-mail column never appears). |
| Bounded output | `max_panels`, `max_points_per_panel`, `max_bytes` enforced before writing. |
| Export integrity | `export_dashboard_json` writes UTF-8 JSON; result records `sha256` of the bytes (tested). |
| Provenance | Each panel carries `source` (operation, output fingerprint, frequency/policy) and notes (limitations, incomplete / zero-revenue periods). |

Facade delegates: `build_dashboard`, `export_dashboard_json`. No front end, no server, no SaaS. Visualization imports no evidence/trends module (duck-typed results), so the architecture layering is unchanged.

## Tests — `tests/unit/test_g12_w3_dashboard.py` (5)

Financial panel Jan 140/70/70/0.5, Feb gap all `null`, Mar ratio 0.5; region series and fingerprint; north 85 vs south 20; product rows p1 3, p2 2, p3 1; Arabic titles round-trip; budget, uniqueness, non-finite, non-numeric, unit and kind refusals; facade delegates.

## Gates

Scientific correctness PASS (values identical to source results) · Security PASS (JSON only, `allow_nan=False`) · Privacy PASS · Performance PASS (bounded) · Compatibility PASS (stdlib JSON; no new dependency) · Architecture PASS · Typing PASS.

## Limitations

- Structured export only; drawing is left to the consumer or to G8 renderers.
- Panels support one series column; multi-key series must be pre-combined.
