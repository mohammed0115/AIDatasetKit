"""R4-B: structural typing in evidence/visualization, ARCH-011, ARCH-007, NEW-R3A-001.

Each test compares the library with an oracle computed independently of the code
under test: a count of distinct key texts, an AST scan of the import statements,
a fresh interpreter's ``sys.modules``, ``pandas.crosstab``, or the same page
rendered from clean names. Data is synthetic.
"""

from __future__ import annotations

import ast
import csv
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import aidatasetkit
from aidatasetkit.core.exceptions import EvidenceError, SerializationError
from aidatasetkit.evidence import (
    AuditBuilder,
    build_analytical_context,
    canonical,
    canonical_json,
    render_report,
)
from aidatasetkit.evidence.context_builder import scrub_evidence
from aidatasetkit.visualization import (
    ChartSpec,
    ChartType,
    VisualizationReason,
    VisualizationService,
)

PACKAGE_ROOT = Path(aidatasetkit.__file__).resolve().parent
REPOSITORY_ROOT = PACKAGE_ROOT.parent


def _spec(chart_type: ChartType, *columns: object) -> ChartSpec:
    return ChartSpec(
        chart_type=chart_type,
        columns=tuple(columns),
        title="test",
        reason=VisualizationReason(code="test", message="test"),
    )


# --------------------------------------------------------------------------- #
# ARCH-011: keys whose text collides are refused, never silently merged
# --------------------------------------------------------------------------- #


def _collides(mapping: dict) -> bool:
    """Oracle: two keys of one mapping share a JSON (text) key."""
    return len({str(key) for key in mapping}) < len(mapping)


MAPPINGS = [
    {1: "a", "1": "b"},
    {"1": "b", 1: "a"},
    {True: "t", "True": "s"},
    {1.5: "x", "1.5": "y"},
    {None: 1, "None": 2},
    {1: "a", 2: "b", "3": "c"},
    {"a": 1, "b": 2},
    {0: "zero", "zero": 0},
]


@pytest.mark.parametrize("mapping", MAPPINGS, ids=repr)
def test_arch011_canonical_refuses_exactly_the_colliding_mappings(mapping):
    if _collides(mapping):
        with pytest.raises(SerializationError, match="two keys"):
            canonical(mapping)
        with pytest.raises(SerializationError):
            canonical_json({"outer": [mapping]})
    else:
        out = canonical(mapping)
        assert len(out) == len(mapping)  # nothing dropped
        assert json.loads(canonical_json(mapping)) == out


def test_arch011_nested_collision_names_its_path():
    with pytest.raises(SerializationError, match=r"\$\.section"):
        canonical({"section": {1: "a", "1": "b"}})


def test_arch011_serialization_error_is_a_library_error():
    assert issubclass(SerializationError, EvidenceError)


@pytest.mark.parametrize("redact", [True, False])
def test_arch011_context_builder_refuses_a_collision(redact):
    """The probe in the audit: ``{1: 'a', '1': 'b'}`` became ``{'1': 'b'}``."""
    with pytest.raises(SerializationError):
        build_analytical_context(statistics={1: "a", "1": "b"}, redact_values=redact)
    with pytest.raises(SerializationError):
        build_analytical_context(
            statistics={"nested": {"x": {2: 1, "2": 2}}}, redact_values=redact
        )


@pytest.mark.parametrize("redact", [True, False])
def test_arch011_context_builder_keeps_distinct_keys(redact):
    context = build_analytical_context(
        statistics={1: "a", "2": "b", "n": 3}, redact_values=redact
    )
    payload = context.sections["statistics"].payload
    assert {"1", "2", "n"} <= {str(key) for key in payload}
    assert len(payload) >= 3


def test_arch011_scrub_evidence_refuses_a_collision():
    with pytest.raises(SerializationError):
        scrub_evidence({1: "a", "1": "b"}, {})
    scrubbed, count = scrub_evidence({1: "a", "2": "b"}, {})
    assert scrubbed == {"1": "a", "2": "b"} and count == 0


# --------------------------------------------------------------------------- #
# ARCH-007: the fingerprint lives below transform/trends
# --------------------------------------------------------------------------- #


def _evidence_imports(package: str) -> list[str]:
    """Oracle: every import statement under ``package`` that names evidence."""
    found = []
    for path in sorted((PACKAGE_ROOT / package).rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "aidatasetkit.evidence"
            ):
                found.append(f"{path.name}:{node.lineno}")
            elif isinstance(node, ast.Import):
                found.extend(
                    f"{path.name}:{node.lineno}"
                    for alias in node.names
                    if alias.name.startswith("aidatasetkit.evidence")
                )
    return found


@pytest.mark.parametrize("package", ["transform", "trends"])
def test_arch007_lower_layers_do_not_import_evidence(package):
    assert _evidence_imports(package) == []


def _loaded_after(statement: str) -> list[str]:
    script = textwrap.dedent(
        f"""
        import sys
        {statement}
        print(sorted(name for name in sys.modules if name.startswith("aidatasetkit.")))
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=str(REPOSITORY_ROOT),
        timeout=180,
        check=True,
    )
    return json.loads(completed.stdout.strip().replace("'", '"'))


def test_arch007_core_fingerprint_loads_only_core():
    loaded = _loaded_after("import aidatasetkit.core.fingerprint")
    packages = {name.split(".")[1] for name in loaded}
    assert packages == {"core"}, loaded
    assert "aidatasetkit.core.serialization" in loaded


@pytest.mark.parametrize("package", ["transform", "trends"])
def test_arch007_importing_a_lower_layer_does_not_load_evidence(package):
    loaded = _loaded_after(f"import aidatasetkit.{package}")
    assert not [name for name in loaded if name.startswith("aidatasetkit.evidence")]


def test_arch007_old_paths_are_the_same_objects():
    import aidatasetkit.core.fingerprint as core_fingerprint
    import aidatasetkit.core.serialization as core_serialization
    import aidatasetkit.evidence.fingerprint as evidence_fingerprint
    import aidatasetkit.evidence.serialization as evidence_serialization
    from aidatasetkit import evidence

    assert evidence_fingerprint is core_fingerprint
    assert evidence.fingerprint is core_fingerprint
    for name in ("canonical", "canonical_json", "label_token", "text_key", "type_name"):
        assert getattr(evidence_serialization, name) is getattr(core_serialization, name)
    assert evidence.dataset_fingerprint is core_fingerprint.dataset_fingerprint


def test_arch007_chunk_size_set_through_the_old_name_reaches_the_implementation():
    import aidatasetkit.core.fingerprint as core_fingerprint
    import aidatasetkit.evidence.fingerprint as evidence_fingerprint

    original = core_fingerprint._CHUNK_ROWS
    try:
        evidence_fingerprint._CHUNK_ROWS = 3
        assert core_fingerprint._CHUNK_ROWS == 3
    finally:
        evidence_fingerprint._CHUNK_ROWS = original


# --------------------------------------------------------------------------- #
# NEW-R3A-001: no raw control or bidi-override character in report.html
# --------------------------------------------------------------------------- #

EVIL = "\x1b[31mred\x1b]0;title\x07\nx\t\x9b\x7f‮evil⁦i⁩"
SAFE = "clean_name_of_some_length"
UNSAFE = {*range(0x00, 0x20), 0x7F, *range(0x80, 0xA0), *range(0x202A, 0x202F), *range(0x2066, 0x206A)}


def _build(frame: pd.DataFrame):
    from aidatasetkit.profiling import DataProfiler

    return AuditBuilder(dataset_name="synthetic.csv").build(
        frame, profile=DataProfiler().profile(frame), created_at="2025-01-01T00:00:00Z"
    )


def _artifact(column: str) -> dict:
    frame = pd.DataFrame(
        {column: np.arange(40) % 7, "b": [f"v{i % 5}" for i in range(40)], "y": [0, 1] * 20}
    )
    return _build(frame).to_dict()


def test_new_r3a_001_report_has_no_raw_controls():
    evil = _artifact(EVIL)
    page = render_report(evil)
    raw = [hex(ord(ch)) for ch in page if ord(ch) in UNSAFE and ch != "\n"]
    assert raw == []
    # Oracle: the page's own newlines are exactly those of the same artifact
    # rendered from a clean name -- none came from the data.
    clean_page = render_report(_artifact(SAFE))
    assert page.count("\n") == clean_page.count("\n")
    assert "\\x1b[31mred" in page and "\\u202eevil" in page and "\\x0ax" in page


def test_new_r3a_001_artifact_json_keeps_the_real_name():
    evil = _artifact(EVIL)
    names = [column["name"]["name"] for column in evil["columns"]]
    assert EVIL in names
    assert json.loads(canonical_json(evil))["columns"][0]["name"]["name"] == EVIL


def test_new_r3a_001_right_to_left_text_is_left_alone():
    name = "الخرطوم ‏"  # Arabic and an RLM mark
    assert "الخرطوم ‏" in render_report(_artifact(name))


def test_new_r3a_001_matches_the_cli_terminal_filter():
    import importlib

    from aidatasetkit.evidence import report

    cli_main = importlib.import_module("aidatasetkit.cli.main")

    assert report._UNSAFE_TEXT == cli_main._UNSAFE_TERMINAL == frozenset(UNSAFE)
    for ch in map(chr, sorted(UNSAFE)):
        assert report._visible_controls(ch) == cli_main._terminal_safe(ch)


def test_new_r3a_001_cli_written_report_has_no_raw_esc(tmp_path):
    from aidatasetkit.cli.main import main

    source = tmp_path / "evil.csv"
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["\x1b[31mred", "b", "y"])
        for i in range(30):
            writer.writerow([i % 4, f"v{i % 3}", i % 2])
    out = tmp_path / "out"
    main(["audit", str(source), "--target", "y", "--output", str(out)])
    pages = sorted(out.rglob("report.html"))
    assert pages
    page = pages[0].read_bytes()
    assert b"\x1b" not in page
    assert b"\\x1b[31mred" in page


# --------------------------------------------------------------------------- #
# Behaviour of the code retyped for mypy batch B5
# --------------------------------------------------------------------------- #


def test_b5_ingestion_evidence_matches_the_metadata_record():
    from aidatasetkit.evidence.types import IngestionEvidence
    from aidatasetkit.ingestion import load_table

    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    loaded = load_table(frame)
    recorded = AuditBuilder._ingestion_evidence(loaded.metadata, loaded.frame)
    as_dict = loaded.metadata.to_dict()
    oracle = IngestionEvidence(
        **{k: tuple(v) if k == "warnings" else v for k, v in as_dict.items()}
    )
    assert recorded == oracle
    assert recorded is not None and recorded.to_dict() == as_dict


def test_b5_redacted_details_keep_shape_and_hide_values():
    builder = AuditBuilder(dataset_name="d")
    detail = {"values": ["alice", ("bob", 3)], "inner": {"who": "carol"}}
    redacted, removed = builder._redact_detail(detail)
    assert isinstance(redacted["values"], list) and isinstance(redacted["values"][1], list)
    assert {"alice", "bob", "carol"} <= {raw for raw, _ in removed}
    assert "alice" not in json.dumps(redacted) and "carol" not in json.dumps(redacted)
    assert all(digest.startswith("sha256:") for _, digest in removed)


def test_b5_grouped_bar_counts_match_crosstab():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame(
        {"seg": rng.choice(["a", "b", "c"], 300), "cls": rng.choice([0, 1, 2], 300)}
    )
    service = VisualizationService()
    context = service.context(frame, target="cls")
    prepared = service.prepare(frame, _spec(ChartType.GROUPED_BAR, "seg", "cls"), context=context)
    table = pd.crosstab(frame["seg"].astype(str), frame["cls"].astype(str))
    for label, row in zip(prepared.data["labels"], prepared.data["counts"], strict=True):
        expected = [int(table.loc[label, cls]) for cls in prepared.data["class_labels"]]
        assert row == expected


def test_b5_grouped_box_groups_match_a_boolean_mask():
    frame = pd.DataFrame(
        {"value": np.arange(90, dtype="float64"), "grp": ["p", "q", "r"] * 30}
    )
    service = VisualizationService()
    context = service.context(frame)
    prepared = service.prepare(frame, _spec(ChartType.GROUPED_BOX, "value", "grp"), context=context)
    for label, values in zip(prepared.data["labels"], prepared.data["groups"], strict=True):
        expected = frame.loc[frame["grp"] == label, "value"].to_numpy()
        np.testing.assert_array_equal(np.sort(values), np.sort(expected))


def test_b5_line_and_time_series_are_real_methods():
    from aidatasetkit.visualization.preparation import _HANDLERS, ChartPreparer

    assert "_prepare_line" in vars(ChartPreparer)
    assert "_prepare_time_series" in vars(ChartPreparer)
    assert _HANDLERS[ChartType.LINE] is ChartPreparer._prepare_line
    frame = pd.DataFrame(
        {"t": pd.date_range("2024-01-01", periods=5, freq="D"), "x": [3.0, 1, 2, 5, 4], "y": [1.0, 2, 3, 4, 5]}
    )
    service = VisualizationService()
    line = service.prepare(frame, _spec(ChartType.LINE, "x", "y"))
    assert line.data["x"] == [1.0, 2.0, 3.0, 4.0, 5.0]
    series = service.prepare(frame, _spec(ChartType.TIME_SERIES, "t", "y"))
    assert series.data["y"] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_b5_datetime_endpoint_checks_still_refuse():
    frame = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=6, freq="h")})
    artifact = _build(frame)
    payload = artifact.to_dict()
    column = next(c for c in payload["columns"] if c.get("datetime"))
    from aidatasetkit.evidence.types import _validate_datetime_evidence

    _validate_datetime_evidence(column["datetime"])  # the real record is accepted
    swapped = dict(column["datetime"])
    swapped["minimum"], swapped["maximum"] = swapped["maximum"], swapped["minimum"]
    with pytest.raises(EvidenceError, match="later than maximum"):
        _validate_datetime_evidence(swapped)
    spacing = dict(column["datetime"])
    spacing["minimum_spacing"] = pd.Timedelta(hours=2).isoformat()
    spacing["maximum_spacing"] = pd.Timedelta(hours=1).isoformat()
    with pytest.raises(EvidenceError, match="minimum_spacing exceeds maximum_spacing"):
        _validate_datetime_evidence(spacing)
