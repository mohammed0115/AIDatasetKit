"""G2-INT-01 (W9): records with a role schema, as the image, text and audio kits write them.

Unit, contract, failure, no-mutation and determinism tests of
``aidatasetkit.interop.load_records`` on the three synthetic fixtures in
``examples/kit_records`` and on hand-written variants of them.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import aidatasetkit
from aidatasetkit.core.exceptions import (
    AlignmentError,
    FileSizeLimitError,
    InputNotFoundError,
    InteropError,
    RecordsIntegrityError,
    RecordsSchemaError,
    RowLimitError,
    UnknownRoleError,
    ValidationError,
)
from aidatasetkit.core.limits import KitLimits
from aidatasetkit.interop import (
    ROLES,
    DatasetReference,
    RecordsFrame,
    load_records,
    read_records_schema,
)

ROOT = Path(aidatasetkit.__file__).parent.parent
FIXTURES = ROOT / "examples" / "kit_records"
KITS = ("image", "text", "audio")


def _copy(kit: str, tmp_path: Path) -> Path:
    target = tmp_path / kit
    shutil.copytree(FIXTURES / kit, target)
    return target


def _edit_schema(folder: Path, change: Any) -> None:
    path = folder / "schema.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    path.write_text(json.dumps(document), encoding="utf-8")


def _rewrite_csv(folder: Path, text: str) -> None:
    """Replace the CSV and update the hash and row count, as a producer would."""
    data = text.encode("utf-8")
    (folder / "records.csv").write_bytes(data)

    def fix(document: dict[str, Any]) -> None:
        document["files"]["csv"]["sha256"] = hashlib.sha256(data).hexdigest()
        document["rows"] = text.count("\n") - 1

    _edit_schema(folder, fix)


# --------------------------------------------------------------------------- #
# The three kit fixtures
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kit", KITS)
def test_each_kit_fixture_loads_with_its_roles(kit: str) -> None:
    records = load_records(FIXTURES / kit / "records.csv")
    sidecar = json.loads((FIXTURES / kit / "schema.json").read_text(encoding="utf-8"))
    declared = {c["name"]: c["role"] for c in sidecar["columns"]}
    assert records.rows == sidecar["rows"]
    assert records.feature_columns == tuple(n for n, r in declared.items() if r == "feature")
    assert records.qa_columns == tuple(n for n, r in declared.items() if r == "qa")
    assert records.meta_columns == tuple(n for n, r in declared.items() if r == "meta")
    assert records.target == "label" and records.group_column == "group_id"
    assert records.split_column == "split"
    assert records.reference().modality == kit
    assert isinstance(records.reference(), DatasetReference)
    assert records.fingerprint == sidecar["files"]["csv"]["sha256"]


@pytest.mark.parametrize("kit", KITS)
def test_qa_meta_id_path_and_split_never_reach_the_model_inputs(kit: str) -> None:
    records = load_records(FIXTURES / kit / "records.csv")
    x = records.feature_frame()
    assert list(x.columns) == list(records.feature_columns)
    excluded = {*records.qa_columns, *records.meta_columns, records.id_column,
                records.path_column, records.split_column}
    model = records.model_frame()
    assert not excluded & set(model.columns)
    assert list(model.columns) == [*records.feature_columns, "label", "group_id"]
    assert "group_id" not in records.model_frame(include_group=False).columns
    assert all(x.dtypes == "float64")


@pytest.mark.parametrize("kit", KITS)
def test_cross_validate_arguments_make_the_folds_group_aware(kit: str) -> None:
    from aidatasetkit.validation import plan_validation

    records = load_records(FIXTURES / kit / "records.csv")
    arguments = records.cross_validate_arguments()
    assert arguments == {"target": "label", "group_column": "group_id"}
    frame = records.model_frame()
    plan = plan_validation(frame, n_splits=3, **arguments)
    assert plan.strategy.value == "group"
    groups = frame["group_id"].to_numpy()
    for fold in plan.folds:
        assert not set(groups[fold.train_positions]) & set(groups[fold.evaluation_positions])


def test_unlabelled_rows_are_left_out_and_counted() -> None:
    records = load_records(FIXTURES / "text" / "records.csv")
    assert records.target_series().isna().sum() == 2
    assert len(records.model_frame()) == records.rows - 2
    assert len(records.model_frame(labelled_only=False)) == records.rows
    assert any("2 row(s) have no target" in c for c in records.guidance.caveats)


def test_the_predefined_split_and_the_holdout() -> None:
    records = load_records(FIXTURES / "image" / "records.csv")
    parts = records.split_frames()
    assert list(parts) == ["train", "val", "test"]
    assert sum(len(p) for p in parts.values()) == records.rows
    development, holdout = records.development_and_holdout("test")
    assert len(holdout) == len(parts["test"]) and len(development) == len(parts["train"]) + len(
        parts["val"])
    assert not set(development["group_id"]) & set(holdout["group_id"])
    with pytest.raises(InteropError, match="No row has split 'final'"):
        records.development_and_holdout("final")


def test_a_group_spanning_two_splits_is_refused(tmp_path: Path) -> None:
    folder = _copy("image", tmp_path)
    lines = (folder / "records.csv").read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    split_at, group_at = header.index("split"), header.index("group_id")
    first = lines[1].split(",")
    for k in range(2, len(lines)):
        cells = lines[k].split(",")
        if cells[group_at] == first[group_at] and cells[split_at] == first[split_at]:
            cells[split_at] = "test" if first[split_at] != "test" else "train"
            lines[k] = ",".join(cells)
            break
    _rewrite_csv(folder, "\n".join(lines) + "\n")
    records = load_records(folder / "records.csv")
    assert any("more than one predefined split" in c for c in records.guidance.caveats)
    with pytest.raises(AlignmentError, match="1 group"):
        records.split_frames()


def test_text_cells_are_unescaped_and_quoted_cells_read() -> None:
    image = load_records(FIXTURES / "image" / "records.csv").frame()
    assert "-dark/img_007.png" in set(image["relpath"])
    raw = (FIXTURES / "image" / "records.csv").read_text(encoding="utf-8")
    assert "'-dark/img_007.png" in raw
    audio = load_records(FIXTURES / "audio" / "records.csv").frame()
    assert '=1+1, said "twice"' in set(audio["transcript"].dropna())
    assert audio["transcript"].isna().sum() > 0
    assert audio["snr_db"].isna().sum() > 0 and audio["snr_db"].dtype == "float64"


def test_feature_families_are_descriptor_blocks() -> None:
    records = load_records(FIXTURES / "image" / "records.csv")
    groups = records.feature_groups
    assert list(groups) == ["color", "texture", "hog"]
    assert len(groups["color"]) == 16 and all(c.startswith("feat.color.") for c in groups["color"])


def test_a_family_can_opt_out_of_the_descriptor_blocks(tmp_path: Path) -> None:
    folder = _copy("image", tmp_path)

    def opt_out(document: dict[str, Any]) -> None:
        for entry in document["feature_families"]:
            if entry["name"] == "texture":
                entry["descriptor_block"] = False

    _edit_schema(folder, opt_out)
    assert "texture" not in load_records(folder / "records.csv").feature_groups


def test_families_fall_back_to_the_feat_prefix(tmp_path: Path) -> None:
    folder = _copy("audio", tmp_path)

    def drop(document: dict[str, Any]) -> None:
        for column in document["columns"]:
            column["family"] = None
        del document["feature_families"]

    _edit_schema(folder, drop)
    assert list(load_records(folder / "records.csv").feature_groups) == ["spectral", "mfcc"]


# --------------------------------------------------------------------------- #
# Typed refusals
# --------------------------------------------------------------------------- #


def test_an_unknown_role_is_a_typed_error(tmp_path: Path) -> None:
    folder = _copy("image", tmp_path)

    def change(document: dict[str, Any]) -> None:
        document["columns"][-1]["role"] = "weight"

    _edit_schema(folder, change)
    with pytest.raises(UnknownRoleError) as caught:
        load_records(folder / "records.csv")
    assert caught.value.column == "phash" and caught.value.role == "weight"
    assert isinstance(caught.value, RecordsSchemaError) and isinstance(caught.value, ValueError)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(schema_version="2.0.0"), "major version 1 only"),
        (lambda d: d.update(schema_version="1.1"), "MAJOR.MINOR.PATCH"),
        (lambda d: d.update(schema="images"), "records schema"),
        (lambda d: d["columns"][1].update(role="id"), "Exactly one column must have role 'id'"),
        (lambda d: d["columns"][3].update(role="target"), "At most one column may have role"),
        (lambda d: d["columns"][5].update(dtype="float32"), "dtype 'float32'"),
        (lambda d: d["columns"][2].update(family="x"), "only feature columns"),
        (lambda d: d["csv"].update(delimiter=";"), "csv.delimiter"),
        (lambda d: d["feature_families"].append({"name": "ghost", "dims": 1}), "ghost"),
        (lambda d: d["feature_families"][0].update(dims=3), "declares 3 dims"),
        (lambda d: d.update(columns=[]), "non-empty list"),
        (lambda d: d["columns"].append(dict(d["columns"][6])), "more than once"),
    ],
)
def test_schema_contract_violations_are_refused(tmp_path: Path, change: Any,
                                                 message: str) -> None:
    folder = _copy("image", tmp_path)
    _edit_schema(folder, change)
    with pytest.raises(RecordsSchemaError, match=message):
        load_records(folder / "records.csv")


def test_a_changed_csv_is_refused_unless_asked(tmp_path: Path) -> None:
    folder = _copy("text", tmp_path)
    path = folder / "records.csv"
    path.write_text(path.read_text(encoding="utf-8").replace(",sport,", ",news,", 1),
                    encoding="utf-8")
    with pytest.raises(RecordsIntegrityError, match="SHA-256"):
        load_records(path)
    assert load_records(path, verify_fingerprint=False).rows == 40


def test_a_row_count_that_differs_is_refused(tmp_path: Path) -> None:
    folder = _copy("audio", tmp_path)
    lines = (folder / "records.csv").read_text(encoding="utf-8").splitlines()
    _rewrite_csv(folder, "\n".join(lines[:-1]) + "\n")
    _edit_schema(folder, lambda d: d.update(rows=30))
    folder_rows = folder / "records.csv"
    with pytest.raises(RecordsIntegrityError, match="30 rows"):
        load_records(folder_rows)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda h, rows: (h[::-1], rows), "another order"),
        (lambda h, rows: (h[:-1], rows), "missing"),
        (lambda h, rows: (h, [r[:-1] for r in rows]), "cells"),
        (lambda h, rows: (h, [[*r[:10], "abc", *r[11:]] for r in rows]), "not a float64"),
        (lambda h, rows: (h, [[*r[:10], "nan", *r[11:]] for r in rows]), "non-finite"),
        (lambda h, rows: (h, [["", *r[1:]] for r in rows]), "not nullable"),
    ],
)
def test_csv_contract_violations_are_refused(tmp_path: Path, edit: Any, message: str) -> None:
    folder = _copy("image", tmp_path)
    reader = (folder / "records.csv").read_text(encoding="utf-8").splitlines()
    header = reader[0].split(",")
    rows = [line.split(",") for line in reader[1:]]
    header, rows = edit(header, rows)
    _rewrite_csv(folder, "\n".join(",".join(r) for r in [header, *rows]) + "\n")
    with pytest.raises(RecordsSchemaError, match=message):
        load_records(folder / "records.csv")


def test_a_bool_cell_must_be_true_or_false(tmp_path: Path) -> None:
    folder = _copy("image", tmp_path)
    text = (folder / "records.csv").read_text(encoding="utf-8")
    _rewrite_csv(folder, text.replace(",false,", ",yes,", 1))
    with pytest.raises(RecordsSchemaError, match="not true/false"):
        load_records(folder / "records.csv")


def test_repeated_sample_ids_are_refused(tmp_path: Path) -> None:
    folder = _copy("audio", tmp_path)
    lines = (folder / "records.csv").read_text(encoding="utf-8").splitlines()
    second = lines[2].split(",")
    second[0] = lines[1].split(",")[0]
    lines[2] = ",".join(second)
    _rewrite_csv(folder, "\n".join(lines) + "\n")
    with pytest.raises(InteropError, match="repeat"):
        load_records(folder / "records.csv")


def test_missing_files_and_budgets(tmp_path: Path) -> None:
    with pytest.raises(InputNotFoundError):
        load_records(tmp_path / "records.csv")
    folder = _copy("image", tmp_path)
    (folder / "records.csv").unlink()
    with pytest.raises(InputNotFoundError, match="records CSV"):
        load_records(folder / "records.csv")
    with pytest.raises(FileSizeLimitError):
        load_records(FIXTURES / "image" / "records.csv", limits=KitLimits(max_source_bytes=100))
    with pytest.raises(RowLimitError):
        load_records(FIXTURES / "image" / "records.csv", limits=KitLimits(max_rows=10))


def test_a_sidecar_elsewhere_and_bad_json(tmp_path: Path) -> None:
    folder = _copy("text", tmp_path)
    moved = tmp_path / "text-schema.json"
    (folder / "schema.json").rename(moved)
    assert load_records(folder / "records.csv", moved).rows == 40
    moved.write_text("{not json", encoding="utf-8")
    with pytest.raises(RecordsSchemaError, match="not UTF-8 JSON"):
        read_records_schema(moved)


def test_records_without_target_or_split(tmp_path: Path) -> None:
    folder = _copy("audio", tmp_path)

    def demote(document: dict[str, Any]) -> None:
        for column in document["columns"]:
            if column["role"] in ("target", "split", "group"):
                column["role"] = "meta"

    _edit_schema(folder, demote)
    records = load_records(folder / "records.csv")
    assert records.target is None and records.group_column is None
    with pytest.raises(InteropError, match="no 'target' column"):
        records.model_frame()
    with pytest.raises(InteropError, match="no 'split' column"):
        records.split_frames()
    assert any("No group column" in c for c in records.guidance.caveats)
    assert records.to_dict()["cross_validate_arguments"] is None


# --------------------------------------------------------------------------- #
# Contract, no mutation, determinism
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kit", KITS)
def test_to_dict_is_json_safe_and_carries_guidance(kit: str) -> None:
    records = load_records(FIXTURES / kit / "records.csv")
    payload = json.loads(json.dumps(records.to_dict(), allow_nan=False))
    assert payload["schema"] == "aidatasetkit.interop.records/1"
    assert set(payload["roles"]) == set(ROLES)
    assert payload["guidance"]["summary"].startswith(f"Loaded {records.rows} rows")
    assert payload["guidance"]["next_steps"]
    schema = read_records_schema(FIXTURES / kit / "schema.json")
    document = json.loads(json.dumps(schema.to_dict(), allow_nan=False))
    assert document["schema"] == "aidatasetkit.interop.records_schema/1"
    assert document["guidance"]["summary"]


def test_accessors_return_copies() -> None:
    records = load_records(FIXTURES / "image" / "records.csv")
    before = records.frame()
    for accessor in (records.frame, records.feature_frame, records.model_frame,
                     records.target_series, records.group_series, records.split_series):
        value = accessor()
        if isinstance(value, pd.DataFrame):
            value.iloc[:, 0] = np.nan
        else:
            value.iloc[:] = None
    pd.testing.assert_frame_equal(records.frame(), before)


def test_loading_is_deterministic_and_leaves_the_files_alone() -> None:
    before = {p: p.read_bytes() for p in FIXTURES.rglob("*") if p.is_file()}
    first, second = (load_records(FIXTURES / "image" / "records.csv") for _ in range(2))
    pd.testing.assert_frame_equal(first.frame(), second.frame())
    assert first.to_dict() == second.to_dict()
    assert {p: p.read_bytes() for p in before} == before


def test_the_fixtures_are_what_the_script_writes(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location("make_fixtures",
                                                  FIXTURES / "make_fixtures.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "HERE", tmp_path)
    module.main()
    for kit in KITS:
        for name in ("records.csv", "schema.json"):
            assert (tmp_path / kit / name).read_bytes() == (FIXTURES / kit / name).read_bytes()


def test_records_frame_is_frozen() -> None:
    records = load_records(FIXTURES / "text" / "records.csv")
    with pytest.raises(AttributeError):
        records.source = "other.csv"  # type: ignore[misc]
    assert isinstance(records, RecordsFrame)
    with pytest.raises(UnknownRoleError):
        records.schema.columns_with_role("weight")
    assert issubclass(InteropError, ValidationError)
