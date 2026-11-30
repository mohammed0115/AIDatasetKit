"""CLI integration for ``--contract`` on CSV and Excel."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from aidatasetkit.cli.main import EXIT_CODES, main


def _write_contract(path: Path, **overrides) -> Path:
    payload = {
        "required_columns": ["sku", "price"],
        "optional_columns": ["notes"],
        "types": {"sku": "text", "price": "number", "notes": "text"},
        "key": ["sku"],
        "extra_columns": "refuse",
        "max_example_rows": 5,
    }
    payload.update(overrides)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_cli_csv_contract_pass(tmp_path: Path):
    csv_path = tmp_path / "ok.csv"
    pd.DataFrame(
        {"sku": ["A", "B"], "price": [1.0, 2.0], "notes": ["x", "y"]}
    ).to_csv(csv_path, index=False)
    contract = _write_contract(tmp_path / "contract.json")
    code = main(
        [
            "audit",
            str(csv_path),
            "--contract",
            str(contract),
            "--output",
            str(tmp_path / "out"),
            "--fail-on",
            "error",
        ]
    )
    assert code == EXIT_CODES["ok"]
    artifact = json.loads(_read_audit(tmp_path / "out"))
    assert artifact["schema_contract"]["verdict"] == "ready"
    assert artifact["schema_version"] == "1.6"


def test_cli_csv_contract_blocks_on_duplicate_key(tmp_path: Path):
    csv_path = tmp_path / "dup.csv"
    pd.DataFrame(
        {"sku": ["A", "A"], "price": [1.0, 2.0]}
    ).to_csv(csv_path, index=False)
    contract = _write_contract(tmp_path / "contract.json")
    code = main(
        [
            "audit",
            str(csv_path),
            "--contract",
            str(contract),
            "--output",
            str(tmp_path / "out"),
            "--fail-on",
            "error",
        ]
    )
    assert code == EXIT_CODES["blocked"]
    artifact = json.loads(_read_audit(tmp_path / "out"))
    codes = [item["code"] for item in artifact["schema_contract"]["violations"]]
    assert "duplicate_key" in codes


def test_cli_excel_contract(tmp_path: Path):
    pytest.importorskip("openpyxl")
    xlsx = tmp_path / "table.xlsx"
    pd.DataFrame(
        {"sku": ["A", "B"], "price": [1.0, 2.0]}
    ).to_excel(xlsx, index=False)
    contract = _write_contract(tmp_path / "contract.json")
    code = main(
        [
            "audit",
            str(xlsx),
            "--contract",
            str(contract),
            "--output",
            str(tmp_path / "out"),
            "--fail-on",
            "error",
        ]
    )
    assert code == EXIT_CODES["ok"]
    artifact = json.loads(_read_audit(tmp_path / "out"))
    assert artifact["schema_contract"]["checked_row_count"] == 2


def test_cli_bad_contract_file_exits_usage(tmp_path: Path):
    csv_path = tmp_path / "ok.csv"
    pd.DataFrame({"sku": ["A"], "price": [1.0]}).to_csv(csv_path, index=False)
    code = main(
        [
            "audit",
            str(csv_path),
            "--contract",
            str(tmp_path / "missing.json"),
            "--output",
            str(tmp_path / "out"),
        ]
    )
    assert code == EXIT_CODES["usage"]


def _read_audit(output: Path) -> str:
    from aidatasetkit.evidence import read_current

    run = read_current(output)
    return run.text("audit.json")
