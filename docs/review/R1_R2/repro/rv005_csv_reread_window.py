"""RV-005. Delimited loading validates one open of the file, then pandas
reads the path again. A change between those reads is parsed before the
identity check refuses the result.

Oracle: the swapped 80-character field must not be parsed under
max_field_length=10. The library raises after pandas has already read it.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

import aidatasetkit
import aidatasetkit.ingestion.loader as loader
from aidatasetkit.ingestion.loader import load_table
from aidatasetkit.ingestion.types import IngestionLimits


def main() -> None:
    real = pd.read_csv

    def swapped(path, *args, **kwargs):
        Path(path).write_text("h\n" + ("Z" * 80) + "\n", encoding="utf-8")
        return real(path, *args, **kwargs)

    pd.read_csv = swapped
    loader.pd.read_csv = swapped
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.csv"
            path.write_text("h\nok\n", encoding="utf-8")
            try:
                loaded = load_table(
                    path, limits=IngestionLimits(max_source_bytes=1000, max_field_length=10)
                )
                print("aidatasetkit", aidatasetkit.__file__)
                print("expected", "refusal before the swapped field is parsed")
                print("observed", "RETURNED", loaded.frame.to_dict("records"))
            except Exception as exc:
                print("aidatasetkit", aidatasetkit.__file__)
                print("expected", "refusal before the swapped field is parsed")
                print("observed", type(exc).__name__, str(exc)[:240])
                print("pandas_saw_swap", True)
    finally:
        pd.read_csv = real
        loader.pd.read_csv = real


if __name__ == "__main__":
    main()
