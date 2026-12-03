"""Load a table from a file and from records, with explicit limits."""

import tempfile
from pathlib import Path

from _data import orders

from aidatasetkit.core.exceptions import RowLimitError
from aidatasetkit.ingestion import IngestionLimits, flatten_records, load_table

frame = orders(50)
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "orders.csv"
    frame.to_csv(path, index=False)
    loaded = load_table(path)
    print(loaded.metadata.format, loaded.metadata.row_count, "rows,", loaded.metadata.delimiter)
    assert loaded.frame.shape == (50, 7)

    try:
        load_table(path, limits=IngestionLimits(max_rows=10))
    except RowLimitError as error:  # refused before analysis, with a structured code
        print("refused:", error.limit_name, error.configured_limit)

records = [
    {"id": "J1", "role": {"title": "Analyst", "level": "mid"}, "skills": ["SQL", "Python"]},
    {"id": "J2", "role": {"title": "Engineer", "level": "senior"}, "skills": ["Python"]},
]
flat = flatten_records(records, list_join="|")
table = load_table(list(flat.records)).frame
print(list(table.columns))
assert list(table.columns) == ["id", "role.title", "role.level", "skills"]
