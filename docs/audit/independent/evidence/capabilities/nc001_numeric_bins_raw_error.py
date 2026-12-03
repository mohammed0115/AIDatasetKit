"""NEW-CAP-001: assign_numeric_bins leaks pandas ValueError (not AIDatasetKitError) for 0-row, all-missing
and all-non-numeric columns. Oracle: the G10-09 contract that every library refusal is an AIDatasetKitError."""
import numpy as np, pandas as pd
from aidatasetkit.core import AIDatasetKitError
from aidatasetkit.segmentation import assign_numeric_bins
cases = {
    "zero_rows": pd.DataFrame({"a": pd.Series([], dtype="float64")}),
    "all_nan": pd.DataFrame({"a": [np.nan] * 5}),
    "all_text": pd.DataFrame({"a": ["x", "y", "z"]}),
    "labels_len_mismatch": pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}),
    "one_row_control": pd.DataFrame({"a": [1.0]}),
}
for name, df in cases.items():
    kw = {"bins": 2, "labels": ["only_one"]} if name == "labels_len_mismatch" else {}
    try:
        r = assign_numeric_bins(df, "a", **kw)
        print(f"{name:20s} OK status={r.status} sizes={r.segment_sizes}")
    except AIDatasetKitError as e:
        print(f"{name:20s} LIBRARY_ERROR {type(e).__name__}: {str(e)[:90]}")
    except Exception as e:
        print(f"{name:20s} RAW_ERROR {type(e).__module__}.{type(e).__name__}: {str(e)[:90]}")
