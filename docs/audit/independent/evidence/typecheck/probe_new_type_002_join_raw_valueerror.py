"""NEW-TYPE-002 (instance of ARCH-002): apply_join / apply_validated_join on a datetime key vs a text/category key.
_check_key_dtypes (transform/join.py:294-302) only compares is_numeric_dtype, so datetime vs object passes it, and
pd.merge then raises a builtin ValueError, not a library ValidationError. Oracle: pd.merge itself raises ValueError."""
import pandas as pd
from aidatasetkit.transform.join import apply_join, join_tables_operation
from aidatasetkit.core.exceptions import AIDatasetKitError
dt = pd.DataFrame({"k": pd.to_datetime(["2024-01-01", "2024-01-02"]), "a": [1, 2]})
for label, right in (("text", pd.DataFrame({"k": ["2024-01-01", "x"], "b": [1, 2]})),
                     ("category", pd.DataFrame({"k": pd.Series(["2024-01-01", "x"]).astype("category"), "b": [1, 2]})),
                     ("tz-aware datetime", pd.DataFrame({"k": pd.to_datetime(["2024-01-01", "2024-01-02"]).tz_localize("UTC"), "b": [1, 2]}))):
    try: pd.merge(dt, right, on="k"); oracle = "pandas merges"
    except Exception as e: oracle = f"pandas raises {type(e).__name__}"
    try:
        apply_join(dt, right, join_tables_operation(left_on=["k"], right_on=["k"])); out = "OK"
    except AIDatasetKitError as e: out = f"library {type(e).__name__}"
    except Exception as e: out = f"RAW {type(e).__module__}.{type(e).__name__}: {str(e)[:70]}"
    print(f"datetime vs {label}: oracle={oracle} | apply_join -> {out}")
