"""transform/join.py:223 - can the post-merge guard (configured_limit=None) be reached? Fuzz key dtype pairs x how."""
import itertools, random, zlib
import pandas as pd, numpy as np
from aidatasetkit.transform.join import apply_join, join_tables_operation
from aidatasetkit.transform.types import TransformLimits
from aidatasetkit.core.exceptions import TransformResourceLimitError
random.seed(7)
vals = {
 "int": lambda n: pd.Series(np.random.randint(0, 4, n), dtype="int64"),
 "float": lambda n: pd.Series(np.random.randint(0, 4, n).astype(float)),
 "Int64": lambda n: pd.Series(np.random.randint(0, 4, n), dtype="Int64"),
 "str": lambda n: pd.Series(np.random.choice(list("abcd"), n)),
 "cat": lambda n: pd.Series(np.random.choice(list("abcd"), n)).astype("category"),
 "bool": lambda n: pd.Series(np.random.choice([True, False], n)),
 "dt": lambda n: pd.Series(pd.to_datetime(np.random.choice(["2024-01-01","2024-01-02","2024-01-03"], n))),
 "dt_tz": lambda n: pd.Series(pd.to_datetime(np.random.choice(["2024-01-01","2024-01-02"], n)).tz_localize("UTC")),
 "obj_mixed": lambda n: pd.Series(np.random.choice([1, "1", 1.0, None], n), dtype=object),
}
hit = errs = ok = 0; shown = set()
for (lk, rk), how in itertools.product(itertools.product(vals, vals), ["inner", "left", "right", "outer"]):
    for nl, nr in ((6, 6), (12, 3)):
        np.random.seed(zlib.crc32(f"{lk}|{rk}|{nl}".encode()))
        left = pd.DataFrame({"k": vals[lk](nl), "a": range(nl)}); right = pd.DataFrame({"k": vals[rk](nr), "b": range(nr)})
        for nk in ("drop",):
            op = join_tables_operation(left_on=["k"], right_on=["k"], how=how, null_keys=nk)
            try:
                apply_join(left, right, op, limits=TransformLimits(max_rows=None)); ok += 1
            except TransformResourceLimitError as e:
                hit += 1
                if (lk, rk) not in shown: shown.add((lk, rk)); print("GUARD REACHED", lk, rk, how, "configured_limit=", e.configured_limit, str(e)[:80])
            except Exception as e:
                errs += 1
print(f"ok={ok} guard_reached={hit} other_refusals={errs}")
