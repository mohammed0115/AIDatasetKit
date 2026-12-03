"""LEG-001 independent probe: main's TextSummary vs an independent oracle that measures only genuine str values.
Oracle = plain Python len() over values with isinstance(v, str); non-str non-null values are counted separately."""
import datetime as dt, decimal, math
import numpy as np, pandas as pd
from aidatasetkit.profiling import DataProfiler, DataQualityInspector

def oracle(values):
    s=[v for v in values if isinstance(v,str)]
    nonstr=[v for v in values if not isinstance(v,str) and not (v is None or (isinstance(v,float) and math.isnan(v)) or v is pd.NA)]
    L=[len(v) for v in s]
    return dict(n_str=len(s), non_text=len(nonstr), min=min(L) if L else None, max=max(L) if L else None,
                mean=(sum(L)/len(L)) if L else None, empty=sum(1 for v in s if v==""))

cases={
 "pure_text":        ['', 'abc', 'de'],
 "arabic_text":      ['مرحبا', '', 'أ'],
 "mixed_int_str":    [1234, 'ab', None, 'x'],
 "mixed_float_str":  [3.14159, 'ab', 'x'],
 "py_bool_object":   [True, False, True],
 "decimal_str":      [decimal.Decimal('12345.50'), 'ab', None],
 "date_obj_str":     [dt.date(2024,1,31), 'ab', 'x'],
 "datetime_obj_str": [dt.datetime(2024,1,31,12,0), 'ab', 'x'],
 "bytes":            [b'', b'ab', b'c'],
 "numeric_category": pd.Categorical([10000, 2, 2]),
 "int_only_object":  [100000, 2, 3, 4, 5, 6],
}
inspector=DataQualityInspector()
for name,vals in cases.items():
    ser=pd.Series(vals) if isinstance(vals,pd.Categorical) else pd.Series(vals,dtype=object)
    df=pd.DataFrame({"c":ser})
    p=DataProfiler().profile(df); c=p.column("c")
    t=c.text
    o=oracle(list(vals))
    issues=[i.code for i in inspector.inspect(df).issues if i.column=="c"]
    lib=None if t is None else dict(min=t.min_length,max=t.max_length,mean=t.mean_length,empty=t.empty_string_count)
    uses_nonstr = (t is not None and o["non_text"]>0 and t.max_length is not None)
    print(f"{name:18s} kind={c.detected_kind.value:12s} lib={lib} oracle={o} empty_strings_finding={'empty_strings' in issues} nonstr_measured={uses_nonstr}")
