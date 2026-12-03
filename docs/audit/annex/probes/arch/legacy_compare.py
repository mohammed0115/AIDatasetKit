import re, types, pandas as pd, numpy as np, math
from aidatasetkit.profiling import DataProfiler
from aidatasetkit.core.exceptions import ValidationError
# Build legacy TextSummary + _text_summary from the branch sources (exec only those defs).
src_t=open('legacy/types_25af97e.py').read()
m=re.search(r'@dataclass\(frozen=True, slots=True\)\nclass TextSummary:.*?(?=\n\n@dataclass)', src_t, re.S).group(0)
ns={}
exec("from __future__ import annotations\nfrom dataclasses import dataclass\nfrom typing import Any\nfrom collections.abc import Mapping\nfrom aidatasetkit.core.exceptions import ValidationError\n"+m, ns)
src_p=open('legacy/profiler_25af97e.py').read()
f=re.search(r'def _text_summary\(series: pd.Series\).*?(?=\n\nclass DataProfiler)', src_p, re.S).group(0)
ns2={"pd":pd,"TextSummary":ns["TextSummary"]}
exec("from __future__ import annotations\n"+f, ns2)
legacy=ns2["_text_summary"]
cases={
 "empties_obj":pd.Series(['', 'abc', ''],dtype=object),
 "mixed_int_str":pd.Series([1234,'ab',None,'x'],dtype=object),
 "bytes":pd.Series([b'',b'ab',b'c'],dtype=object),
 "whitespace":pd.Series(['  ','\t','a'],dtype=object),
 "emoji_combining":pd.Series(['é','\U0001F600','ab'],dtype=object),
 "string_dtype_na":pd.Series(['', pd.NA, 'abcd'],dtype='string'),
 "category_empty":pd.Series(['', 'a', 'a', ''],dtype='category'),
 "all_none":pd.Series([None,None],dtype=object),
 "bool_text":pd.Series(['true','false','true'],dtype=object),
 "numeric_text":pd.Series(['1','22','333'],dtype=object),
 "lists":pd.Series([['a'],['b','c'],[]],dtype=object),
 "float_nan_str":pd.Series([np.nan,'','zz'],dtype=object),
 "py_bool_obj":pd.Series([True,False,True],dtype=object),
 "uuid_ids":pd.Series([f"{i:08x}-aaaa-bbbb-cccc-{i:012x}" for i in range(50)],dtype=object),
 "decimal_obj":pd.Series([__import__('decimal').Decimal('1.50'),'',None],dtype=object),
}
from aidatasetkit.core.config import KitConfig
prof=DataProfiler()
for name,s in cases.items():
    df=pd.DataFrame({"c":s})
    try:
        p=prof.profile(df); col=p.column_profiles[0]; mainv=(col.detected_kind.value, None if col.text is None else col.text.to_dict())
    except Exception as e: mainv=("ERR",repr(e))
    try:
        lv=legacy(s); lv=None if lv is None else lv.to_dict()
    except Exception as e: lv=("ERR",repr(e))
    print(f"{name:16} MAIN {mainv}\n{'':16} LEG  {lv}")
