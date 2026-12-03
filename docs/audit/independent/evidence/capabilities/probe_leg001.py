import pandas as pd, decimal
from aidatasetkit.profiling import DataProfiler
cases={
 "mixed_int_str":[1234,'ab',None,'x'],
 "bool_only":[True,False],   # object dtype
 "bytes":[b'',b'ab'],
 "decimal":[decimal.Decimal('12345.50'),'ab'],
 "pure_text":['','abc','de'],
}
for k,v in cases.items():
    df=pd.DataFrame({'c':pd.Series(v,dtype=object)})
    p=DataProfiler().profile(df)
    c=p.column('c')
    print(k,c.detected_kind,c.text)
    from aidatasetkit.profiling.checks import check_empty_strings
    import inspect
