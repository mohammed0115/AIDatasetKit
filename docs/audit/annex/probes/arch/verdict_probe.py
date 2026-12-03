import pandas as pd, numpy as np
from aidatasetkit.facade import AIDataFacade
rng=np.random.default_rng(0)
n=200
base=pd.DataFrame({"x":rng.uniform(size=n),"z":rng.uniform(size=n),"y":rng.integers(0,2,n)})
for label,notes in (("no_empty",["a","b","c","d"]*50),("with_empty",["a","","c","d"]*50)):
    df=base.copy(); df["notes"]=notes
    f=AIDataFacade(target="y"); f.load(df)
    q=f.check_quality()
    print(label, f.verdict, f.verdict_reasons, [ (i.code,i.severity.value) for i in q.issues if i.code=="empty_strings"])
