import numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
from sklearn import metrics as skm
from aidatasetkit import AIDataFacade
from aidatasetkit.evaluation.metrics import evaluate_regression, evaluate_classification
rng=np.random.default_rng(1)
yt=rng.normal(size=50); yp=yt+rng.normal(0,.5,50)
rep=evaluate_regression(yt,yp); vals={m.name:m.value for m in rep.metrics}
print("reg lib",vals); print("reg ref mae",skm.mean_absolute_error(yt,yp),"mse",skm.mean_squared_error(yt,yp),"rmse",skm.root_mean_squared_error(yt,yp),"r2",skm.r2_score(yt,yp))
ct=rng.integers(0,3,60); cp=np.where(rng.random(60)<.7,ct,rng.integers(0,3,60))
rep=evaluate_classification(ct,cp,class_count=3); vals={m.name:m.value for m in rep.metrics}
print("clf lib",vals); print("clf ref acc",skm.accuracy_score(ct,cp),"P",skm.precision_score(ct,cp,average="macro"),"R",skm.recall_score(ct,cp,average="macro"),"F1",skm.f1_score(ct,cp,average="macro"))
# Leakage probe: numeric feature with missing; check imputer fitted on train split only
n=200
x=np.r_[np.full(100,1.0),np.full(100,1000.0)]
df=pd.DataFrame({"x":x,"z":rng.normal(size=n)}); df.loc[rng.choice(n,20,replace=False),"x"]=np.nan
df["y"]=(df.z>0).astype(int).map({0:"no",1:"yes"})
k=AIDataFacade(target="y")
k.load(df)
k.select_model("logistic_regression"); k.train()
res=k.training
pre=res.preprocessor
ct_=pre.transformer
print("transformers:",[(n_,type(t).__name__) for n_,t,_ in ct_.transformers_])
for name,t,cols in ct_.transformers_:
    if hasattr(t,"named_steps"):
        for sn,st in t.named_steps.items():
            if hasattr(st,"statistics_"): print(name,sn,"statistics_",st.statistics_[:3],"cols",cols)
            if hasattr(st,"mean_"): print(name,sn,"mean_",st.mean_[:3])
split=k._split
trn=split.take(df); print("train-split median x",trn.x.median(),"mean",trn.x.mean(),"| full median",df.x.median(),"full mean",df.x.mean(), "train rows",len(trn))
print("ref train imputed mean x", trn.x.fillna(trn.x.median()).mean(), "full-data imputed mean", df.x.fillna(df.x.median()).mean())
print("ref train median z", trn.z.median(), "full median z", df.z.median())
