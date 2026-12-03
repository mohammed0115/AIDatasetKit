"""Arabic headers/values through ingestion -> profile -> quality -> transform -> audit/evidence; also NFC/NFD, cp1256, decimal comma."""
import tempfile, pathlib, json, unicodedata
import pandas as pd
from aidatasetkit.ingestion import load_table
from aidatasetkit.profiling import DataProfiler
tmp=pathlib.Path(tempfile.mkdtemp())
csv="الاسم,المبلغ,المدينة\nأحمد,100.5,الخرطوم\nمحمد,200,أم درمان\n"
(tmp/"a.csv").write_text(csv,encoding="utf-8")
lt=load_table(tmp/"a.csv"); print("utf8:",list(lt.frame.columns), lt.frame.dtypes.tolist())
p=DataProfiler().profile(lt.frame); print("profile:",[(c.name,str(c.detected_kind)) for c in p.column_profiles] if hasattr(p,"column_profiles") else [a for a in dir(p) if not a.startswith("_")][:20])
# cp1256
(tmp/"b.csv").write_bytes(csv.encode("cp1256"))
try:
    lb=load_table(tmp/"b.csv"); print("cp1256 default:",list(lb.frame.columns))
except Exception as e: print("cp1256 default refused:",type(e).__name__,str(e)[:150])
try:
    from aidatasetkit.ingestion import LoadOptions
    lb=load_table(tmp/"b.csv",options=LoadOptions(encoding="cp1256")); print("cp1256 explicit:",list(lb.frame.columns), lb.frame.iloc[0].tolist())
except Exception as e: print("cp1256 explicit err:",type(e).__name__,str(e)[:150])
# decimal comma semicolon
(tmp/"c.csv").write_text("name;amount\nx;1,5\ny;2,5\n",encoding="utf-8")
lc=load_table(tmp/"c.csv"); print("decimal comma:",lc.frame.dtypes.to_dict(), lc.frame.amount.tolist())
# NFC vs NFD headers
nfd=unicodedata.normalize("NFD","é"); df=pd.DataFrame({"é":[1,2],nfd:[3,4]})
try:
    r=load_table(df); print("NFC/NFD distinct headers accepted:",len(r.frame.columns))
except Exception as e: print("NFC/NFD dup refused:",type(e).__name__)
# Arabic-Indic digits
df=pd.DataFrame({"قيمة":["١٢٣","٤٥٦"]})
pp=DataProfiler().profile(df); print("arabic-indic digits kind:",pp.column("قيمة").detected_kind)
# facade quality + transform + CLI audit with Arabic headers/values
from aidatasetkit import AIDataFacade
from aidatasetkit.transform import group_aggregate_operation, apply_transform
d=pd.DataFrame({"الاسم":["أ","ب","ج","د"]*10,"المبلغ":list(range(40)),"الهدف":[0,1]*20,"ملاحظات":["","نص عربي طويل","x","ي"]*10})
f=AIDataFacade(target="الهدف"); f.load(d); q=f.check_quality(); print("quality:",[i.code for i in q.issues][:8],"verdict",f.verdict)
op=group_aggregate_operation(("الاسم",),[{"column":"المبلغ","fn":"sum","name":"المجموع"}])
r=apply_transform(d,op); print("group_aggregate cols:",list(r.frame.columns), r.frame.shape)
import subprocess,sys,os,json
d.to_csv(tmp/"d.csv",index=False,encoding="utf-8")
from aidatasetkit.cli.main import main
rc=main(["audit",str(tmp/"d.csv"),"--target","الهدف","--output",str(tmp/"out"),"--fail-on","never"]); print("cli rc",rc)
cur=(tmp/"out"/"CURRENT").read_text(); print("CURRENT:",cur[:120])
import glob
for pth in glob.glob(str(tmp/"out"/"runs"/"*"/"*")): print(os.path.basename(pth), os.path.getsize(pth))
a=json.loads(open(glob.glob(str(tmp/"out"/"runs"/"*"/"audit.json"))[0],encoding="utf-8").read())
print("audit has arabic header literally:", "الهدف" in json.dumps(a,ensure_ascii=False), "| ascii-escaped file?", "\\u0627" in open(glob.glob(str(tmp/"out"/"runs"/"*"/"audit.json"))[0],encoding="utf-8").read())
h=open(glob.glob(str(tmp/"out"/"runs"/"*"/"report.html"))[0],encoding="utf-8").read(); print("html has Arabic:", "المبلغ" in h)
