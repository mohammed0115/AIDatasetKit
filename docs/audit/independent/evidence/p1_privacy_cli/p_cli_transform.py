import json, subprocess, sys, tempfile, pathlib
d = pathlib.Path(tempfile.mkdtemp())
(d/"in.csv").write_text("a,b\n1,x\n2,y\n3,z\n")
from aidatasetkit.transform import TransformOperation
import aidatasetkit.transform as T
print("transform exports:", [n for n in dir(T) if "perat" in n.lower() or n.startswith("list")][:20])
try:
    from aidatasetkit.transform import list_operations
    ops = list_operations(); print("ops:", ops)
except Exception as e: print("no list_operations", e); ops=[]
recipes = {
 "drop_columns": {"operations":[{"operation_id":"drop_columns","parameters":{"columns":["b"]}}]},
 "rename": {"operations":[{"operation_id":"rename_columns","parameters":{"mapping":{"a":"c"}}}]},
}
for name, r in recipes.items():
    (d/"r.json").write_text(json.dumps(r))
    p = subprocess.run([sys.executable,"-m","aidatasetkit.cli.main","transform",str(d/"in.csv"),"--recipe",str(d/"r.json"),"--output",str(d/"o.csv")],capture_output=True,text=True)
    print(name,"rc",p.returncode,"stdout",p.stdout.strip(),"stderr",p.stderr.strip()[-300:])
# direct: confirm that with .frame it works
from aidatasetkit.ingestion import load_table
from aidatasetkit.transform import TransformPipeline
lt = load_table(d/"in.csv")
for arg,label in ((lt,"LoadedTable"),(lt.frame,"DataFrame")):
    try:
        res = TransformPipeline().run(arg,[TransformOperation(operation_id="drop_columns",parameters={"columns":["b"]})]); print(label,"OK",list(res.frame.columns))
    except Exception as e: print(label,type(e).__name__,e)
