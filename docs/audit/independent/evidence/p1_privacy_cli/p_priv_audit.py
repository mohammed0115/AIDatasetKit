"""Audit artifacts through the CLI (audit.json, lineage.json, report.html, stdout) with synthetic PII."""
import subprocess, sys, tempfile, pathlib, json
d = pathlib.Path(tempfile.mkdtemp())
rows = ["id,E-Mail,رقم الهوية,phone,segment,const_email,salary,notes,target"]
for i in range(60):
    rows.append(f"{i},user{i}.canary@example.test,NID-CANARY-{1000+i},+000555{i:04d},{'gold-canary' if i%2 else 'silver-canary'},"
                f"same.canary@example.test,987654.0,note-{i}-canary-text,{i%2}")
rows.append("60,user0.canary@example.test,NID-CANARY-1000,+0005550000,gold-canary,same.canary@example.test,987654.0,dup,0")
(d/"pii.csv").write_text("\n".join(rows)+"\n", encoding="utf-8")
CAN = ["canary@example.test","NID-CANARY","+000555","gold-canary","silver-canary","note-","987654","same.canary"]
def run(extra, label):
    out = d/label
    p = subprocess.run([sys.executable,"-W","ignore","-m","aidatasetkit.cli.main","audit",str(d/"pii.csv"),"--output",str(out),"--target","target",*extra],capture_output=True,text=True)
    text = p.stdout+p.stderr
    for f in out.rglob("*"):
        if f.is_file(): text += "\n"+f.read_text(encoding="utf-8",errors="replace")
    print(label,"rc",p.returncode,"files",sorted(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file())[:6])
    print("  leaked canaries:", {c: (c in text) for c in CAN if c in text})
    return text
run([], "default")
t = run(["--include-values"], "include_values")
# locate the 987654 hit in the default run
import re
tdef = run([], "default2")
for m in re.finditer("987654", tdef): print("CONTEXT:", repr(tdef[max(0,m.start()-90):m.end()+50]))
