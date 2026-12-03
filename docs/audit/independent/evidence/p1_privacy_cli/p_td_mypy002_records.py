import pathlib, tempfile, subprocess, sys
from aidatasetkit.ingestion import load_table, IngestionLimits
from aidatasetkit.core.exceptions import RecordLimitError, LibraryResourceLimitError
d = pathlib.Path(tempfile.mkdtemp())
(d/"t.xml").write_text("<r>" + "".join(f"<row><a>{i}</a></row>" for i in range(5)) + "</r>")
(d/"t.yaml").write_text("".join(f"- a: {i}\n" for i in range(5)))
(d/"t.json").write_text("[" + ",".join('{"a":%d}'%i for i in range(5)) + "]")
for name in ("t.xml","t.yaml","t.json"):
    try: load_table(d/name, limits=IngestionLimits(max_records=2)); print(name,"loaded?!")
    except Exception as e:
        print(name, type(e).__module__+"."+type(e).__name__, "is RecordLimitError:", isinstance(e, RecordLimitError),
              "is LibraryResourceLimitError:", isinstance(e, LibraryResourceLimitError), "|", str(e)[:120])
# at exact limit (off-by-one check)
for name in ("t.xml","t.yaml"):
    try: print(name,"max_records=5 ->", len(load_table(d/name, limits=IngestionLimits(max_records=5)).frame),"rows")
    except Exception as e: print(name,"max_records=5 raised", type(e).__name__)
# via public facade-free CLI: audit with a tiny limit?
p = subprocess.run([sys.executable,"-W","ignore","-m","aidatasetkit.cli.main","audit",str(d/"t.xml"),"--output",str(d/"o"),"--max-records","2"],capture_output=True,text=True)
print("CLI audit xml --max-records 2 rc",p.returncode,"|",(p.stderr or p.stdout).strip()[-200:])
