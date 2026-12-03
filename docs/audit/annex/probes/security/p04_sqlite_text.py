import sys, sqlite3, os
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from aidatasetkit.ingestion import load_table
from aidatasetkit.ingestion.types import IngestionLimits
FX = Path(sys.argv[1])
def run(name, *a, **k):
    try:
        r = load_table(*a, **k); print(name, "LOADED", r.frame.shape, getattr(r, "selector", None))
        return r
    except Exception as e: print(name, type(e).__name__, str(e)[:220])
db = FX/"evil.sqlite"
if db.exists(): db.unlink()
c = sqlite3.connect(db)
c.execute('CREATE TABLE "t""; DROP TABLE victim; --" (a TEXT)')
c.execute('INSERT INTO "t""; DROP TABLE victim; --" VALUES (\'x\')')
c.execute('CREATE TABLE victim (b INT)'); c.execute('INSERT INTO victim VALUES (1)')
c.execute('CREATE VIEW v AS SELECT * FROM victim')
c.execute('CREATE TABLE big (s TEXT)'); c.execute("INSERT INTO big VALUES (?)", ("Z"*2_000_000,))
c.execute('CREATE TRIGGER trg AFTER INSERT ON victim BEGIN DELETE FROM victim; END')
c.commit(); c.close()
before = db.stat().st_mtime_ns
run("inject_name_not_in_catalog", db, table='victim"; DROP TABLE victim; --')
run("quoted_weird_name", db, table='t"; DROP TABLE victim; --')
run("view_refused", db, table="v")
run("sqlite_master_refused", db, table="sqlite_master")
run("field_length", db, table="big")
c = sqlite3.connect(db); print("victim rows after:", c.execute("select count(*) from victim").fetchone()); c.close()
print("db mtime unchanged:", before == db.stat().st_mtime_ns, "sidecar files:", sorted(p.name for p in FX.glob("evil.sqlite*")))
# YAML
(FX/"y.yaml").write_text("- a: !!python/object/apply:os.system ['id']\n")
run("yaml_python_tag", FX/"y.yaml")
(FX/"y2.yaml").write_text("- a: &x 1\n  b: *x\n")
run("yaml_anchor", FX/"y2.yaml")
(FX/"y3.yaml").write_text("- a: " + "Q"*5_000_000 + "\n")
run("yaml_field_5M_vs_max_field_length_1M", FX/"y3.yaml")
(FX/"x3.xml").write_text('<rows><row a="' + "Q"*5_000_000 + '"/></rows>')
run("xml_field_5M_vs_max_field_length_1M", FX/"x3.xml")
(FX/"j3.json").write_text('[{"a": "' + "Q"*5_000_000 + '"}]')
run("json_field_5M_vs_max_field_length_1M", FX/"j3.json")
(FX/"c3.csv").write_text('a,b\n' + "Q"*5_000_000 + ',1\n')
run("csv_field_5M_vs_max_field_length_1M", FX/"c3.csv")
# symlinked input
os.symlink("/etc/hostname", FX/"link.csv") if not (FX/"link.csv").exists() else None
run("symlink_input_followed", FX/"link.csv")
run("str_path_refused", str(FX/"c3.csv"))
run("dev_zero_refused", Path("/dev/zero").with_suffix(".csv"))
os.symlink("/dev/zero", FX/"zero.csv") if not (FX/"zero.csv").exists() else None
run("symlink_to_dev_zero", FX/"zero.csv")
