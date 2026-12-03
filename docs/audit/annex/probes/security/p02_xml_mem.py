import sys, time, resource
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from aidatasetkit.ingestion import load_table
FX = Path(sys.argv[1])
(FX/"xxe2.xml").write_text('<?xml version="1.0"?>\n<!DOCTYPE r [<!ENTITY x SYSTEM "file:///etc/hostname">]>\n<rows><row><a>&x;</a></row></rows>\n')
try:
    r = load_table(FX/"xxe2.xml"); print("xxe_text LOADED", r.frame.to_dict("records"))
except Exception as e: print("xxe_text", type(e).__name__, str(e)[:160])
mode = sys.argv[3]
p = FX/"many.xml"
if mode == "gen":
    with open(p, "w") as h:
        h.write("<rows>")
        # ~60MB of tiny rows: 15M elements, far above max_records=1,000,000
        chunk = "<r/>" * 100000
        for _ in range(150): h.write(chunk)
        h.write("</rows>")
    print("size MB", p.stat().st_size/1e6)
else:
    t=time.time()
    try:
        load_table(p)
    except Exception as e: print("many_rows", type(e).__name__, str(e)[:160])
    print("elapsed %.2fs peak_rss_MB=%d" % (time.time()-t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024))
