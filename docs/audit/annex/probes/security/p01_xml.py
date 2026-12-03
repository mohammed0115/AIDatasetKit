import sys, time, resource, os
from pathlib import Path
from aidatasetkit.ingestion import load_table
from aidatasetkit.ingestion.types import IngestionLimits
FX = Path(sys.argv[1])
def run(name, path, limits=None):
    t=time.time()
    try:
        r = load_table(path, limits=limits) if limits else load_table(path)
        print(name, "LOADED", r.frame.shape, r.frame.head(2).to_dict("records"))
    except Exception as e:
        print(name, type(e).__name__, str(e)[:200])
    print("   elapsed %.2fs maxrss_MB=%d" % (time.time()-t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024))

# 1 billion laughs
lol = '<?xml version="1.0"?>\n<!DOCTYPE lolz [<!ENTITY lol "lololololololololololololololololololololololololololololololololololol">' 
prev="lol"
for i in range(1,10):
    lol += f'<!ENTITY lol{i} "' + ("&%s;" % prev)*10 + '">'
    prev=f"lol{i}"
lol += f']>\n<rows><row a="&{prev};"/></rows>\n'
(FX/"laughs.xml").write_text(lol); run("billion_laughs", FX/"laughs.xml")
# 2 XXE external file
(FX/"xxe.xml").write_text('<?xml version="1.0"?>\n<!DOCTYPE r [<!ENTITY x SYSTEM "file:///etc/hostname">]>\n<rows><row a="&x;" b="1"/><row a="z" b="2"/></rows>\n')
run("xxe_file", FX/"xxe.xml")
# 3 external DTD
(FX/"xdtd.xml").write_text('<?xml version="1.0"?>\n<!DOCTYPE r SYSTEM "http://127.0.0.1:9/x.dtd">\n<rows><row a="1"/></rows>\n')
run("external_dtd", FX/"xdtd.xml")
# 4 internal entity moderate expansion (under expat amplification limit?)
(FX/"ent.xml").write_text('<?xml version="1.0"?>\n<!DOCTYPE r [<!ENTITY e "' + "A"*1000 + '">]>\n<rows><row a="&e;&e;&e;"/></rows>\n')
run("internal_entity_small", FX/"ent.xml")
