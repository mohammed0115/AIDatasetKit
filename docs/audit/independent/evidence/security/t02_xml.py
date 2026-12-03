# SEC-004: XML parsed whole before max_records; plus entity quadratic blow-up within expat's allowed amplification, depth, text size
import sys, os
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
import pyexpat
print('expat', pyexpat.EXPAT_VERSION)
from aidatasetkit.ingestion.loader import load_table
from aidatasetkit.ingestion.types import IngestionLimits
F=Path(os.getcwd())/'_fixtures'
# A: 20MB of <r/> (scaled: review used 60MB, ~1.4GB RSS => ~24 B/byte), max_records=1000
p=F/'many.xml'
with open(p,'w') as f:
    f.write('<t>'); f.write('<r a="1"/>'*2_000_000); f.write('</t>')
print('A size MB', p.stat().st_size/1e6)
attempt('A: 2M rows, max_records=1000', lambda: load_table(p,limits=IngestionLimits(max_records=1000)).frame.shape)
p.unlink()
# B: valid first-record then 2M junk: show rss baseline of parse before first record inspected
# C: entity amplification under expat's cap (100x after 8MiB). 100KB entity x 400 refs in one text node -> 40MB text from a 40KB+100KB file
p=F/'ent.xml'
big='A'*100_000
refs='&e;'*400
with open(p,'w') as f:
    f.write(f'<?xml version="1.0"?><!DOCTYPE t [<!ENTITY e "{big}">]><t><r><v>'+refs+'</v></r></t>')
print('C size KB', p.stat().st_size/1e3)
attempt('C: 100KB entity x400 (40MB text from 140KB), default limits', lambda: load_table(p).frame.shape)
# C2: same but pushing ratio: entity 1MB x 3000 refs
p2=F/'ent2.xml'
big='A'*1_000_000
with open(p2,'w') as f:
    f.write(f'<?xml version="1.0"?><!DOCTYPE t [<!ENTITY e "{big}">]><t><r><v>'+'&e;'*1500+'</v></r></t>')
print('C2 size KB', p2.stat().st_size/1e3, '(1.5GB expansion requested)')
attempt('C2: 1MB entity x1500 (1.5GB text) ', lambda: load_table(p2).frame.shape)
p.unlink(); p2.unlink()
# D: depth bomb 200k nested
p=F/'deep.xml'
with open(p,'w') as f: f.write('<t><r>'+'<a>'*200000+'</a>'*200000+'</r></t>')
attempt('D: 200k-deep nesting', lambda: load_table(p).frame.shape)
p.unlink()
# E: external entity / DTD / xinclude probe
sec=F/'secret.txt'; sec.write_text('TOPSECRET')
p=F/'xxe.xml'; p.write_text(f'<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x SYSTEM "file://{sec}">]><t><r><v>&x;</v></r></t>')
attempt('E: SYSTEM entity file://', lambda: load_table(p).frame.to_dict())
p=F/'xxe2.xml'; p.write_text(f'<?xml version="1.0"?><!DOCTYPE t SYSTEM "file://{sec}"><t><r><v>a</v></r></t>')
attempt('E2: external DTD', lambda: load_table(p).frame.to_dict())
for q in F.glob('*.xml'): q.unlink()
sec.unlink()
