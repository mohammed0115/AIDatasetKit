# SEC-004 (XML whole-tree parse), SEC-005 (max_field_length per format), YAML limits, record-limit error types.
import sys, os, json
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
from aidatasetkit.ingestion.loader import load_table
from aidatasetkit.ingestion.types import IngestionLimits
F=Path(os.getcwd())/'_fixtures'
L1M=IngestionLimits(max_field_length=1_000_000)
big='A'*5_000_000
cases={
 'csv':  ('f.csv',  'a,b\n'+big+',1\n'),
 'json': ('f.json', json.dumps([{'a':big,'b':1}])),
 'jsonl':('f.jsonl',json.dumps({'a':big,'b':1})+'\n'),
 'yaml': ('f.yaml', f'- a: {big}\n  b: 1\n'),
 'xml':  ('f.xml',  f'<t><r><a>{big}</a><b>1</b></r></t>'),
}
print('== SEC-005: 5,000,000-char field, max_field_length=1,000,000 ==')
for k,(n,txt) in cases.items():
    p=F/n; p.write_text(txt)
    attempt(f'{k:5s} 5M-char field', lambda: load_table(p, limits=L1M).frame.shape)
    p.unlink()
print('== default IngestionLimits ==')
d=IngestionLimits(); print({k:getattr(d,k) for k in d.__dataclass_fields__})
print('== record limits on XML / YAML / JSON (max_records=1000, 1001 records) ==')
recs=[{'a':i} for i in range(1001)]
files={'xml.xml':'<t>'+''.join(f'<r a="{i}"/>' for i in range(1001))+'</t>',
       'yaml.yaml':''.join(f'- a: {i}\n' for i in range(1001)),
       'json.json':json.dumps(recs),
       'jsonl.jsonl':''.join(json.dumps(r)+'\n' for r in recs)}
for n,txt in files.items():
    p=F/n; p.write_text(txt)
    attempt(f'{n:12s} 1001 records, max_records=1000', lambda: load_table(p, limits=IngestionLimits(max_records=1000)).frame.shape)
    p.unlink()
# YAML: off-by-one in the reader? exactly max_records+1 vs reader's own check
p=F/'y3.yaml'; p.write_text('- a: 1\n- a: 2\n- a: 3\n')
attempt('yaml 3 records, max_records=2', lambda: load_table(p, limits=IngestionLimits(max_records=2)).frame.shape)
attempt('yaml 3 records, max_records=3', lambda: load_table(p, limits=IngestionLimits(max_records=3)).frame.shape)
p.unlink()
print('== SEC-004: XML memory before any limit; RSS by size ==')
for n in (500_000, 2_000_000):
    p=F/'many.xml'
    with open(p,'w') as f: f.write('<t>'); f.write('<r a="1"/>'*n); f.write('</t>')
    attempt(f'XML {n} rows ({p.stat().st_size/1e6:.0f} MB), max_records=1000', lambda: load_table(p, limits=IngestionLimits(max_records=1000)).frame.shape)
    p.unlink()
