# SEC-004 at the internal review's scale: 6M <r a="1"/> rows (~60 MB, under the 64 MiB default) in a fresh process.
import sys, os
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
from aidatasetkit.ingestion.loader import load_table
from aidatasetkit.ingestion.types import IngestionLimits
F=Path(os.getcwd())/'_fixtures'; p=F/'many60.xml'
with open(p,'w') as f: f.write('<t>'); f.write('<r a="1"/>'*6_000_000); f.write('</t>')
print('file MB', p.stat().st_size/1e6, 'baseline RSS', f'{rss_mb():.0f}MB')
attempt('XML 6M rows, max_records=1000', lambda: load_table(p, limits=IngestionLimits(max_records=1000)).frame.shape)
p.unlink()
