# SEC-018: plain (non-dictionary) string columns that are dictionary/zstd-compressed on disk.
# Fixtures are generated in a child process (batches of 100 rows) so the measured process only loads.
import sys, os, subprocess
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
F=Path(os.getcwd())/'_fixtures'
GEN = r'''
import sys, pyarrow as pa, pyarrow.parquet as pq
kind, path, nrows, nchars = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
schema = pa.schema([('s', pa.string())])
batch = pa.table({'s': pa.array(['A'*nchars]*100, pa.string())})
if kind == 'parquet':
    w = pq.ParquetWriter(path, schema, compression='zstd', use_dictionary=True)
else:
    w = pa.ipc.new_file(path, schema, options=pa.ipc.IpcWriteOptions(compression='zstd'))
for _ in range(nrows // 100):
    w.write_table(batch) if kind == 'parquet' else w.write(batch)
w.close()
'''
def gen(kind, path, nrows, nchars):
    subprocess.run([sys.executable, '-I', '-c', GEN, kind, str(path), str(nrows), str(nchars)], check=True)
from aidatasetkit.ingestion.loader import load_table
from aidatasetkit.ingestion.types import IngestionLimits
print('baseline RSS after import', f'{rss_mb():.0f}MB')
for kind, ext in (('parquet','parquet'), ('feather','feather')):
    for nrows in (300, 1500):
        p = F/f'plain{nrows}.{ext}'; gen(kind, p, nrows, 1_000_000)
        print(f'{kind} {nrows} rows x 1,000,000 chars = {nrows} MB decoded; file bytes {p.stat().st_size}')
        attempt(f'{kind} {nrows}x1M plain strings, default limits', lambda: load_table(p).frame.shape)
        p.unlink()
# Feather: the row limit is checked after read_all() has decompressed everything
p = F/'plain1500_rows.feather'; gen('feather', p, 1500, 1_000_000)
attempt('feather 1500x1M plain strings, max_rows=10', lambda: load_table(p, limits=IngestionLimits(max_rows=10)).frame.shape)
p.unlink()
