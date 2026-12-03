# SEC-018 / SEC-005 (columnar part): Parquet/Feather ingestion with pyarrow 25.0.1, bounded under ulimit -v 2GB.
import sys, os
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.feather as pf
print('pyarrow', pa.__version__)
from aidatasetkit.ingestion.loader import load_table
from aidatasetkit.ingestion.types import IngestionLimits
F=Path(os.getcwd())/'_fixtures'
def tbl_strings(nrows, nchars):
    s='A'*nchars
    # dictionary array: one dictionary entry, nrows indices -> tiny on disk, nrows*nchars when decoded
    return pa.table({'s': pa.DictionaryArray.from_arrays(pa.array([0]*nrows, pa.int32()), pa.array([s]))})
# 1 Parquet field-length: one 5M-char value, max_field_length=1M
p=F/'field5m.parquet'; pq.write_table(pa.table({'s':['A'*5_000_000]}), p, compression='zstd')
attempt('P1 parquet 5M-char field, max_field_length=1M', lambda: (lambda t:(t.frame.shape, len(t.frame.iloc[0,0])))(load_table(p, limits=IngestionLimits(max_field_length=1_000_000))))
p.unlink()
# 2 Parquet row limit before materialisation: 2M rows, max_rows=10
p=F/'rows2m.parquet'; pq.write_table(pa.table({'x': pa.array(range(2_000_000))}), p)
attempt('P2 parquet 2M rows, max_rows=10 (footer check)', lambda: load_table(p, limits=IngestionLimits(max_rows=10)).frame.shape)
p.unlink()
# 3 Parquet dictionary/zstd amplification: 300 rows x 1M chars = 300 MB decoded
p=F/'dict300.parquet'; pq.write_table(tbl_strings(300, 1_000_000), p, compression='zstd', use_dictionary=True)
md=pq.read_metadata(p); unc=sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups))
print(f'P3 file bytes {p.stat().st_size}  footer total_byte_size(uncompressed) {unc}  max_source_bytes default 67108864')
attempt('P3 parquet 300x1M-char dict strings, default limits', lambda: load_table(p).frame.shape)
p.unlink()
# 4 Parquet amplification beyond the 2GB address-space cap: 1500 x 1M chars = 1.5 GB decoded
p=F/'dict1500.parquet'; pq.write_table(tbl_strings(1500, 1_000_000), p, compression='zstd', use_dictionary=True)
print(f'P4 file bytes {p.stat().st_size}  (1.5 GB decoded)')
attempt('P4 parquet 1500x1M-char dict strings, default limits', lambda: load_table(p).frame.shape)
p.unlink()
# 5 Feather: row check happens after read_all: 3M rows int64 (24MB), max_rows=10
p=F/'rows3m.feather'; pf.write_feather(pa.table({'x':pa.array(range(3_000_000)),'y':pa.array(range(3_000_000))}), p, compression='zstd')
print('P5 file bytes', p.stat().st_size)
r0=rss_mb()
attempt('P5 feather 3M rows, max_rows=10 (checked after read_all)', lambda: load_table(p, limits=IngestionLimits(max_rows=10)).frame.shape)
p.unlink()
# 6 Feather dictionary amplification, 300 x 1M chars
p=F/'dict300.feather'; pf.write_feather(tbl_strings(300, 1_000_000), p, compression='zstd')
print('P6 file bytes', p.stat().st_size)
attempt('P6 feather 300x1M-char dict strings, default limits', lambda: load_table(p).frame.shape)
p.unlink()
# 7 Feather 5M-char field vs max_field_length
p=F/'field5m.feather'; pf.write_feather(pa.table({'s':['A'*5_000_000]}), p)
attempt('P7 feather 5M-char field, max_field_length=1M', lambda: load_table(p, limits=IngestionLimits(max_field_length=1_000_000)).frame.shape)
p.unlink()
