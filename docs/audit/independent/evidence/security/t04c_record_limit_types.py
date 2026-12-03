# NEW-SEC-001: XML/YAML record-limit refusals construct RecordLimitError without its required keyword arguments.
import sys, os
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
from aidatasetkit.ingestion.loader import load_table
from aidatasetkit.ingestion.types import IngestionLimits
from aidatasetkit.core.exceptions import LibraryResourceLimitError, AIDatasetKitError
F=Path(os.getcwd())/'_fixtures'
def classify(fn):
    try: fn(); return 'LOADED'
    except LibraryResourceLimitError as e: return f'LibraryResourceLimitError/{type(e).__name__}'
    except AIDatasetKitError as e: return f'AIDatasetKitError/{type(e).__name__}'
    except Exception as e: return f'NON-LIBRARY {type(e).__name__}'
for n in (2,3,4,5):
    y=F/'y.yaml'; y.write_text(''.join(f'- a: {i}\n' for i in range(n)))
    x=F/'x.xml'; x.write_text('<t>'+''.join(f'<r a="{i}"/>' for i in range(n))+'</t>')
    print(f'{n} records, max_records=2: yaml ->', classify(lambda: load_table(y, limits=IngestionLimits(max_records=2))),
          '| xml ->', classify(lambda: load_table(x, limits=IngestionLimits(max_records=2))))
y.unlink(); x.unlink()
# via the CLI path too (exit code / traceback)
import subprocess
x=F/'x.xml'; x.write_text('<t>'+''.join(f'<r a="{i}" y="{i%2}"/>' for i in range(1_000_001))+'</t>')
print('xml file MB', x.stat().st_size/1e6)
r=subprocess.run([sys.executable,'-I','-m','aidatasetkit.cli.main','audit',str(x),'--output',str(F/'cliout')],capture_output=True,text=True,timeout=100, env={**os.environ,'PYTHONPATH':'/home/mohammed/AIDatasetKit-review'})
print('CLI audit on 1,000,001-row XML (default max_records=1,000,000): exit', r.returncode)
print('stderr tail:', r.stderr.strip().splitlines()[-1:] if r.stderr.strip() else '', '| stdout tail:', r.stdout.strip().splitlines()[-1:] if r.stdout.strip() else '')
x.unlink()
import shutil; shutil.rmtree(F/'cliout', ignore_errors=True)
