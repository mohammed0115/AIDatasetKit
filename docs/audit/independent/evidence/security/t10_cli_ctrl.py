# SEC-009: data-derived text printed raw to the terminal by `aidatasetkit audit`.
import sys, os, csv, subprocess, shutil
from pathlib import Path
F=Path(os.getcwd())/'_fixtures'; src=F/'evilnames.csv'; out=F/'out-evil'
with open(src,'w',newline='') as h:
    w=csv.writer(h); w.writerow(['\x1b]0;PWNED-TITLE\x07\x1b[31mred','<script>alert(1)</script>','x','y'])
    for i in range(50): w.writerow(['c',f'v{i}',i,i%2])
r=subprocess.run([sys.executable,'-I','-m','aidatasetkit.cli.main','audit',str(src),'--target','y','--output',str(out)],capture_output=True,text=True,timeout=100,env={**os.environ,'PYTHONPATH':'/home/mohammed/AIDatasetKit-review'})
print('exit', r.returncode)
print('ESC (0x1b) bytes in stdout:', r.stdout.count('\x1b'), '| BEL (0x07):', r.stdout.count('\x07'), '| ESC in stderr:', r.stderr.count('\x1b'))
for line in r.stdout.splitlines():
    if '\x1b' in line: print('raw line (repr):', repr(line)[:160])
html=list(out.rglob('report.html'))
if html:
    t=html[0].read_text(encoding='utf-8'); print('report.html: ESC bytes', t.count('\x1b'), '| "<script" count', t.lower().count('<script'), '| escaped &lt;script&gt;', t.count('&lt;script&gt;'))
shutil.rmtree(out, ignore_errors=True); src.unlink()
