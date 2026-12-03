# SEC-011, SEC-012, SEC-013 + C16/C18 positive traversal checks. Works in _fixtures/pub (removed at end).
import sys, os, json, shutil
sys.path.insert(0, os.getcwd())
from common import *
from pathlib import Path
from aidatasetkit.evidence import publish_run, read_current
W=Path(os.getcwd())/'_fixtures'/'pub'; shutil.rmtree(W, ignore_errors=True); W.mkdir()
o=W/'out'
for bad in ['../escape.txt','/etc/x','.hidden','a/b','manifest.json','CURRENT\x00','..','a\\..\\b','audit.json\n']:
    attempt(f'publish name {bad!r}', lambda: sorted(publish_run(o,{bad:'x'}).contents))
print('escape file created:', (W/'escape.txt').exists())
# SEC-012: pre-planted runs/ symlink
outside=W/'outside'; outside.mkdir(); o2=W/'out2'; o2.mkdir(); os.symlink(outside, o2/'runs')
attempt('SEC-012 publish with runs/ -> ../outside', lambda: publish_run(o2,{'audit.json':'{}'}).run_id[:20])
print('   files under outside/:', len([p for p in outside.rglob('*')]))
o2b=W/'out2b'; o2b.mkdir(); os.symlink(outside, o2b/'.staging')
attempt('SEC-012 publish with .staging/ -> ../outside', lambda: publish_run(o2b,{'audit.json':'{}'}).run_id[:20])
# C18: CURRENT with traversal run id
o3=W/'out3'; o3.mkdir(); (o3/'CURRENT').write_text(json.dumps({'run_id':'../../outside','manifest_sha256':'0'}))
attempt('C18 read_current traversal run_id', lambda: read_current(o3))
# SEC-011a: member symlinked to a readable file with a precomputed digest
o5=W/'out5'; secret=W/'secret.txt'; secret.write_text('TOP-SECRET-CANARY\n')
r5=publish_run(o5,{'audit.json':secret.read_bytes()}); d5=o5/'runs'/r5.run_id
(d5/'audit.json').unlink(); os.symlink(secret, d5/'audit.json')
attempt('SEC-011 read_current, audit.json symlinked outside', lambda: read_current(o5).contents['audit.json'])
# SEC-011b: member symlinked to /dev/zero (bounded by ulimit -v 2GB)
o4=W/'out4'; r4=publish_run(o4,{'audit.json':'{}'}); d4=o4/'runs'/r4.run_id
(d4/'audit.json').unlink(); os.symlink('/dev/zero', d4/'audit.json')
attempt('SEC-011 read_current, audit.json -> /dev/zero', lambda: read_current(o4).run_id)
# SEC-011c: manifest symlinked: reader reads it before any size check
o6=W/'out6'; r6=publish_run(o6,{'audit.json':'{}'}); d6=o6/'runs'/r6.run_id
(d6/'manifest.json').unlink(); os.symlink('/dev/zero', d6/'manifest.json')
attempt('SEC-011 read_current, manifest.json -> /dev/zero', lambda: read_current(o6).run_id)
# SEC-013 newline name read back
o7=W/'out7'
attempt('SEC-013 publish {"audit.json\\n"} then read back', lambda: sorted(read_current((publish_run(o7,{'audit.json\n':'x'}), o7)[1]).contents))
print('   on-disk names:', [repr(p.name) for p in next((o7/'runs').iterdir()).iterdir()])
shutil.rmtree(W)
