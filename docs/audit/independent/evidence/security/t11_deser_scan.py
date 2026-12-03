# SEC-014 tripwire coverage; C1/C29 absence of unsafe deserialisation, dynamic code, shell, network, credentials (grep + AST).
import sys, os, re, ast
sys.path.insert(0, os.getcwd())
from pathlib import Path
from aidatasetkit.security.offline import scan_package_for_forbidden_patterns
PKG=Path('/home/mohammed/AIDatasetKit-review/aidatasetkit')
print('scanner on real package:', scan_package_for_forbidden_patterns(PKG))
F=Path(os.getcwd())/'_fixtures'/'fakepkg'; F.mkdir(parents=True, exist_ok=True)
cases={
 'read_pickle':'import pandas as pd\npd.read_pickle("x")\n',
 'np_load':'import numpy as np\nnp.load("x", allow_pickle=True)\n',
 'getattr_eval':'import builtins\ngetattr(builtins,"ev"+"al")("1")\n',
 'importlib_pickle':'import importlib\nimportlib.import_module("pick"+"le")\n',
 'compile':'compile("1","f","eval")\n',
 'shell_true':'import subprocess\nsubprocess.run("ls", shell=True)\n',
 'minidom':'import xml.dom.minidom\n',
 'joblib':'import joblib\njoblib.load("m")\n',
 'torch_load':'import torch\ntorch.load("m")\n',
 'marshal':'import marshal\nmarshal.loads(b"")\n',
 'dill':'import dill\n',
 'os_system':'import os\nos.system("ls")\n',
 'from_pickle_alias':'from pickle import loads as L\nL(b"")\n',
 'builtins_exec':'import builtins\nbuiltins.exec("1")\n',
 'yaml_load':'import yaml\nyaml.load("a")\n',
 'eval_plain':'eval("1")\n',
}
for k,v in cases.items(): (F/f'{k}.py').write_text(v)
hits=scan_package_for_forbidden_patterns(F)
flagged={Path(h.split(':')[0]).stem for h in hits}
for k in cases: print(f'  {k:18s} flagged={k in flagged}')
print(f'fakepkg: {len(flagged)}/{len(cases)} patterns flagged')
for p in F.iterdir(): p.unlink()
F.rmdir()
# independent AST/grep sweep of the runtime
pat={'pickle/joblib/dill/marshal/shelve/torch':r'\b(pickle|cPickle|joblib|dill|cloudpickle|marshal|shelve|torch)\b',
     'eval/exec/compile/__import__':r'(?<![\w.])(eval|exec|compile|__import__)\s*\(',
     'yaml.load/unsafe_load':r'yaml\.(load|unsafe_load|full_load)\b',
     'np.load/read_pickle':r'(np|numpy)\.load\s*\(|read_pickle',
     'shell=True/os.system/popen':r'shell\s*=\s*True|os\.system\s*\(|os\.popen\s*\(',
     'network':r'^\s*(import|from)\s+(socket|urllib|requests|httpx|aiohttp|http\.client)\b',
     'credentials (password/secret/token=)':r'(?i)(password|passwd|secret|api_key|apikey|token)\s*=\s*["\'][^"\']+["\']',
     'tempfile usage':r'tempfile\.|mkdtemp|NamedTemporaryFile|mkstemp',
     'subprocess':r'\bsubprocess\b'}
for name,rx in pat.items():
    hits=[]
    for p in sorted(PKG.rglob('*.py')):
        for i,line in enumerate(p.read_text(encoding='utf-8').splitlines(),1):
            if re.search(rx,line,re.M):
                s=line.strip()
                if name.startswith('eval') and ('re.compile' in s): continue
                hits.append(f'{p.relative_to(PKG.parent)}:{i}: {s[:90]}')
    print(f'== {name}: {len(hits)} hit(s)')
    for h in hits[:12]: print('   ',h)
