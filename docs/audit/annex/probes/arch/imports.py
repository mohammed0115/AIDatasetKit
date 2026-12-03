import ast,sys,collections
from pathlib import Path
root=Path(sys.argv[1])/'aidatasetkit'
m=collections.defaultdict(lambda: collections.Counter())
lazy=collections.defaultdict(list)
for p in root.rglob('*.py'):
    rel=p.relative_to(root); comp=rel.parts[0] if len(rel.parts)>1 else rel.stem
    t=ast.parse(p.read_text())
    top=set(id(n) for n in t.body)
    for n in ast.walk(t):
        mods=[]
        if isinstance(n,ast.ImportFrom) and n.module and n.module.startswith('aidatasetkit.'): mods=[n.module]
        elif isinstance(n,ast.Import): mods=[a.name for a in n.names if a.name.startswith('aidatasetkit.')]
        for mod in mods:
            tg=mod.split('.')[1]
            if tg!=comp:
                m[comp][tg]+=1
                if id(n) not in top and not isinstance(n, ast.ImportFrom) or (isinstance(n,ast.ImportFrom) and id(n) not in top):
                    lazy[comp].append((str(rel),n.lineno,mod))
for c in sorted(m): print(c,'->',dict(m[c]))
print('--- non-top-level imports (incl TYPE_CHECKING) ---')
for c in sorted(lazy):
    for x in lazy[c]: print(c,x)
