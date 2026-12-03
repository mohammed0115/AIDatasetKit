import ast,sys
from pathlib import Path
out=[]
for p in Path(sys.argv[1],'aidatasetkit').rglob('*.py'):
    t=ast.parse(p.read_text())
    for n in ast.walk(t):
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):
            L=n.end_lineno-n.lineno+1
            if L>=120: out.append((L,f"{p.relative_to(sys.argv[1])}:{n.lineno} {n.name}"))
for L,s in sorted(out,reverse=True): print(L,s)
