"""§14 architecture-boundary coverage. Independent AST scan (all import statements, incl. function-local and
importlib string imports) of aidatasetkit/, compared with the LAYERS / FORBIDDEN_PAIRS literals of
tests/integration/test_architecture_boundaries.py (read with ast.literal_eval, the test is not imported).
Reports: stale/missing LAYERS keys; actual component edges; same-layer edges not pinned by any rule;
component-level cycles (the test checks module-level cycles only); importlib string imports (invisible to the test)."""
import ast, pathlib, re, itertools
ROOT = pathlib.Path(__file__).resolve().parents[5]
PKG = ROOT / "aidatasetkit"
test_src = (ROOT / "tests/integration/test_architecture_boundaries.py").read_text(encoding="utf-8")
tree = ast.parse(test_src)
LAYERS = FORBIDDEN = None
for node in tree.body:
    if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "LAYERS":
        LAYERS = ast.literal_eval(node.value)
    if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "FORBIDDEN_PAIRS":
        FORBIDDEN = set(ast.literal_eval(node.value.args[0]))
components = sorted({p.relative_to(PKG).parts[0] if len(p.relative_to(PKG).parts) > 1 else p.stem for p in PKG.rglob("*.py")} - {"__init__"})
print("real components:", components)
print("LAYERS keys with no package (stale):", sorted(set(LAYERS) - set(components)))
print("packages missing from LAYERS:", sorted(set(components) - set(LAYERS)))
edges, string_imports = {}, []
for p in PKG.rglob("*.py"):
    rel = p.relative_to(PKG)
    comp = rel.parts[0] if len(rel.parts) > 1 else rel.stem
    if comp == "__init__":
        continue
    src = p.read_text(encoding="utf-8")
    for n in ast.walk(ast.parse(src)):
        mods = []
        if isinstance(n, ast.Import):
            mods = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.module:
            mods = [n.module] + ([f"aidatasetkit.{a.name}" for a in n.names] if n.module == "aidatasetkit" else [])
        for m in mods:
            parts = m.split(".")
            if parts[0] == "aidatasetkit" and len(parts) > 1 and parts[1] in components and parts[1] != comp:
                edges.setdefault((comp, parts[1]), set()).add(str(rel))
    for m in re.findall(r"import_module\(\s*[\"'](aidatasetkit\.[\w.]+)", src):
        string_imports.append((str(rel), m))
print("\nactual cross-component edges (importer -> imported : layer_i -> layer_j, rule):")
unpinned_same_layer = []
for (a, b), files in sorted(edges.items()):
    la, lb = LAYERS.get(a), LAYERS.get(b)
    rule = "FORBIDDEN(VIOLATION)" if (a, b) in FORBIDDEN else ("upward(VIOLATION)" if la is not None and lb is not None and lb > la else ("same-layer" if la == lb else "downward"))
    if rule == "same-layer":
        unpinned_same_layer.append((a, b))
    print(f"  {a:14s} -> {b:14s} : {la} -> {lb} : {rule} ({len(files)} file(s))")
print("\nsame-layer edges allowed only because no rule names them:", unpinned_same_layer)
cycles = [(a, b) for (a, b) in edges if (b, a) in edges and a < b]
print("component-level 2-cycles (not checked by the test, which checks module cycles):", cycles)
for a, b in cycles:
    print(f"  {a}->{b}: {sorted(edges[(a, b)])[:4]} | {b}->{a}: {sorted(edges[(b, a)])[:4]}")
print("importlib string imports (invisible to the AST test):", string_imports)
layer4 = [c for c, l in LAYERS.items() if l == 4 and c in components]
uncovered = [(a, b) for a, b in itertools.permutations(layer4, 2) if (a, b) not in FORBIDDEN and (a, b) not in edges]
print(f"\nlayer-4 ordered pairs with no rule and no current edge (future coupling unconstrained): {len(uncovered)} of {len(layer4) * (len(layer4) - 1)}")
evidence_importers = sorted(a for (a, b) in edges if b == "evidence")
print("components importing evidence (test comment: 'Evidence ... is read by none of them'):", evidence_importers)
