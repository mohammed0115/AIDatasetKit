"""§14 public API consistency: facade vs module signatures; every __all__ name resolves; facade delegation
targets exist; positional/keyword shape of the facade matches the delegate. Oracle: inspect.signature."""
import importlib, inspect, pkgutil, re
import aidatasetkit
from aidatasetkit import AIDataFacade

bad_all = []
for m in pkgutil.walk_packages(aidatasetkit.__path__, "aidatasetkit."):
    if ".benchmark" in m.name:
        continue
    mod = importlib.import_module(m.name)
    for name in getattr(mod, "__all__", []):
        if not hasattr(mod, name):
            bad_all.append(f"{m.name}.{name}")
print("__all__ names that do not resolve:", bad_all)

rows = []
for name, meth in inspect.getmembers(AIDataFacade, inspect.isfunction):
    if name.startswith("_"):
        continue
    doc = inspect.getdoc(meth) or ""
    m = re.search(r":(?:func|class|meth):`~?([\w.]+)`", doc)
    fsig = inspect.signature(meth)
    kwargs_only = any(p.kind is p.VAR_KEYWORD for p in fsig.parameters.values())
    target = None
    if m:
        path = m.group(1)
        modname, _, attr = path.rpartition(".")
        try:
            target = getattr(importlib.import_module(modname), attr)
        except Exception as e:
            rows.append((name, path, "TARGET_MISSING " + type(e).__name__))
            continue
        try:
            tsig = inspect.signature(target)
        except (TypeError, ValueError):
            tsig = None
        if kwargs_only and tsig is not None:
            rows.append((name, path, f"facade **kwargs -> Any; delegate has {len(tsig.parameters)} typed params; return annotation on facade: {fsig.return_annotation}"))
        else:
            fp = [p for p in fsig.parameters if p != "self"]
            tp = list(tsig.parameters) if tsig else []
            missing = [p for p in tp if p not in fp and p not in ("frame",)]
            if missing:
                rows.append((name, path, f"delegate params not exposed by facade: {missing}"))
print(f"\nfacade public methods: {len([n for n, _ in inspect.getmembers(AIDataFacade, inspect.isfunction) if not n.startswith('_')])}")
print("facade methods with a documented delegate and a shape note:", len(rows))
for r in rows:
    print("  ", r)

# segmentation and trends functions that are documented in __all__ but not reachable from the facade
fac = {n for n, _ in inspect.getmembers(AIDataFacade, inspect.isfunction)}
for pkg in ("aidatasetkit.trends", "aidatasetkit.segmentation", "aidatasetkit.transform", "aidatasetkit.statistics", "aidatasetkit.contracts"):
    mod = importlib.import_module(pkg)
    funcs = [n for n in getattr(mod, "__all__", []) if inspect.isfunction(getattr(mod, n, None))]
    print(f"{pkg}: {len(funcs)} public functions, not on facade: {[f for f in funcs if f not in fac]}")
for pkg, names in {"aidatasetkit.visualization": ["export_csv", "export_excel", "build_dashboard", "export_dashboard_json", "write_markdown_report"],
                   "aidatasetkit.evidence": ["result_payload"]}.items():
    mod = importlib.import_module(pkg)
    print(f"{pkg}: re-exported {[(n, hasattr(mod, n)) for n in names]}")
