"""Enumerate every reference to result_payload / _redact_mapping in the review worktree (ast + text)."""
import ast, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[5]
for top in ("aidatasetkit", "tests", "examples", "scripts", "docs"):
    base = ROOT / top
    if not base.exists():
        continue
    for f in sorted(base.rglob("*")):
        if f.suffix not in (".py", ".md") or "independent" in f.parts or "audit" in f.parts:
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            for sym in ("result_payload", "_redact_mapping"):
                if sym in line:
                    print(f"{f.relative_to(ROOT)}:{i}: [{sym}] {line.strip()[:110]}")
# call sites inside the runtime only (ast)
calls = []
for f in sorted((ROOT / "aidatasetkit").rglob("*.py")):
    for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Call):
            fn = n.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
            if name in ("result_payload", "_redact_mapping", "build_analytical_context"):
                calls.append(f"{f.relative_to(ROOT)}:{n.lineno}: calls {name}")
print("\nRUNTIME CALL SITES:"); print("\n".join(calls))
