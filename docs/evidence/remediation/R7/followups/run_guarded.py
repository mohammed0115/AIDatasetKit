"""R7: run a frozen audit probe with every top-level statement (and every statement directly
inside a top-level for/while/with/if body) wrapped in try/except, so one refusal does not hide
the remaining cases. NOTE: a print that follows a guarded failure may show the previous
result (stale variable); read each "[guard]" line as the verdict for the case above it. Prints '[guard] line N raises Type: msg' where a statement raises.
The probe text is otherwise unchanged except the audit's review-tree path, which is pointed
at this checkout. usage: python run_guarded.py MIRROR_PROBE_PATH  (see run_in_mirror.sh)"""
import ast, pathlib, sys
REPO = pathlib.Path(__file__).resolve().parents[5]
path = pathlib.Path(sys.argv[1]).resolve()
src = path.read_text(encoding="utf-8").replace("/home/mohammed/AIDatasetKit-review", str(REPO))
tree = ast.parse(src)
HANDLER = ast.parse("try:\n    pass\nexcept Exception as _g_e:\n    print(f'[guard] line {0} raises {type(_g_e).__name__}: {str(_g_e)[:160]}')").body[0].handlers[0]

def guard(stmts):
    out = []
    for s in stmts:
        if isinstance(s, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Expr)) and not isinstance(s, ast.Expr):
            out.append(s); continue
        if isinstance(s, (ast.For, ast.While, ast.With, ast.If)):
            s.body = guard(s.body)
            if getattr(s, "orelse", None): s.orelse = guard(s.orelse)
            out.append(s); continue
        h = ast.parse(ast.unparse(HANDLER).replace("{0}", str(s.lineno), 1).join(["try:\n    pass\n", ""])).body[0].handlers[0]
        out.append(ast.Try(body=[s], handlers=[h], orelse=[], finalbody=[]))
    return out

tree.body = guard(tree.body)
ast.fix_missing_locations(tree)
sys.argv = [str(path)]
sys.path.insert(0, str(path.parent))
exec(compile(tree, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
