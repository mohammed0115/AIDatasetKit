"""Mechanical check of the 232 capability rows (CTO-036 §12).

For every row of docs/audit/CAPABILITY_VERIFICATION.csv (16 G0 + 216 applicable):
  * implementation symbols named in the register exist in aidatasetkit/ at HEAD;
  * module paths named in the register exist;
  * every cited test file / node id resolves at HEAD (git ls-files);
  * at least one resolved test file mentions at least one implementation symbol;
  * cited docs/evidence artifacts exist.
Cross-check: the 216 non-G0 rows match docs/cto/CAPABILITY_MATRIX.csv (ID, requirement, tests).
Output: cap_check.json (consumed by build_status.py) and a human summary on stdout.
Oracle: plain text search over the tree; nothing is imported from aidatasetkit.
"""
import csv, json, pathlib, re, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[5]
HERE = pathlib.Path(__file__).resolve().parent
files = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True).stdout.split()
pkg_files = [f for f in files if f.startswith("aidatasetkit/") and f.endswith(".py")]
test_files = [f for f in files if f.startswith("tests/") and f.endswith(".py")]
pkg_src = {f: (ROOT / f).read_text(encoding="utf-8") for f in pkg_files}
test_src = {f: (ROOT / f).read_text(encoding="utf-8") for f in test_files}
all_pkg = "\n".join(pkg_src.values())

STOP = {"G1_W1", "D_028", "not_out_of_core", "csv", "utf_8"}
def symbols(text):
    out = []
    for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        if tok in STOP or re.fullmatch(r"[GD]\d+.*|W\d+.*|CTO.*|R_\d+", tok):
            continue
        if len(tok) < 4:
            continue
        if "_" in tok.strip("_") or re.search(r"[a-z][A-Z]", tok) or tok.isupper() and "_" in tok:
            out.append(tok.strip("."))
    return list(dict.fromkeys(out))

def defined(sym):
    pat = re.compile(rf"(?m)^\s*(?:def|class|async def)\s+{re.escape(sym)}\b|^\s*{re.escape(sym)}\s*[:=]|\b{re.escape(sym)}\s*=|[\"']{re.escape(sym)}[\"']")
    return bool(pat.search(all_pkg))

def resolve_tests(text):
    found, missing, nodes = [], [], []
    for tok in re.findall(r"[\w/]*test_[\w]+\.py(?:::[\w]+)*|::[\w]+|\bTest[A-Z]\w+|\btest_\w+", text):
        if ".py" in tok:
            path, *node = tok.split("::")
            base = path.split("/")[-1]
            hits = [f for f in test_files if f == path or f.endswith("/" + base)]
            if hits:
                found += hits
                nodes += [(hits[0], n) for n in node]
            else:
                missing.append(tok)
        else:
            name = tok.strip(":")
            hits = [f for f in test_files if f.endswith("/" + name + ".py")]
            if hits:
                found += hits
                continue
            holders = [f for f, s in test_src.items() if re.search(rf"(?:def|class)\s+{re.escape(name)}\b", s)]
            if holders:
                found += holders[:3]
                nodes += [(holders[0], name)]
            else:
                missing.append(name)
    return list(dict.fromkeys(found)), list(dict.fromkeys(missing)), nodes

ver = list(csv.DictReader(open(ROOT / "docs/audit/CAPABILITY_VERIFICATION.csv", encoding="utf-8")))
mat = {r["ID"]: r for r in csv.DictReader(open(ROOT / "docs/cto/CAPABILITY_MATRIX.csv", encoding="utf-8"))}
res = {}
mismatch = []
for r in ver:
    cid = r["ID"]
    if not cid.startswith("G0-"):
        m = mat.get(cid)
        if m is None or m["Tests"] != r["Tests"] or m["CurrentStatus"] != "VERIFIED_COMPLETE":
            mismatch.append(cid)
    syms = symbols(r["Implementation"])
    syms_def = [s for s in syms if defined(s)]
    syms_undef = [s for s in syms if s not in syms_def]
    mod_paths = re.findall(r"[\w/]+\.py", r["Implementation"])
    mod_missing = [p for p in mod_paths if not any(f.endswith(p) for f in files)]
    tfound, tmissing, nodes = resolve_tests(r["Tests"])
    nodes_missing = [f"{f}::{n}" for f, n in nodes if not re.search(rf"(?:def|class)\s+{re.escape(n)}\b", test_src.get(f, ""))]
    mentions = sorted({s for s in syms_def for f in tfound if re.search(rf"\b{re.escape(s)}\b", test_src[f])})
    ev_paths = re.findall(r"(?:docs/evidence/|artifacts/)[\w./-]+|G\d+_[A-Z0-9_]+\.md", r["Tests"] + " " + r["Evidence"])
    ev_missing = []
    for p in ev_paths:
        p = p.rstrip(".;,")
        if not any(f.endswith(p) for f in files):
            ev_missing.append(p)
    res[cid] = dict(symbols_defined=syms_def, symbols_undefined=syms_undef, module_paths_missing=mod_missing,
                    tests_resolved=tfound, tests_unresolved=tmissing, nodes_missing=nodes_missing,
                    tests_mention_symbols=mentions, evidence_missing=ev_missing)
json.dump(res, open(HERE / "cap_check.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("rows", len(ver), "G0", sum(1 for r in ver if r["ID"].startswith("G0-")))
print("register vs CTO matrix mismatches:", mismatch)
print("matrix rows not in verification CSV:", sorted(set(mat) - {r['ID'] for r in ver}), "statuses:", sorted({mat[i]['CurrentStatus'] for i in set(mat) - {r['ID'] for r in ver}}))
for cid, x in res.items():
    flags = []
    if not x["tests_resolved"]: flags.append("NO_TEST_FILE")
    if x["tests_unresolved"]: flags.append("unresolved=" + ",".join(x["tests_unresolved"]))
    if x["nodes_missing"]: flags.append("missing_nodes=" + ",".join(x["nodes_missing"]))
    if x["module_paths_missing"]: flags.append("missing_modules=" + ",".join(x["module_paths_missing"]))
    if x["symbols_undefined"]: flags.append("undef_syms=" + ",".join(x["symbols_undefined"]))
    if x["tests_resolved"] and x["symbols_defined"] and not x["tests_mention_symbols"]: flags.append("TESTS_DO_NOT_NAME_SYMBOL")
    if x["evidence_missing"]: flags.append("missing_evidence=" + ",".join(x["evidence_missing"]))
    if flags: print(cid, "|", "; ".join(flags))
