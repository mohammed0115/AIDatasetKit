import collections, pathlib
rows = [l.split("\t") for l in pathlib.Path("rows.tsv").read_text().splitlines()]
CATS = ["FUNCTIONAL_DEFECT", "SUSPECTED_FUNCTIONAL_DEFECT", "INCORRECT_ANNOTATION", "THIRD_PARTY_STUB_MISMATCH", "API_CONTRACT_AMBIGUITY", "MAINTAINABILITY_RISK"]
AB = {"FUNCTIONAL_DEFECT": "FD", "SUSPECTED_FUNCTIONAL_DEFECT": "SFD", "INCORRECT_ANNOTATION": "IA", "THIRD_PARTY_STUB_MISMATCH": "TP", "API_CONTRACT_AMBIGUITY": "AC", "MAINTAINABILITY_RISK": "MR"}
esc = lambda s: s.replace("|", "\\|")
out = []
c = collections.Counter(r[4] for r in rows)
out.append("## 1. Summary by category\n\n| Category | Errors | Share |\n|---|---:|---:|")
for k in CATS: out.append(f"| {k} | {c[k]} | {100*c[k]/len(rows):.1f}% |")
out.append(f"| **Total** | **{len(rows)}** | 100% |\n")
out.append("## 2. Summary by file\n\nAbbreviations: FD functional defect, SFD suspected, IA incorrect annotation, TP third-party stub mismatch, AC API contract ambiguity, MR maintainability risk.\n")
out.append("| File | Total | FD | SFD | IA | TP | AC | MR |\n|---|---:|---:|---:|---:|---:|---:|---:|")
byf = collections.defaultdict(collections.Counter)
for r in rows: byf[r[0]][r[4]] += 1
for f in sorted(byf, key=lambda f: (-sum(byf[f].values()), f)):
    cc = byf[f]; out.append(f"| `{f}` | {sum(cc.values())} | " + " | ".join(str(cc[k] or "") for k in CATS) + " |")
out.append(f"| **31 files** | **{len(rows)}** | " + " | ".join(f"**{c[k]}**" for k in CATS) + " |\n")
out.append("## 3. All 112 errors\n\nOrder matches `mypy_full.txt`. `file:line` is relative to `aidatasetkit/`.\n")
out.append("| n | file:line | code | message (short) | category | rationale | proposed fix (smallest correct) | fix risk |\n|---:|---|---|---|---|---|---|---|")
for i, (f, l, code, msg, cat, why, fix, risk) in enumerate(rows, 1):
    m = msg if len(msg) <= 110 else msg[:107] + "..."
    out.append(f"| {i} | `{f.removeprefix('aidatasetkit/')}:{l}` | {code} | {esc(m)} | {AB[cat]} | {esc(why)} | {esc(fix)} | {risk} |")
pathlib.Path("tables.md").write_text("\n".join(out) + "\n")
