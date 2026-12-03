"""Render INDEPENDENT_DEFECT_REGISTER.md tables from FINDING_RECONCILIATION.csv."""
import csv, pathlib
OUT = pathlib.Path(__file__).resolve().parents[2]
rows = list(csv.DictReader((OUT / "FINDING_RECONCILIATION.csv").open(encoding="utf-8")))
def short(s, n=170):
    s = " ".join((s or "").split()).replace("|", "/")
    return s if len(s) <= n else s[: n - 1] + "…"
def table(sel):
    out = ["| ID | Origin | Verdict | Blocking | Capabilities | Actual (independent reproduction) | Evidence |",
           "|---|---|---|---|---|---|---|"]
    for r in sel:
        out.append(f'| {r["finding_id"]} | {r["origin"]} ({r["original_severity"]}) | {r["verdict"]} | {r["release_blocking"]} | '
                   f'{r["affected_capabilities"].replace(";", ", ")} | {short(r["actual"])} | `evidence/{short(r["evidence_script"], 80)}` |')
    return "\n".join(out)
parts = []
for sev in ("P1", "P2", "P3"):
    sel = [r for r in rows if r["category"] == "OPEN_DEFECT" and r["proposed_severity"] == sev]
    parts.append(f"## {sev}: open ({len(sel)})\n\n" + table(sel))
for cat, title in (("ACCEPTED_LIMITATION", "Accepted limitations / decision records (not counted)"),
                   ("DUPLICATE", "Duplicates (not counted)"), ("NOT_A_DEFECT", "Not a defect")):
    sel = [r for r in rows if r["category"] == cat]
    lines = [f"## {title} ({len(sel)})", ""]
    for r in sel:
        d = f' = {r["duplicate_of"]}' if r["duplicate_of"] else ""
        lines.append(f'- **{r["finding_id"]}**{d}: {r["verdict"]}, {r["proposed_severity"]}. {short(r["notes"], 220)}')
    parts.append("\n".join(lines))
(pathlib.Path(__file__).resolve().parent / "register_tables.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
print("ok", len(rows))
