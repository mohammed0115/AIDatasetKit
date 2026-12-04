"""For each pin in a lock, check that a wheel (or sdist) hash exists in the lock for
Windows x86-64, macOS (arm64 and x86-64), and Linux x86-64, for the given CPython tags."""
import json, re, sys, urllib.request
lock, tags = sys.argv[1], sys.argv[2].split(",")
text = open(lock).read()
blocks = re.split(r"\n(?=[a-z0-9][a-z0-9_.-]*==)", text)
ua = {"User-Agent": "lockcheck/1"}
plats = {"win": r"win_amd64", "mac_arm": r"macosx_\d+_\d+_(arm64|universal2)", "mac_x86": r"macosx_\d+_\d+_(x86_64|universal2|intel)", "linux": r"manylinux.*x86_64"}
problems = 0
for b in blocks:
    m = re.match(r"([a-z0-9][a-z0-9_.-]*)==([^\s;]+)\s*(;[^\\\n]*)?", b)
    if not m: continue
    name, ver, marker = m.group(1), m.group(2), (m.group(3) or "")
    hashes = set(re.findall(r"sha256:([0-9a-f]{64})", b))
    for attempt in range(4):
        try:
            data = json.load(urllib.request.urlopen(urllib.request.Request(f"https://pypi.org/pypi/{name}/{ver}/json", headers=ua), timeout=60))
            break
        except Exception:
            if attempt == 3: raise
    files = [(u["filename"], u["digests"]["sha256"]) for u in data["urls"]]
    missing_files = [f for f, h in files if h not in hashes]
    status = []
    for tag in tags:
        for plat, pat in plats.items():
            if "win32" in marker and plat != "win": continue
            if "sys_platform == 'linux'" in marker and plat != "linux": continue
            ok = any(h in hashes and (re.search(r"py3-none-any|py2.py3-none-any|-none-any", f) or (re.search(rf"-(cp{tag}|abi3|py3)-", f) and re.search(pat, f)) or (re.search(r"-py3-none-", f) and re.search(pat, f))) for f, h in files)
            if not ok: status.append(f"{tag}/{plat}")
    if status or missing_files:
        problems += 1
        print(f"{name}=={ver} uncovered: {status} hashes-not-in-lock: {len(missing_files)}/{len(files)} {marker}")
print(f"checked {sum(1 for b in blocks if re.match(r'[a-z0-9]', b))} pins; with gaps: {problems}")
