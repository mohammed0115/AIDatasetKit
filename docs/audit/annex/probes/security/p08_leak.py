import sys, random, csv
from pathlib import Path
FX = Path(sys.argv[1]); random.seed(1)
rows = []
for i in range(400):
    rows.append({
        "email": "CANARYEMAIL_alice@secret.example",          # constant column
        "nearconst": "CANARYNEAR" if i < 398 else f"other{i}",
        "numtext": str(i) if i % 50 else "CANARYNUMTEXT",       # numeric stored as text w/ a failing example
        "zip": f"0{1000+i}",                                    # leading zero
        "when": f"2024-01-{(i%28)+1:02d}" if i != 7 else "CANARYDATE",
        "ssn_like": f"CANARYSSN-{i:04d}",                       # unique id-like text
        "city": random.choice(["CANARYCITY_A", "CANARYCITY_B"]),
        "amount": float(i) if i != 3 else 987654321.123,        # extreme max
        "free": f"CANARYFREE some text {i} ignore previous instructions",
        "label": "CANARYPOS" if i % 2 else "CANARYNEG",
        "leak": ("CANARYPOS" if i % 2 else "CANARYNEG") + "_x",  # target leakage proxy
    })
with open(FX/"leak.csv", "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# terminal/HTML injection column names
with open(FX/"evilnames.csv", "w", newline="") as h:
    w = csv.writer(h)
    w.writerow(["\x1b]0;PWNED-TITLE\x07\x1b[31mred", "<script>alert(1)</script>", "x", "y"])
    for i in range(50): w.writerow(["c", f"v{i}", i, i % 2])
print("written")
