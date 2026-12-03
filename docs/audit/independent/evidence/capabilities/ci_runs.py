"""Read-only query of the GitHub Actions runs cited as capability evidence (gh CLI, no writes)."""
import subprocess
RUNS = {"47102610448": "main CI at frozen runtime 14b4003 (G12 seal, cited for G11-12/14/16/17/18/19/20)",
        "47099004100": "G12 candidate CI",
        "36331952431": "G11-12 cited run", "36337340274": "G11-12 cited run (main)",
        "36328760194": "G0-14 full certification matrix", "46716319299": "D-028 main CI"}
for run, why in RUNS.items():
    q = '"\\(.conclusion) sha=\\(.headSha) branch=\\(.headBranch) jobs=\\(.jobs|length) ok=\\([.jobs[]|select(.conclusion=="success")]|length)", (.jobs[]|"  "+.name+" = "+.conclusion)'
    out = subprocess.run(["gh", "run", "view", run, "-R", "mohammed0115/AIDatasetKit", "--json", "conclusion,headSha,headBranch,jobs", "-q", q],
                         capture_output=True, text=True, timeout=60)
    print(f"== run {run}: {why}")
    print((out.stdout or out.stderr).rstrip())
