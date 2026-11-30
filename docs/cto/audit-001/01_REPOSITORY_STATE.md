# 01 — Repository State

## Identity

| Field | Value | Class |
|---|---|---|
| Name | AIDatasetKit | VERIFIED |
| URL | `https://github.com/mohammed0115/AIDatasetKit.git` | VERIFIED |
| Local path | `C:\Users\Lenovo\Desktop\Projects\AIDatasetKit` | VERIFIED |
| Library version | `0.1.0a1` (`pyproject.toml`, `aidatasetkit.__version__`) | VERIFIED |
| License | Apache-2.0 | VERIFIED |

## Git state (2026-11-30)

| Field | Value | Class |
|---|---|---|
| Current branch | `g7-w1-schema-contract` | VERIFIED |
| Current HEAD | `ec6c55912952f39e84848a9711fe6a6932a4a5ee` | VERIFIED |
| Local `main` | `cc748fa13639c4397029661ddcbd9ad7a1413e2b` | VERIFIED |
| Remote `origin/main` | `cc748fa` (matches local after fetch) | VERIFIED |
| Working tree | clean at audit start of report writing | VERIFIED |
| Ahead of origin/main | **7** commits (`0 7` left-right) | VERIFIED |
| Latest tags | **none** | VERIFIED |
| Certified baseline | `cc748fa` — G2-W1 certification docs | VERIFIED |
| Previously claimed candidate HEAD | `ec6c559` — **matches current** | VERIFIED |

### Unmerged development (local tip)

```text
ec6c559 docs(evidence): correct G7-W1 branch tip SHA after pin commit
68f7173 docs(evidence): pin G7-W1 branch tip in the wave report
18fc87a docs(evidence): record G7-W1 SchemaContract local PASS and progress
02bb344 test(contracts): cover SchemaContract codes, policies, CLI, and resources
7fce60e feat(cli): accept --contract for schema checks during audit
18da419 feat(evidence): add schema_contract section and artifact schema 1.6
f34a39f feat(contracts): add SchemaContract package for declared table checks
```

Remote tip does **not** contain `g7-w1-schema-contract` (not pushed).

## Connectivity and permissions

| Check | Result | Class |
|---|---|---|
| `git fetch origin` | Succeeded | VERIFIED |
| `git push` / dry-run | **HTTP 403** — `Permission denied to almoheetdecrate-hash` | VERIFIED |
| `gh` CLI | **Not installed** on this workstation | VERIFIED |
| Live Actions status | **BLOCKED** (no `gh`) | BLOCKED |
| CI workflow definition | `.github/workflows/ci.yml` — Windows+Linux × minimum/reference × extras | VERIFIED |

## Environment used for diagnostics

```text
Python 3.12.16
aidatasetkit 0.1.0a1
pandas 3.0.5
numpy 2.5.2
scikit-learn 1.9.0
OS: Windows 10.0.26200
```

## Package / test scale

| Metric | Count | Class |
|---|---:|---|
| First-party `.py` under `aidatasetkit/` | 108 | VERIFIED |
| Test `.py` files | ~ (tests tree) | VERIFIED |
| Pytest collected | **5032** | VERIFIED |

## Directory tree (top level)

```text
aidatasetkit/   # library packages (cli, contracts, core, evaluation, evidence,
                # facade, ingestion, models, prediction, preprocessing,
                # profiling, statistics, training, visualization)
tests/
docs/           # architecture, roadmap, evidence/, cto/audit-001/ (this audit)
examples/
scripts/
constraints/
.github/workflows/ci.yml
pyproject.toml
README.md
CONTRIBUTING.md
AIDatasetKit_ARCHITECTURE_OVERVIEW.md
```

## Notes on prior references

| Claim | Independent result |
|---|---|
| Baseline `cc748fa` | Confirmed as `main` / `origin/main` |
| Progress 115/232 | Confirmed for certified main (G0 16 + 99 SAT on main-equivalent) |
| Candidate 121/232 | Confirmed only if counting 6 uncertified G7 promotions |
| Push failure 403 | Reproduced |
