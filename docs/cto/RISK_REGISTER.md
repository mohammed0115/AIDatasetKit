# Risk Register

```text
DOCUMENT = RISK_REGISTER
UPDATED  = 2026-12-03
```

| ID | Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|---|
| R-001 | Push/CI remains blocked → G7-W1 never seals | Low | High | **CLOSED** — merged + certified on main `4d24109` | PO |
| R-002 | Parallel waves collide on evidence schema / facade / CLI | Medium | High | Freeze shared contracts; branch ownership; integration order | CTO |
| R-003 | Scope creep expands 232 denominator | Medium | High | Extension proposal required; no silent additions | CTO + PO |
| R-004 | Custom transform engine duplicates preprocessing | Medium | High | G3 reuses contracts/fingerprints; no model-path duplication | Eng |
| R-005 | Unsafe expression evaluation in derived columns | Medium | Critical | Declared ops only; never `eval`/`exec` | Eng + Sec |
| R-006 | Silent coercion / silent row drop in cleaning | Medium | High | Explicit policies; evidence for every discard | Eng |
| R-007 | Join Cartesian / row explosion | Medium | Critical | Explicit keys, cardinality checks, resource limits | Eng |
| R-008 | YAML/XML/SQL ingestion attacks | Medium | Critical | Safe loaders; no XXE; parameterized SQL; no auto-connect | Sec |
| R-009 | Model persistence without trusted-load policy | Low | Critical | Defer until approved + security policy | CTO |
| R-010 | Optional ML deps (XGB/LGBM/CatBoost) pull scope | Medium | Medium | Extension proposal only | CTO + PO |
| R-011 | Performance claims without hardware evidence | Medium | Medium | G11 benchmarks with recorded environment | QA |
| R-012 | Masari-specific logic leaks into core | Low | High | Public API only; Scenario H external | Arch |
| R-013 | Privacy leakage in default reports | Medium | High | Bounded examples; no raw PII defaults | Sec |
| R-014 | Weakening tests to pass gates | Low | Critical | Forbidden by directive; reject such PRs | CTO |
| R-015 | Goldens / training behavior drift during G3 | Medium | High | Hard stop if preprocessing/training/Golden change without auth | Eng |
| R-016 | G3 rebase onto post-G7 main | Low | Medium | **CLOSED** — G3 merged+certified on `7140c59` | Eng |
| R-017 | Second join engine in G5/G7 duplicating G3-11 | Medium | High | Mandate `apply_join` reuse; G7-W2/W3 builds on foundation | CTO |
| R-018 | Silent reorder of PO sequence G5 vs G7-W2 | Medium | Medium | **MITIGATED** — G5 certified; G7-W2 awaits explicit GO | PO |
| R-019 | Unbounded/default-permissive backtest walk-forward | Medium | High | **MITIGATED (CTO-019)** — early horizon gate; max_backtest_origins=2000; max_backtest_evaluations=50000 | Eng |
| R-020 | Premature G7-W2 start without G5 seal | Low | Medium | **CLOSED** — G7 certified CTO-022 | CTO |
| R-021 | Parallel G1/G4/G6/G8 edits collide on Facade/exports | Low | High | **MITIGATED** — D-028 sealed via ownership freeze + isolated `d028-impl` worktree | CTO + Eng |
| R-022 | Treating discovery candidates as verified joins | Medium | High | **MITIGATED** — candidate≠verified; no auto-join | Eng |
| R-023 | G9 embeds autonomous agent / LLM providers in library | Low | Critical | **MITIGATED** — G9 certified offline; provenance `external_ai_calls=false` | CTO + Arch |
| R-024 | G9 artifact growth unbounded / PII leakage in new sections | Low | High | **MITIGATED** — ContextLimits + early omit + redaction + viz integrity notes | Eng + Sec |
| R-025 | G10 weakens gates to close residuals quickly | Medium | Critical | Controlled waves + freeze shared contracts; no gate weakening | CTO |
| R-026 | Treating library ContextLimits as multi-tenant SaaS guarantee | Medium | High | Document trust boundary; app-level isolation remains outside library | Arch + Sec |
| R-027 | Whole-package mypy baseline debt (112 errors / 31 files) treated as zero-error type safety | Medium | High | **ACCEPTED DEBT (CTO-032)** — ratchet (`scripts/mypy_ratchet.py` + `scripts/mypy_baseline.txt`); G11 modules carry 0 baseline debt; full classification deferred to post-G12 independent audit; no blanket first-party ignores | CTO + Eng |
| R-028 | Over-claiming chunked profiling / transform memory reduction from small RSS deltas | Medium | Medium | **DISCLOSED (CTO-032 Gate B)** — file-profile and in-memory transform comparisons recorded honestly; no out-of-core claim for already-materialized frames; no invented SLA | QA + Eng |
| R-029 | Treating cooperative deadlines as hard cancellation, chunking as out-of-core, or single-repetition / measured-workload benchmarks as a production SLA | Medium | High | **DISCLOSED (G11 seal)** — limitations recorded in G11_FINAL_CERTIFICATION_SEAL.md; no universal SLA claimed | CTO + QA |
| R-030 | Competing legacy implementation (`g2-w2-text-summary` @ `25af97e`) merged over certified G2-W2 / schema 1.6 | Low | High | **CONTROLLED (D-042)** — NO-GO merge; P14 inspects for genuinely missing capability only | CTO |
| R-031 | Reading 232/232 functional certification as production readiness or zero defects | Medium | High | **DISCLOSED (CTO-035)** — separate tracks A–F reported; P14/validation/remediation/P15 pending | CTO |
| R-032 | Over-reading G12 benchmarks (e.g. multi-dataset case as million-row join/discovery performance) | Medium | Medium | **DISCLOSED** — scope stated in G12 seal and W4 report; no SLA | QA + Eng |
| R-033 | Callers outside guarded G12 paths hit DEF-G12-001/002 (silent zero) | Medium | High | **OPEN → P14/remediation**; guarded paths documented | CTO + Eng |
