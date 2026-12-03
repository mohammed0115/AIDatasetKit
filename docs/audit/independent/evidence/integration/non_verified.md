| G0-0 | Pre-state and baseline | NONE | INSUFFICIENT_EVIDENCE | CTO_RULING | historical owner-machine hash; documentary evidence only |
| G1-04 | XLSX | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by SEC-001;SEC-002 (highest P1) |
| G1-06 | Parquet | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by SEC-018 (highest P1) |
| G1-07 | Feather / Arrow tables | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by SEC-018 (highest P1) |
| G1-10 | XML | AFFECTED_COMPONENT | SUSPENSION_RECOMMENDED | SUSPEND | TD-MYPY-002;SEC-004: limit enforced but refusal is a builtin TypeError; XML parsed whole before the record limit |
| G1-11 | YAML | AFFECTED_COMPONENT | SUSPENSION_RECOMMENDED | SUSPEND | TD-MYPY-002;TD-MYPY-003: limit enforced but refusal is a builtin TypeError; YAML off-by-one |
| G1-24 | Excel sheets | DOWNSTREAM_CONSUMER | VERIFIED | RETAIN | consumer of the xlsx reader affected by SEC-001 |
| G1-26 | Resource limits (size, rows, columns) | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by SEC-001;SEC-002;SEC-018 (highest P1) |
| G3-11 | Joins and merges | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NEW-TYPE-001 (highest P1) |
| G3-12 | Group-by | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by DEF-G12-002;NEW-CAP-003 (highest P2) |
| G3-13 | Aggregation | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-006;DEF-G12-002 (highest P1) |
| G3-14 | Pivot / reshape | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by SEC-003;DEF-G12-002 (highest P1) |
| G3-17 | Transformation history (lineage) | OPTIONAL_PATH_DEFECT | SUSPENSION_RECOMMENDED | SUSPEND | ARCH-001: optional CLI path of the capability is fully broken (Python lineage API works) |
| G4-07 | Categorical association (contingency, chi-square, Cramér's V | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-001 (highest P1) |
| G4-08 | Multivariate summaries | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-014 (highest P2) |
| G4-09 | Statistical comparison tests (t, Mann-Whitney, ...) | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-011 (highest P2) |
| G5-01 | Period-over-period comparison | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-005;NUM-008 (highest P1) |
| G5-02 | Absolute change | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-010 (highest P2) |
| G5-03 | Percentage change | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-010 (highest P2) |
| G5-06 | Time aggregation (resample) | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-009;NUM-006;DEF-G12-002 (highest P1) |
| G5-07 | Trend detection | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-003;NUM-002 (highest P1) |
| G5-08 | Anomaly candidates in time | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-012 (highest P2) |
| G5-09 | Seasonality indicators | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-003 (highest P1) |
| G5-11 | Segment A vs B | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NEW-NUMOTHER-002 (highest P2) |
| G5-12 | Before vs after | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-008 (highest P1) |
| G5-13 | Actual vs target | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-008 (highest P1) |
| G5-15 | Forecasting | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NEW-CAP-002;NUM-004 (highest P2) |
| G6-10 | Weighted metrics | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-016 (highest P2) |
| G6-11 | Composite metrics | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-017 (highest P2) |
| G6-12 | Deterministic scoring primitives | ACCEPTED_DOCUMENTED_LIMITATION | DOCUMENTED_LIMITATION | RETAIN | DEF-G12-001 disclosed in limitations.md + D-045 |
| G7-01 | Joins | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NEW-TYPE-001 (highest P1) |
| G7-08 | Relationship discovery | DOWNSTREAM_CONSUMER | VERIFIED | RETAIN | AI-001 mislabel happens downstream of discovery; discovery itself candidate-only |
| G7-09 | Cross-dataset aggregation | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NEW-NUMOTHER-001;NUM-006;NUM-007;DEF-G12-002 (highest P1) |
| G9-01 | One structured artifact for a dataset | AFFECTED_COMPONENT | SUSPENSION_RECOMMENDED | SUSPEND | AI-001;AI-006: generic context builder labels candidates verified_relationship (truth-class sub-claim of the G9 seal) |
| G9-02 | Bounded size | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by TD-MYPY-004 (highest P2) |
| G9-08 | Raw sensitive data excluded by default | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by AI-002 (highest P1) |
| G10-09 | Single error hierarchy | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by ARCH-002 (highest P2) |
| G10-14 | Resource-limit error | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by TD-MYPY-002 (highest P2) |
| G10-16 | Internal-error classification | DOWNSTREAM_CONSUMER | VERIFIED | RETAIN | ARCH-002 builtin errors classified as InternalError |
| G10-23 | Oversized inputs | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by SEC-002;SEC-018 (highest P1) |
| G11-07 | Chunking | ACCEPTED_DOCUMENTED_LIMITATION | DOCUMENTED_LIMITATION | RETAIN | in-memory chunking, disclosed (R-028); PERF-002 |
| G11-09 | Timeouts / resource limits | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NEW-TYPE-001;SEC-003 (highest P1) |
| G11-20 | Type checking | ACCEPTED_DOCUMENTED_LIMITATION | DOCUMENTED_LIMITATION | RETAIN | type-check ratchet holds at 112; debt disclosed |
| G12-02 | Q2 History and pattern discovery | DOWNSTREAM_CONSUMER | VERIFIED | RETAIN | NUM-002 (detect_trend engine, P2) |
| G12-03 | Q3 Successful vs unsuccessful comparison | DOWNSTREAM_CONSUMER | VERIFIED | RETAIN | NUM-001 (association engine); G12-03 scenario uses verified Mann-Whitney |
| G12-05 | Q5 Deterministic scoring inputs without an LLM | DOWNSTREAM_CONSUMER | VERIFIED | RETAIN | DEF-G12-001 guarded on the G12-05 path |
| G12-06 | Q6 Revenue, cost, margin trends | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by NUM-009 (highest P1) |
| G12-08 | Q8 Content performance | DOWNSTREAM_CONSUMER | VERIFIED | RETAIN | NUM-002 (detect_trend engine, P2) |
| G12-09 | Q9 Charts and reports for a command centre | DOWNSTREAM_CONSUMER | VERIFIED | RETAIN | NEW-PRIV-002 claim gap (labels exported in clear) |
| G12-10 | Q10 AI-ready structured context | DIRECT_FAILED_CRITERION | FAILED | SUSPEND | direct failure by AI-002 (highest P1) |
| G12-13 | Q13 Several datasets safely | DOWNSTREAM_CONSUMER | VERIFIED | RETAIN | AI-002 via **sections; AI-001 entry point correct; NEW-PRIV-001 edge case |
