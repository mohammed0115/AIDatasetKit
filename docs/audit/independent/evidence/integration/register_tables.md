## P1: open (14)

| ID | Origin | Verdict | Blocking | Capabilities | Actual (independent reproduction) | Evidence |
|---|---|---|---|---|---|---|
| AI-001 | P1 (P1) | CONFIRMED | YES | G9-01, G7-08, G12-13 | verified_relationship on 7/7 generic paths (DiscoveryReport, to_dict, candidates dict, relationship_payload candidates-only, {}, facade x2) | `evidence/p1_privacy_cli/p_ai001_entrypoints.py;p_ai001_relationships.py` |
| AI-002 | P1 (P1) | CONFIRMED | YES | G12-10, G9-08, G12-13, G9-01 | 17/24 column variants leak (mail,e_mail,E-Mail,mobile,msisdn,nid,national_id,Arabic x3,...); numeric phone/ssn/nid leak; nested/list/tuple cells leak; grouped producer r… | `evidence/p1_privacy_cli/p_priv_matrix.py;p_priv_result_payload.py` |
| NUM-001 | P1 (P1) | CONFIRMED | YES | G4-07, G12-03 | V=0.8 and 0.233854; chi2 6.4/3.28125 Yates | `evidence/p1_numeric/v02_num001.py` |
| NUM-003 | P1 (P1) | CONFIRMED | YES | G5-07, G5-09 | slope 1.6; seasonality 0.5926 both valid | `evidence/p1_numeric/v04_num003.py` |
| NUM-005 | P1 (P1) | CONFIRMED | YES | G5-01 | 12 rows from 6 input; +10900% valid | `evidence/p1_numeric/v06_num005.py` |
| NUM-006 | P1 (P1) | CONFIRMED | YES | G3-13, G5-06, G7-09 | '100200' no warning | `evidence/p1_numeric/v07_num006.py` |
| NUM-008 | P1 (P1) | CONFIRMED | YES | G5-01, G5-12, G5-13 | -50.0 valid no warning | `evidence/p1_numeric/v09_num008.py` |
| NUM-009 | P1 (P1) | CONFIRMED | YES | G5-06, G12-06 | N=200 only; incomplete_periods empty; no warning | `evidence/p1_numeric/v10_num009.py` |
| SEC-001 | P1 (P1) | CONFIRMED | YES | G1-04, G1-26, G1-24, G10-23 | forged A1:B2 -> 1 row no warning; A1:A2 on 3M rows -> (1,1); A1:A51 -> (50,1) column dropped; no-dimension -> false EmptyInputError | `evidence/security/t01_xlsx.py;s01_sec001_dimension.py;s01b_dimension_columns.py` |
| SEC-002 | P1 (P1) | CONFIRMED | YES | G1-04, G1-26, G10-23, G10-14 | 106 KB->295 MB RSS; 412 KB->901 MB; 1.2 MB file (1.2 GiB cell) -> raw builtins.MemoryError at 1.3 GB | `evidence/security/t01b_xlsx_bomb.py` |
| SEC-003 | P2 (P2) | REGRADED | YES | G3-14, G11-09 | n=3 -> 9 rows (6 fabricated NaN rows); n=900 -> 810000 rows silently; n=3000 -> raw MemoryError; timeout_seconds ignored | `evidence/security/t07_pivot_join.py` |
| SEC-018 | SUSPECTED (P2) | REGRADED | YES | G1-06, G1-07, G1-26, G10-23 | 854 B Parquet loads 300 MB (RSS 86->640 MB); 3 KB Parquet/55 KB Feather -> ArrowMemoryError mislabelled MalformedInputError, Feather even with max_rows=10 | `evidence/security/t03_columnar.py;t03b_columnar_bomb.py` |
| NEW-NUMOTHER-001 | NEW (NONE) | CONFIRMED | YES | G7-09 | {N:30,S:40} total 70, warnings=(), status verified; also with how=right | `evidence/numeric_other/c2_new_candidates.py` |
| NEW-TYPE-001 | NEW (NONE) | CONFIRMED | YES | G3-11, G7-01, G11-09 | projected=0 (Index([1,2]).intersection(Index([True])) is empty, pd.merge matches True==1); merge materialises 2,250,000 rows (180 MB traced vs 0.1 MB control) then post-… | `evidence/typecheck/probe_new_type_001_projection_bypass.py;probe_new_type_001_join_bool_…` |

## P2: open (23)

| ID | Origin | Verdict | Blocking | Capabilities | Actual (independent reproduction) | Evidence |
|---|---|---|---|---|---|---|
| DEF-G12-001 | P1 (P1) | REGRADED | NO | G6-12, G12-05 | [3,2,3,2] silent zero-fill | `evidence/p1_numeric/v01_def_g12_001.py` |
| ARCH-001 | P1 (P1) | REGRADED | YES | G3-17 | rc 1 ValidationError: TransformPipeline.run requires a DataFrame (every recipe) | `evidence/p1_privacy_cli/p_cli_transform.py` |
| TD-MYPY-002 | P1 (P1) | REGRADED | YES | G10-14, G1-10, G1-11, G1-26 | xml 3 rows / yaml 4 rows with max_records=2 -> builtins.TypeError: ResourceLimitError.__init__() missing 4 required keyword-only arguments | `evidence/p1_privacy_cli/probe_td002_td003_record_limit.py` |
| NUM-002 | P1 (P1) | REGRADED | NO | G5-07, G12-02, G12-08 | constant_series flat 0.0 | `evidence/p1_numeric/v03_num002.py;v11_extra.py` |
| NUM-004 | P1 (P1) | REGRADED | NO | G5-15 | 0/11 valid for ME weekly noon-daily; MS and plain daily OK | `evidence/p1_numeric/v05_num004.py` |
| NUM-007 | P1 (P1) | PARTIALLY_CONFIRMED | NO | G7-09 | N=3000 S=500 no warning | `evidence/p1_numeric/v08_num007.py` |
| DEF-G12-002 | P2 (P2) | CONFIRMED | NO | G3-12, G3-13, G3-14, G5-06, G7-09 | 0.0 in group_aggregate, aggregate_by_period, pivot sum/count, cross_dataset left join | `evidence/numeric_other/a2_def_g12_002.py` |
| ARCH-002 | P2 (P2) | CONFIRMED | NO | G10-16, G10-05 | 187 bare ValueError + 2 TypeError; facade.aggregate_by_period bad frequency -> ValueError; ValidationError not a ValueError subclass | `evidence/p1_privacy_cli/p_arch_misc.py` |
| AI-003 | P2 (P2) | CONFIRMED | NO | G12-10, G9-01 | histogram values [1,2,3] -> ['[redacted]'x3]; min_value date redacted; limitations () | `evidence/p1_privacy_cli/p_arch_misc.py` |
| TD-MYPY-004 | P2 (P2) | CONFIRMED | NO | G9-01, G9-02, G12-10 | limitations attr is str; serialised as 66 one-character items; budgets 2432-2592 omit ['statistics','temporal'] | `evidence/typecheck/probe_td004_context_limitations.py` |
| NUM-010 | P2 (P2) | CONFIRMED | NO | G5-02, G5-03, G5-14, G5-10, G5-11, G5-13 | (inf,5) nan/-inf valid; (inf,inf) nan valid; (5,inf) inf valid; overflow 1e308-(-1e308) -inf valid | `evidence/numeric_other/a1_stats_trends.py;b1_nan_inf.py` |
| NUM-011 | P2 (P2) | CONFIRMED | NO | G4-09, G12-03 | ok with t=-inf p=0.0; ok nan nan; MWU ok p=nan | `evidence/numeric_other/a1_stats_trends.py` |
| NUM-012 | P2 (P2) | CONFIRMED | NO | G5-08 | 0 candidates for 1000x spike n=8..10, status valid, generic warning only | `evidence/numeric_other/a1_stats_trends.py` |
| NUM-014 | P2 (P2) | CONFIRMED | NO | G4-08 | ('k',1.0), limitations=() | `evidence/numeric_other/a1_stats_trends.py` |
| NUM-015 | P2 (P2) | CONFIRMED | NO | G6-07, G6-08, G3-05, G5-08 | z_scores +-1.2247 (ddof1); fit_table_scaler +-1.4142 | `evidence/numeric_other/a1_stats_trends.py` |
| NUM-016 | P2 (P2) | CONFIRMED | NO | G6-10 | ok 34.333 (mean) labelled weighted_median; inf ok; -9997 ok; '1,000' dropped silently | `evidence/numeric_other/a3_num016_029.py;b2_weighted_scoring.py` |
| NUM-017 | P2 (P2) | CONFIRMED | NO | G6-11 | ok nan; ok 1.5; inf ok inf; nan weight ok nan | `evidence/numeric_other/a3_num016_029.py` |
| SEC-004 | P2 (P2) | CONFIRMED | NO | G1-10, G1-26, G10-23 | 60 MB XML -> 1561 MB RSS then raw MemoryError (~23x); limit never reached | `evidence/security/t02_xml.py;t04_text_formats.py;t04b_xml_rss.py` |
| SEC-006 | P2 (P2) | CONFIRMED | NO | G1-01, G1-26 | oversize accepted 109/215 concurrently; valid field wrongly refused 22/81; global left at 10 after run | `evidence/security/t05_csv_threads.py` |
| SEC-010 | P2 (P2) | CONFIRMED | NO | G8-15, G8-16 | =HYPERLINK written as data_type f; CSV payloads unchanged; ExportResult.limitations empty | `evidence/security/t08_export_multivalue.py` |
| NEW-CAP-002 | NEW (NONE) | CONFIRMED | NO | G5-15 | cutoff '9': training_row_count 20 (11 post-cutoff rows), forecast 20.0, status valid, no warning; naive Timestamp cutoff on tz-aware stamps: 5 rows (inclusive cutoff bec… | `evidence/capabilities/nc002_forecast_cutoff_type.py` |
| NEW-CAP-003 | NEW (NONE) | CONFIRMED | NO | G3-12, G3-13, G5-06, G11-13 | pandas 2.1.4 (constraints/minimum.txt): extra group W with sum 0.0 and count 0 in group_aggregate and aggregate_by_period, plus FutureWarning; pandas 3.0.5: correct | `evidence/capabilities/nc003_categorical_phantom_groups.py (pandas 2.1.4 minimum env) + n…` |
| NEW-NUMOTHER-002 | NEW (NONE) | CONFIRMED | NO | G5-11, G6-06 | weighted a_value inf valid; unweighted inf dropped silently; '1,000' coerced to NaN silently | `evidence/numeric_other/c2_new_candidates.py` |

## P3: open (41)

| ID | Origin | Verdict | Blocking | Capabilities | Actual (independent reproduction) | Evidence |
|---|---|---|---|---|---|---|
| ARCH-003 | P2 (P2) | REGRADED | NO | G10-05 | 0 records after aggregate_by_period ok/fail + discover; 7/72 public methods record; facade.load refusals unrecorded | `evidence/p1_privacy_cli/p_arch_misc.py;p_td_mypy002_facade.py` |
| NUM-013 | P2 (P2) | REGRADED | NO | G5-06, G5-01, G5-15 | 2023-12-26/2024-01-01=1, 2024-01-02/2024-01-08=7 (weeks end Monday) | `evidence/numeric_other/a1_stats_trends.py;c1_topics.py` |
| DEF-G12-003 | P3 (P3) | CONFIRMED | NO | G5-11, G12-10 | to_dict has no a_value; result_payload a=2.0 b=20.0 | `evidence/numeric_other/c1_topics.py` |
| ARCH-004 | P3 (P3) | CONFIRMED | NO | G10-05 | AIDataFacade() -> SchemaError; 41 (**kwargs)->Any public delegates; 1784 lines | `evidence/p1_privacy_cli/p_arch_misc.py` |
| ARCH-005 | P3 (P3) | CONFIRMED | NO |  | _require_frame x6 _unique_names x5 _jsonable x3; inf: raise / None / raise | `evidence/p1_privacy_cli/p_arch_misc.py` |
| ARCH-006 | P3 (P3) | CONFIRMED | NO | G10-14 | ContextResourceLimitError uses limit_value/actual_value and has no code; base has no constructor | `evidence/p1_privacy_cli/p_arch_misc.py` |
| ARCH-007 | P3 (P3) | CONFIRMED | NO |  | 13 transform/trends imports of aidatasetkit.evidence; importing evidence.fingerprint loads 6 packages | `evidence/p1_privacy_cli/p_arch_misc.py` |
| ARCH-008 | P3 (P3) | CONFIRMED | NO |  | datasets layer declared but absent; segmentation/contracts/security/schemas/benchmark in no pair; (ingestion;evidence) absent | `evidence/p1_privacy_cli/p_arch_misc.py` |
| ARCH-009 | P3 (P3) | CONFIRMED | NO |  | .groupby reductions in 11 runtime files | `evidence/p1_privacy_cli/p_arch_misc.py` |
| ARCH-010 | P3 (P3) | CONFIRMED | NO |  | 18 functions >=120 lines | `evidence/p1_privacy_cli/p_arch_misc.py` |
| ARCH-011 | P3 (P3) | CONFIRMED | NO | G9-03 | {'1': 'b'} silently (builder and canonical) | `evidence/p1_privacy_cli/p_arch_misc.py` |
| AI-004 | P3 (P3) | CONFIRMED | NO | G9-02 | both statistics and temporal omitted (2432) | `evidence/p1_privacy_cli/p_arch_misc.py` |
| AI-005 | P3 (P3) | CONFIRMED | NO | G9-02 | ContextLimits(1024/1500) accepted then always ContextResourceLimitError; 1023 -> bare ValueError | `evidence/p1_privacy_cli/p_arch_misc.py` |
| AI-006 | P3 (P3) | CONFIRMED | NO | G9-01 | forecasts -> observed_fact accepted; relationships -> verified accepted on generic builder | `evidence/p1_privacy_cli/p_arch_misc.py;p_ai001_relationships.py` |
| LEG-001 | P3 (P3) | CONFIRMED | NO | G2-14, G2-15 | max 4 mean 2.33; bool lengths 4-5; date 10, datetime 19, float 7, Decimal 8 chars; b'' counted empty (empty_strings WARNING); numeric categories measured | `evidence/capabilities/leg001_text_summary.py;probe_leg001.py` |
| TD-MYPY-003 | P3 (P3) | CONFIRMED | NO | G1-11, G1-26 | yaml 3 rows, max=2 -> LOADED rows=3; 4 rows -> TypeError | `evidence/typecheck/probe_td002_td003_record_limit.py` |
| TD-MYPY-006 | P3 (P3) | CONFIRMED | NO | G6-09 | ordinal -> builtins.KeyError 'ordinal'; unknown 'bogus' -> builtins.KeyError | `evidence/typecheck/probe_td006_percentile_ordinal.py` |
| NUM-018 | P3 (P3) | CONFIRMED | NO | G6-02 | 15, 'bad', NaN all <empty> (3) | `evidence/numeric_other/a3_num016_029.py` |
| NUM-019 | P3 (P3) | CONFIRMED | NO | G4-07 | limitations=(); table 18 of 20 rows, no n field | `evidence/numeric_other/a3_num016_029.py` |
| NUM-020 | P3 (P3) | CONFIRMED | NO | G2-04 | 0.9999999999999999 and 0.0 | `evidence/numeric_other/a3_num016_029.py` |
| NUM-021 | P3 (P3) | CONFIRMED | NO | G5-11, G6-06 | a=10 b=10 warnings=(); segment_size still 2 | `evidence/numeric_other/a3_num016_029.py` |
| NUM-029 | P3 (P3) | CONFIRMED | NO | G6-09 | values equal percentileofscore(kind=rank); min 100/n; doc says [0,100] | `evidence/numeric_other/a4_num024_029.py` |
| SEC-005 | P3 (P3) | CONFIRMED | NO | G1-06, G1-07, G1-08, G1-09, G1-10, G1-11, G1-26 | CSV refuses; JSON/JSONL/YAML/XML/Parquet/Feather load it | `evidence/security/t04_text_formats.py;t03_columnar.py` |
| SEC-007 | P3 (P3) | CONFIRMED | NO | G1-01, G1-26 | same-shape swap loads 20M-char field with max_source_bytes=1024,max_field_length=10 | `evidence/security/t06_toctou.py` |
| SEC-009 | P3 (P3) | CONFIRMED | NO |  | 2 ESC + 1 BEL in stdout (OSC title + colour); report.html escapes <script> but has 4 inert ESC | `evidence/security/t10_cli_ctrl.py` |
| SEC-011 | P3 (P3) | CONFIRMED | NO | G0-10, G8-23 | symlinked member returned as verified content; member or manifest.json -> /dev/zero gives raw MemoryError | `evidence/security/t09_publication.py` |
| SEC-012 | P3 (P3) | CONFIRMED | NO | G0-10, G8-23, G10-17 | runs/ and .staging/ symlinks accepted; 3 files written outside | `evidence/security/t09_publication.py` |
| SEC-013 | P3 (P3) | CONFIRMED | NO | G10-17 | published and read back; on-disk name ends in newline | `evidence/security/t09_publication.py` |
| SEC-014 | P3 (P3) | CONFIRMED | NO | G10-18, G10-29 | 3 of 16 flagged; real package [] (clean) | `evidence/security/t11_deser_scan.py` |
| PERF-005 | P3 (P3) | CONFIRMED | NO | G12-04, G12-07, G12-08 | 9.7-11.5x slower than oracle at 20k-200k; counts identical (correct) | `evidence/security/t13_sqlite_context_perf.py` |
| P13-F03 | P3 (P3) | CONFIRMED | NO | G12-09, G8-15, G8-16, G8-13 | build_dashboard, export_dashboard_json, panel_from_temporal, export_csv, export_excel, write_markdown_report absent from aidatasetkit.visualization | `evidence/p1_privacy_cli/p_arch_misc.py` |
| NUM-022 | SUSPECTED (P3) | PARTIALLY_CONFIRMED | NO | G12-06 | margin_ratio 1.5 for rev -100 cost 50; only global negative_revenue_rows=1 | `evidence/numeric_other/a3_num016_029.py` |
| NUM-023 | SUSPECTED (P3) | CONFIRMED | NO | G5-02, G5-03 | '100'->10 valid; b'100'->10 valid; (True,False)->-100 valid | `evidence/numeric_other/a3_num016_029.py` |
| NUM-024 | SUSPECTED (P3) | CONFIRMED | NO | G7-03, G7-09 | invalid duplicate_keys_right (5) by default; verified with allow | `evidence/numeric_other/a4_num024_029.py` |
| NUM-025 | SUSPECTED (P3) | PARTIALLY_CONFIRMED | NO | G5-06, G5-14 | n=NaN; warning missing_periods_completed_with_nulls:1 | `evidence/numeric_other/a4_num024_029.py` |
| PERF-007 | SUSPECTED (P3) | PARTIALLY_CONFIRMED | NO | G11-02, G11-11 | machines differ (Windows i7-13620H vs Linux i5-3210M); pandas 3.0.5 in both | `evidence/security/(artifact reading)` |
| NEW-CAP-001 | NEW (NONE) | CONFIRMED | NO | G6-02, G10-09 | builtins.ValueError from pandas: 'Cannot cut empty array', 'Bin edges must be unique: Index([nan,...])', 'Bin labels must be one fewer...' | `evidence/capabilities/nc001_numeric_bins_raw_error.py` |
| NEW-CAP-004 | NEW (NONE) | CONFIRMED | NO |  | AttributeError: module 'aidatasetkit.core' has no attribute 'ClusterEstimator' (both names exist in core/types.py) | `evidence/capabilities/gap_api_consistency.py` |
| NEW-NUMOTHER-003 | NEW (NONE) | CONFIRMED | NO | G12-10 | NaN cell -> None with non_finite_cells=0 | `evidence/numeric_other/c2_new_candidates.py` |
| NEW-PRIV-001 | NEW (NONE) | CONFIRMED | NO | G12-13 | EMPTY_VALID on two empty frames -> verified_relationship; rejected-only -> mixed | `evidence/p1_privacy_cli/p_ai001_entrypoints.py` |
| NEW-PRIV-002 | NEW (NONE) | CONFIRMED | NO | G12-09 | group-key PII (4/4 phones) exported verbatim as series via public builder; no allowlist/digest/min-group | `evidence/p1_privacy_cli/p_priv_matrix.py;p_priv_dashboard_runrecord.py` |

## Accepted limitations / decision records (not counted) (11)

- **AI-008**: CONFIRMED, P3. Accepted documented limitation; doc action in docs/privacy.md
- **ARCH-012**: CONFIRMED, P3. Accepted limitation; tracking only
- **LEG-002**: CONFIRMED, NONE. Decision record (D-042) upheld; not a defect. Count correction: branch touches 18 files = 7 runtime + 11 test files (10 besides test_text_profiling.py), not '13 other test files'
- **NUM-026**: CONFIRMED, P3. Accepted limitation but undisclosed in limitations.md
- **NUM-027**: CONFIRMED, P3. Convention; undisclosed
- **NUM-028**: CONFIRMED, P3. Realistic cents match Fraction to 7.6e-16; limitation undisclosed
- **PERF-001**: CONFIRMED, P3. 
- **PERF-002**: PARTIALLY_CONFIRMED, P3. Closure claim 'present in limitations/guide' refuted
- **SEC-015**: REGRADED, P3. Documented in timeout.py and docs/api-guide.md:97; add SECURITY.md operator note
- **SEC-016**: CONFIRMED, P3. Accepted limitation; documented docs/api-guide.md:89
- **SEC-017**: CONFIRMED, P3. 

## Duplicates (not counted) (6)

- **NEW-TYPE-002** = ARCH-002: CONFIRMED, P3. _check_key_dtypes compares only is_numeric_dtype. Instance of ARCH-002 (raw builtin errors at public boundaries); listed for traceability, not counted separately
- **P13-F01** = ARCH-004: CONFIRMED, P3. Duplicate
- **P13-F02** = ARCH-006: CONFIRMED, P3. Duplicate
- **PERF-004** = SEC-015: CONFIRMED, P3. Duplicate; not counted twice
- **SEC-008** = AI-002: CONFIRMED, P1. Same root cause and location as AI-002; not counted twice
- **TD-MYPY-005** = NUM-010: CONFIRMED, P2. Same defect as NUM-010 found via mypy; not counted twice

## Not a defect (1)

- **TD-MYPY-001**: PARTIALLY_CONFIRMED, NONE. Two rows reclassified: n=13 join.py:223 AC->functional (guard reachable; register's 'estimator exact, guard not reached' is refuted); n=11 sqlite.py:115 MR->suspected functional (hardening skipped on supported CPython 3…
