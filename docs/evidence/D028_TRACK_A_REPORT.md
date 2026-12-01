# D-028 Track A Evidence

```text
TRACK = A (G1 + G2 residuals)
STATUS = LOCAL_COMPLETE
BRANCH = d028-impl
```

## Implemented IDs

| ID | Implementation | Tests |
|---|---|---|
| G1-10 | `ingestion/xml_table.py` + loader/formats | `test_d028_track_a.py::test_g1_10_xml_reader` |
| G1-11 | `ingestion/yaml_table.py` restricted dialect | `test_g1_11_yaml_reader` |
| G1-15 | `ingestion/remote_db.py` deterministic refusal | `test_g1_15_postgresql_refused` |
| G1-17 | `ingestion/encoding_detect.py` + `LoadOptions.detect_encoding` | `test_g1_17_encoding_detection` |
| G2-08 | `NumericSummary` skew/kurtosis/bins via StatisticsEngine | `test_g2_profile_shape_and_signs` |
| G2-09 | zero/negative counts + quality checks | same + quality |
| G2-10 | `DomainRule` + `check_domain_rules` | `test_g2_domain_rules_and_affected_rows` |
| G2-14 | `TextSummary` lengths | `test_g2_profile_shape_and_signs` |
| G2-15 | empty_string_count + quality finding | same |
| G2-19 | uniform `affected_row_count`/`ratio` on QualityIssue | `test_g2_domain_rules_and_affected_rows` |

## Notes

- No new third-party dependencies.
- Source frames remain immutable during profiling/quality.
- G1-15 is refuse-by-design (no SQLAlchemy/network dependency).
