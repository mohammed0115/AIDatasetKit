# Reconciliation row schema (all review agents)

Each agent writes `reconciliation.csv` in its evidence folder with header:

original_id,duplicate_of,original_severity,verdict,proposed_severity,release_blocking,affected_capabilities,source_location,evidence_script,expected,actual,notes

- verdict: CONFIRMED | REFUTED | PARTIALLY_CONFIRMED | REGRADED | NEEDS_MORE_EVIDENCE
- proposed_severity: P0..P3 or NONE (refuted)
- release_blocking: YES | NO
- New findings use ids NEW-<domain>-NNN with original_severity = NONE.
- Quote fields containing commas.
