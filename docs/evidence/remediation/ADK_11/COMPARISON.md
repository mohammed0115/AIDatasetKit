Environments comparable.
Before: Machine profile bd68f90c0bc5c456: Linux 7.0.0-43-generic x86_64, CPU Intel(R) Core(TM) i5-3210M CPU @ 2.50GHz x4, RAM 7.2 GiB, CPython 3.12.14, pandas 3.0.5, numpy 2.5.2
After: Machine profile bd68f90c0bc5c456: Linux 7.0.0-43-generic x86_64, CPU Intel(R) Core(TM) i5-3210M CPU @ 2.50GHz x4, RAM 7.2 GiB, CPython 3.12.14, pandas 3.0.5, numpy 2.5.2

| Case | Rows | Before median | After median | After/before | Verdict | ΔRSS MiB before→after | tracemalloc MiB before→after | Same output |
|---|---:|---:|---:|---:|---|---|---|---|
| ingest_csv | 100,000 | 1.44 s | 846.7 ms | 0.59 | improved | 11.1 → 31.7 | 22.1 → 59.5 | yes |
| read_csv_reference | 100,000 | 319.8 ms | 279.1 ms | 0.87 | no_significant_change | 17.1 → 17.1 | 12.9 → 12.9 | yes |
