"""Remainder of the independent sweep: unfinished claims, variants, and hunt probes.

Oracles are scipy, numpy, pandas, or a hand count. Run from a neutral directory.
"""

from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import aidatasetkit

print("FILE", aidatasetkit.__file__)
print("PANDAS", pd.__version__)


def show(tag, payload):
    print(f"@@ {tag} :: {payload}")


def guard(tag, fn):
    try:
        fn()
    except Exception as exc:
        show(tag, f"EXC {type(exc).__name__}: {exc}")


def main():
    c014()
    c034()
    c035_on()
    privacy()
    ingestion()
    hunt_join_and_arrow()
    governance()


def c014():
    from aidatasetkit.trends.compare import period_over_period

    grouped = pd.DataFrame({
        "period": ["2024-01", "2024-01", "2024-02", "2024-02"],
        "region": ["N", "S", "N", "S"],
        "v": [100, 1, 110, 2],
    })
    guard("C014", lambda: period_over_period(grouped, value_column="v", frequency="month"))
    result = period_over_period(grouped, value_column="v", frequency="month", group_by=["region"])
    show("C014", f"grouped {result.frame.to_dict('records')}")
    # oracle: N +10%, S +100%
    one = pd.DataFrame({"period": ["2024-01", "2024-02"], "v": pd.Series([10, 30], dtype="Int64")})
    result = period_over_period(one, value_column="v", frequency="month")
    show("C014", f"Int64 {result.frame[['percentage_change', 'percentage_status']].to_dict('records')}")


def c034():
    from aidatasetkit.trends.segment_compare import compare_segments

    frame = pd.DataFrame({"s": ["a", "a", "b", "b"], "v": [1.0, np.inf, 2.0, 4.0], "w": [1.0, 1, 1, 1]})
    result = compare_segments(
        frame, segment_column="s", segment_a="a", segment_b="b", value_columns=["v"], weighted=True, weight_column="w",
    )
    show("C034", result.frame.to_dict("records"))
    show("C034", f"warn={result.warnings}")
    guard(
        "C034",
        lambda: compare_segments(
            pd.DataFrame({"s": ["a", "a", "b", "b"], "v": ["1,000", "2", "3", "5"]}),
            segment_column="s", segment_a="a", segment_b="b", value_columns=["v"],
        ),
    )


def c035_on():
    from aidatasetkit.contracts.relationship import Cardinality, RelationshipContract
    from aidatasetkit.segmentation.api import (
        assign_numeric_bins,
        composite_metric,
        percentile_ranks,
        weighted_metric,
    )
    from aidatasetkit.statistics.comparison import mann_whitney_u, ttest_independent
    from aidatasetkit.statistics.multivariate import multivariate_summary
    from aidatasetkit.transform.cross_dataset import cross_dataset_aggregate
    from aidatasetkit.transform.validated_join import apply_validated_join
    from aidatasetkit.trends.aggregate import aggregate_by_period
    from aidatasetkit.trends.financial import financial_trend

    show("C035", ttest_independent([1.0, 1, 1], [1.0, 1, 1]).to_dict())
    show("C035", mann_whitney_u([1, 1, 1], [1, 1, 1]).to_dict())
    show("C035", mann_whitney_u([1, 2, 2], [2, 2, 3]).to_dict())

    summary = multivariate_summary(pd.DataFrame({"x": [1.0, 2, 3, 4], "k": [5.0, 5, 5, 5]}))
    show("C036", f"lim={summary.limitations} vif={getattr(summary, 'vif', None)} dict_keys={list(summary.to_dict())}")

    from aidatasetkit.statistics.guards import is_effectively_constant
    from aidatasetkit.transform.scaling import fit_table_scaler

    show("C037", f"noise={is_effectively_constant([0.3, 0.1 + 0.2])} tiny={is_effectively_constant([1e-20, 2e-20])}")
    guard("C037", lambda: fit_table_scaler(pd.DataFrame({"v": [0.3, 0.1 + 0.2]}), ["v"], method="standard"))

    for metric in ("mean", "median", "sum"):
        guard("C038", lambda metric=metric: show("C038", weighted_metric([1, 2, 100], [1, 1, 1], metric=metric).to_dict()))
    guard("C038", lambda: show("C038", weighted_metric([1.0, np.inf], [1, 1]).to_dict()))
    guard("C038", lambda: show("C038", weighted_metric([1, 2], [1, -5]).to_dict()))
    guard("C039", lambda: show("C039", composite_metric({"a": np.nan, "b": 1.0}, {"a": 1.0, "b": 1.0}).to_dict()))
    guard("C039", lambda: composite_metric({"a": 1.0}, {"a": 1.0}, reduce="nope"))

    result = financial_trend(
        pd.DataFrame({"t": pd.to_datetime(["2024-01-05"]), "rev": [-100.0], "cost": [50.0]}),
        time_column="t", frequency="month", revenue_column="rev", cost_column="cost",
    )
    show("C046", f"{result.table.to_dict('records')} warn={result.warnings}")

    # NUM-007: dimension credit must not be multiplied by the fact count
    customers = pd.DataFrame({"cid": [1, 2], "region": ["N", "S"], "credit": [1000.0, 500.0]})
    orders = pd.DataFrame({"cid": [1, 1, 1, 2], "amount": [1.0, 1, 1, 1]})
    contract = RelationshipContract(
        left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow",
    )
    guard(
        "C027",
        lambda: show(
            "C027",
            cross_dataset_aggregate(
                customers, orders, contract, group_by=["region"],
                aggregations=[{"column": "credit", "fn": "sum", "name": "credit"}], fact_side="right",
            ).frame.to_dict("records"),
        ),
    )
    result = cross_dataset_aggregate(
        customers, orders, contract, group_by=["region"],
        aggregations=[{"column": "amount", "fn": "sum", "name": "amt"}], fact_side="right",
    )
    show("C027", f"fact_sum {result.frame.to_dict('records')} status={result.status}")

    # empty validated join
    empty = customers.iloc[0:0]
    contract_left = RelationshipContract(
        left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY,
        duplicate_keys="allow", how="left",
    )
    guard("C026", lambda: _empty_join(apply_validated_join, empty, orders, contract_left))
    guard("C026", lambda: _empty_join(apply_validated_join, customers, orders.iloc[0:0], contract_left))

    # inserted period count
    result = aggregate_by_period(
        pd.DataFrame({"t": pd.to_datetime(["2024-01-05", "2024-03-05"]), "v": [10.0, 30.0]}),
        time_column="t", frequency="month",
        aggregations=[{"column": "v", "fn": "count", "name": "n"}, {"column": "v", "fn": "sum", "name": "s"}],
        missing_periods="complete",
    )
    show("C048", f"{result.frame.to_dict('records')} warn={result.warnings}")

    from aidatasetkit.trends.aggregate import assign_period_labels
    from aidatasetkit.trends.types import PeriodSpec

    labels = assign_period_labels(
        pd.to_datetime(["2023-12-26", "2024-01-01", "2024-01-02", "2024-01-08"]),
        PeriodSpec(frequency="week", week_anchor="MON"),
    )
    show("C049", labels.tolist())

    for name, frame, kwargs in (
        ("empty", pd.DataFrame({"v": pd.Series([], dtype=float)}), {}),
        ("allnan", pd.DataFrame({"v": [np.nan, np.nan]}), {}),
        ("text", pd.DataFrame({"v": ["a", "b"]}), {}),
        ("mismatch", pd.DataFrame({"v": [1.0, 2, 3, 4]}), {"bins": [0, 5], "labels": ["a", "b"]}),
        ("outside", pd.DataFrame({"v": [15.0, -1.0, np.nan]}), {"bins": [0, 10], "labels": ["ok"]}),
    ):
        guard("C051", lambda frame=frame, kwargs=kwargs, name=name: show(
            "C051", f"{name} {assign_numeric_bins(frame, 'v', **kwargs).frame.to_dict('records')}"
        ))

    from scipy.stats import rankdata

    data = np.array([3.0, 1, 4, 2])
    for method, sci_method in (("average", "average"), ("ordinal", "ordinal"), ("min", "min")):
        guard("C056", lambda method=method, sci_method=sci_method: show(
            "C056",
            f"{method} lib={np.asarray(percentile_ranks(data, method=method)).tolist()} "
            f"scipy={(rankdata(data, method=sci_method) / len(data) * 100).tolist()}",
        ))
    guard("C056", lambda: percentile_ranks(data, method="bogus"))

    # chunked fsum
    guard("C054", _chunked)

    from aidatasetkit.trends.segment_compare import compare_segments

    result = compare_segments(
        pd.DataFrame({"s": ["a", "a", "b", "b"], "v": [10.0, 10, 10, 10], "w": [1.0, np.nan, 1.0, np.nan]}),
        segment_column="s", segment_a="a", segment_b="b", value_columns=["v"], weighted=True, weight_column="w",
    )
    show("C055", f"{result.frame.to_dict('records')} warn={result.warnings}")

    # relationship 1:m declared should be valid without an extra allow on the candidate
    contract = RelationshipContract(left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY)
    show("C047", f"duplicate_keys={contract.duplicate_keys}")
    from aidatasetkit.contracts.relationship import validate_relationship

    report = validate_relationship(customers, orders, contract)
    show("C047", f"status={report.status} violations={[str(v.code) for v in report.violations]}")


def _empty_join(fn, left, right, contract):
    result = fn(left, right, contract)
    show(
        "C026",
        f"rows={len(result.frame)} status={result.relationship.status} "
        f"projected={result.relationship.projected_join_rows} warn={result.join.warnings}",
    )


def _chunked():
    from aidatasetkit.profiling.chunked import profile_delimited_chunks

    values = [1.0] + [1e-16] * 30
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "t.csv"
        path.write_text("v\n" + "\n".join(str(v) for v in values) + "\n", encoding="utf-8")
        profile = profile_delimited_chunks(path, chunk_rows=8)
        column = profile.columns[0]
        payload = column.to_dict() if hasattr(column, "to_dict") else {k: getattr(column, k) for k in ("sum", "mean", "count") if hasattr(column, k)}
        show("C054", f"profile={payload} fsum={float(np.fsum(values))} npsum={float(np.sum(np.array(values)))}")


def privacy():
    from aidatasetkit.evidence.agent_context import DeclaredRelationship, relationship_payload, result_payload
    from aidatasetkit.evidence.context_builder import build_analytical_context, derive_relationship_kind
    from aidatasetkit.evidence.context_types import AnalyticalKind
    from aidatasetkit.contracts.relationship import Cardinality, RelationshipContract

    email = "lina.synthetic@example.test"
    phone = "249912345678"
    nid = "12345678901"
    arabic = "لينا أحمد"

    class Bag:
        def __init__(self, frame):
            self.frame = frame

        def to_dict(self):
            return {"operation_id": "probe"}

    def leaked(payload, secret):
        return secret in json.dumps(payload, default=str, ensure_ascii=False)

    cases = {
        "email": email,
        "courriel": email,
        "gsm": int(phone),
        "notes": f"reach me at {email}",
        "واتساب": phone,
        "ايميل": email,
        "revenue": int(nid),
        "qty": 3,
        "sentence": f"call {phone} today",
    }
    for column, value in cases.items():
        payload = result_payload(Bag(pd.DataFrame({column: [value]})))
        secrets = [s for s in (email, phone, nid, arabic) if leaked(payload, s)]
        show("C005", f"{column} leaked={secrets} treat={payload['result_privacy']['column_treatment']}")

    mixed = pd.DataFrame({"revenue": [12.5, float(nid)]})
    payload = result_payload(Bag(mixed))
    show("C005", f"mixed leaked={leaked(payload, nid)} rows={payload['results']}")

    # 7-digit numbers, ten distinct, same width: code-like rule needs n>=10
    codes = pd.DataFrame({"store": list(range(1000, 1010))})
    payload = result_payload(Bag(codes))
    show("C005", f"four_digit_codes treat={payload['result_privacy']['column_treatment']} sample={payload['results'][0]}")

    ctx = build_analytical_context(statistics={
        "values": [1, 2, 3],
        "min_value": "2024-01-01",
        "note": f"mail {email}",
        "mean": 3.5,
        "customer_email": email,
        "arabic_name": arabic,
    })
    text = json.dumps(ctx.sections["statistics"].to_dict(), ensure_ascii=False, default=str)
    show(
        "C022",
        f"email_in={email in text} arabic_in={arabic in text} date_in={'2024-01-01' in text} "
        f"mean_in={'3.5' in text} one_in={': 1' in text or '[1, 2, 3]' in text} lim={ctx.sections['statistics'].limitations}",
    )
    show("C022", f"payload={ctx.sections['statistics'].payload}")

    show("C004", f"empty={derive_relationship_kind({})}")
    show("C004", f"forged={derive_relationship_kind({'blob': {'kind': 'relationship_validation', 'status': 'verified'}})}")
    show("C004", f"candidate={derive_relationship_kind({'candidates': [{'kind': 'candidate_relationship'}]})}")
    ctx = build_analytical_context(relationships={"blob": {"kind": "relationship_validation", "status": "verified"}})
    show("C004", f"builder_forged={ctx.sections['relationships'].kind}")
    ctx = build_analytical_context(relationships={})
    show("C004", f"builder_empty={ctx.sections['relationships'].kind}")
    ctx = build_analytical_context(
        forecasts={"point": 1.0},
        relationships={"candidates": [{"kind": "candidate_relationship"}]},
        section_kind={
            "forecasts": AnalyticalKind.OBSERVED_FACT,
            "relationships": AnalyticalKind.VERIFIED_RELATIONSHIP,
        },
    )
    show(
        "C042",
        f"forecasts={ctx.sections['forecasts'].kind} relationships={ctx.sections['relationships'].kind} warn={ctx.warnings} lim={ctx.limitations}",
    )

    left = pd.DataFrame({"id": [1, 2]})
    right = pd.DataFrame({"id": [1, 1]})
    contract = RelationshipContract(
        left_on=("id",), right_on=("id",), cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow",
    )
    payload, kind = relationship_payload(
        {"c": left, "o": right}, [DeclaredRelationship("c", "o", contract)], discover=False,
    )
    show("C004", f"real={kind}")
    payload, kind = relationship_payload(
        {"c": left.iloc[0:0], "o": right.iloc[0:0]},
        [DeclaredRelationship("c", "o", contract)], discover=False,
    )
    show("C044", f"empty={kind} verified={len(payload['verified'])} vacuous={len(payload['unverifiable'])}")

    from aidatasetkit.trends.segment_compare import compare_segments

    result = compare_segments(
        pd.DataFrame({"s": ["a", "b"], "v": [np.nan, 1.0]}),
        segment_column="s", segment_a="a", segment_b="b", value_columns=["v"],
    )
    payload = result_payload(result)
    show("C043", f"non_finite={payload['non_finite_cells']} rows={payload['results']}")


def ingestion():
    from aidatasetkit.ingestion.loader import load_table
    from aidatasetkit.ingestion.types import IngestionLimits
    from docs_unused import noop  # placeholder to fail fast if I leave this; removed below


def _load_notes(loaded):
    warnings = tuple(getattr(loaded.metadata, "warnings", ()) or ())
    return f"shape={loaded.frame.shape} cols={list(loaded.frame.columns)} warn={warnings} head={loaded.frame.head(3).to_dict('records')}"


def ingestion():
    from aidatasetkit.ingestion.loader import load_table
    from aidatasetkit.ingestion.types import IngestionLimits

    # local copies of the xlsx builder
    import sweep_claims as builders

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = "".join(
            f'<row r="{i}">{builders._cell(f"A{i}", "h1" if i == 1 else i, "s" if i == 1 else "n")}'
            f'{builders._cell(f"B{i}", "h2" if i == 1 else i * 10, "s" if i == 1 else "n")}</row>'
            for i in range(1, 6)
        )
        forged = root / "forged.xlsx"
        builders._xlsx(forged, builders._sheet(rows, "A1:B2"))
        guard("C001", lambda: show("C001", "forged " + _load_notes(load_table(forged))))
        dropped = root / "drop.xlsx"
        builders._xlsx(dropped, builders._sheet(rows, "A1:A5"))
        guard("C001", lambda: show("C001", "dropcol " + _load_notes(load_table(dropped))))
        nodim = root / "nodim.xlsx"
        builders._xlsx(nodim, builders._sheet(rows, None))
        guard("C001", lambda: show("C001", "nodim " + _load_notes(load_table(nodim))))

        # shared string
        shared = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="2" uniqueCount="2">
<si><t>alpha</t></si><si><t>beta</t></si></sst>"""
        sheet = builders._sheet(
            '<row r="1"><c r="A1" t="s"><v>0</v></c></row><row r="2"><c r="A2" t="s"><v>1</v></c></row>',
            "A1:A1",
        )
        path = root / "shared.xlsx"
        builders._xlsx(path, sheet)
        # inject shared strings and the relationship
        blob = path.read_bytes()
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("xl/sharedStrings.xml", shared)
        guard("HUNT", lambda: show("HUNT", "shared " + _load_notes(load_table(path))))

        # highly compressible parquet under a tight decoded budget but a source cap above the file
        try:
            import pyarrow as pa
            import pyarrow.feather as feather
            import pyarrow.parquet as pq

            table = pa.table({"v": np.zeros(20_000, dtype=np.int64)})
            pq_path = root / "zeros.parquet"
            pq.write_table(table, pq_path, compression="zstd")
            size = pq_path.stat().st_size
            guard(
                "C003",
                lambda: show("C003", f"parquet file={size} " + _load_notes(
                    load_table(pq_path, limits=IngestionLimits(max_source_bytes=max(size, 1000)))
                )),
            )
            # decoded budget is 4 * max_source_bytes. 20000*8 = 160000. Set cap so 4*cap < 160000
            # and cap >= file size.
            cap = max(size, 1000)
            if 4 * cap < 160_000:
                show("C003", f"parquet budget case cap={cap}")
            else:
                # file is larger than decoded/4; lower by using a smaller column that still exceeds 4*size
                show("C003", f"parquet file {size} decoded-budget {4*size} vs payload 160000; skipped if file already over")
            ft = root / "zeros.feather"
            feather.write_feather(table, ft, compression="zstd")
            fsize = ft.stat().st_size
            guard(
                "C003",
                lambda: show(
                    "C003",
                    f"feather file={fsize} budget={4*fsize} " + _load_notes(
                        load_table(ft, limits=IngestionLimits(max_source_bytes=max(fsize, 500), max_rows=10))
                    ),
                ),
            )
        except Exception as exc:
            show("C003", f"arrow setup EXC {type(exc).__name__}: {exc}")


def hunt_join_and_arrow():
    from aidatasetkit.ingestion.arrow_ipc import IpcFormatError, _Flat
    from aidatasetkit.transform.join import apply_join, join_tables_operation
    from aidatasetkit.transform.types import TransformLimits

    # huge vector count in a tiny buffer must refuse without allocating
    # vtable at 4, table at 8, root offset 8, vector field
    raw = bytearray(32)
    raw[0:4] = (8).to_bytes(4, "little")  # root
    # leave the rest; just call structs with a crafted table if possible
    flat = _Flat(bytes(raw))
    guard("HUNT", lambda: flat.structs(8, 0, 16))

    # count that would wrap a 32-bit add: place a vector header with count 2**32-1
    buf = bytearray(64)
    # root offset -> 16
    buf[0:4] = (16).to_bytes(4, "little")
    # vtable at 4: size 8, table size dummy
    buf[4:6] = (8).to_bytes(2, "little")
    buf[6:8] = (20).to_bytes(2, "little")
    # table at 16, vtable offset back to 4 means soffset = 12
    buf[16:20] = (12).to_bytes(4, "little", signed=False)
    # This is getting too fragile. Directly test the bounds check function via a public scan of garbage.
    guard("HUNT", lambda: _huge_vector())

    left = pd.DataFrame({"k": [1.0, 1.0, 2.0]})
    right = pd.DataFrame({"k": [1, 2, 2]})
    op = join_tables_operation(left_on=("k",), right_on=("k",))
    result = apply_join(left, right, op, limits=TransformLimits(max_rows=100))
    pandas_n = len(pd.merge(left, right, on="k"))
    show("HUNT", f"float_int out={result.output_row_count} proj={result.metrics.get('projected_row_count')} pandas={pandas_n}")

    # diagonal pivot must not cartesian-product
    from aidatasetkit.transform.reshape import pivot

    n = 30
    frame = pd.DataFrame({"i": range(n), "c": [f"c{i}" for i in range(n)], "v": range(n)})
    result = pivot(frame, {"index": ("i",), "columns": "c", "values": "v", "aggfunc": "sum"}, limits=TransformLimits())
    show("HUNT", f"pivot30 rows={len(result.frame)} cols={result.frame.shape[1]}")


def _huge_vector():
    from aidatasetkit.ingestion.arrow_ipc import _Flat

    # Manual flatbuffer: root at 0 points to table at offset 4.
    # Table's soffset points at a vtable. Vector count is enormous and must raise.
    data = bytearray(24)
    data[0:4] = (4).to_bytes(4, "little")
    # table at 4: soffset to vtable. vtable will sit at 0, but 0 is the root. Use a self-contained layout:
    # [root u32=8][vtable u16 size=6][u16 unused][u16 field0=4][table soffset]
    blob = bytearray(32)
    blob[0:4] = (10).to_bytes(4, "little")
    blob[4:6] = (6).to_bytes(2, "little")  # vtable size
    blob[6:8] = (4).to_bytes(2, "little")
    blob[8:10] = (4).to_bytes(2, "little")  # field 0 offset
    blob[10:14] = (6).to_bytes(4, "little")  # table soffset back to vtable at 4
    # field value at table+4 = offset 14: a relative offset to a vector
    blob[14:18] = (4).to_bytes(4, "little")
    # vector at 18: count
    blob[18:22] = (0xFFFFFFFF).to_bytes(4, "little")
    flat = _Flat(bytes(blob))
    try:
        got = flat.structs(10, 0, 16)
        show("HUNT", f"huge_vector returned len={len(got)}")
    except Exception as exc:
        show("HUNT", f"huge_vector EXC {type(exc).__name__}: {exc}")


def governance():
    import csv

    root = Path("/home/mohammed/AIDatasetKit-r8review/docs/cto")
    with (root / "OPEN_FINDINGS_REGISTER.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    from collections import Counter
    show("GOV", f"open_findings rows={len(rows)} status={Counter(r['status'] for r in rows)} blocking_open={sum(1 for r in rows if r['release_blocking']=='YES' and r['status']!='FIXED')}")
    open_rows = [r for r in rows if r["status"] not in {"FIXED", "ACCEPTED_LIMITATION"}]
    show("GOV", f"not_fixed={[ (r['finding_id'], r['severity'], r['status'], r['release_blocking']) for r in open_rows ]}")
    cert = root / "CERTIFICATION_STATUS_REGISTER.csv"
    if cert.exists():
        with cert.open() as handle:
            crows = list(csv.DictReader(handle))
        show("GOV", f"cert cols={crows[0].keys() if crows else None} n={len(crows)}")
        # print status field if present
        for key in crows[0]:
            if "status" in key.lower() or "eligib" in key.lower():
                show("GOV", f"{key} {Counter(r[key] for r in crows)}")


if __name__ == "__main__":
    # The first ingestion() definition is overwritten by the second.
    main()
