#!/usr/bin/env python3
"""R6 Stage A: real-world dataset validation against independent oracles.

Usage (from the repository root, ``PYTHONPATH`` pointing at the checkout)::

    python scripts/real_world_stage_a.py download            # fetch + sha256-check
    python scripts/real_world_stage_a.py run --out results.json
    python scripts/real_world_stage_a.py run --cases A3_bike_sharing A10_chinook
    python scripts/real_world_stage_a.py run-case A1_breast_cancer   # one case, JSON on stdout

Design rules (D-059, REAL_WORLD_VALIDATION_PLAN.md Stage A):

* Data lives **outside** the repository, in ``$AIDK_R6_DATA`` (default
  ``~/.cache/aidk-r6-data``). Only hashes, sizes, licences and aggregate oracle
  numbers are written to the results file.
* Every download is size-capped (50 MiB) and verified against the sha256 pinned
  below. A mismatch is reported and the case is not run on unverified bytes.
* Every case runs in its **own subprocess** with ``RLIMIT_AS`` capped (default
  1.5 GiB) and is timed; peak RSS is the child's ``ru_maxrss`` from ``wait4``.
  ``ARROW_DEFAULT_MEMORY_POOL=system`` is set because pyarrow's default mimalloc
  pool reserves ~1 GiB of *virtual* address space on first use, which an
  address-space cap would otherwise turn into a spurious ``MemoryError``.
* Each check compares AIDatasetKit's public API against an **independent
  oracle** -- stdlib ``csv``/``sqlite3``/``openpyxl``, plain pandas/numpy,
  scipy or scikit-learn -- or asserts an **expected refusal** (a named
  ``IngestionError`` subclass for input the library documents it refuses).
* Archives are extracted by this script with :mod:`zipfile` (named members
  only); the library never sees a ``.zip``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

DATA = Path(os.environ.get("AIDK_R6_DATA", Path.home() / ".cache" / "aidk-r6-data"))
RAW, EXT, WORK = DATA / "raw", DATA / "ext", DATA / "work"
MAX_DOWNLOAD = 50 * 1024 * 1024
DEFAULT_MEM_MB = 1536
UCI = "https://archive.ics.uci.edu/static/public"
UCI_LICENCE = "CC BY 4.0"

# --------------------------------------------------------------------------- #
# Sources: pinned bytes. Licence verified at the source on 2026-12-04.
# --------------------------------------------------------------------------- #

SOURCES: dict[str, dict[str, Any]] = {
    "uci186.zip": dict(
        url=f"{UCI}/186/wine+quality.zip",
        sha256="3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4",
        bytes=91353, licence=UCI_LICENCE,
        licence_url="https://archive.ics.uci.edu/dataset/186/wine+quality",
        members={"winequality-red.csv": "winequality-red.csv",
                 "winequality-white.csv": "winequality-white.csv"}),
    "uci275.zip": dict(
        url=f"{UCI}/275/bike+sharing+dataset.zip",
        sha256="b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
        bytes=279992, licence=UCI_LICENCE,
        licence_url="https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset",
        members={"day.csv": "day.csv", "hour.csv": "hour.csv"}),
    "uci320.zip": dict(
        url=f"{UCI}/320/student+performance.zip",
        sha256="82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177",
        bytes=40735, licence=UCI_LICENCE,
        licence_url="https://archive.ics.uci.edu/dataset/320/student+performance",
        nested={"student.zip": {"student-mat.csv": "student-mat.csv",
                                "student-por.csv": "student-por.csv"}}),
    "uci45.zip": dict(
        url=f"{UCI}/45/heart+disease.zip",
        sha256="b17cd273da9ce1caa4710fce80227ea454d4dbf9fcbc8e6a9121672751563adc",
        bytes=128894, licence=UCI_LICENCE,
        licence_url="https://archive.ics.uci.edu/dataset/45/heart+disease",
        members={"processed.cleveland.data": "processed.cleveland.data"}),
    "uci360.zip": dict(
        url=f"{UCI}/360/air+quality.zip",
        sha256="d4a64013fb385288a8a48d9d193ca7079b2e1bbddf6f8d458feb8c08ab2b8a2a",
        bytes=1543989, licence=UCI_LICENCE,
        licence_url="https://archive.ics.uci.edu/dataset/360/air+quality",
        members={"AirQualityUCI.csv": "AirQualityUCI.csv",
                 "AirQualityUCI.xlsx": "AirQualityUCI.xlsx"}),
    "uci468.zip": dict(
        url=f"{UCI}/468/online+shoppers+purchasing+intention+dataset.zip",
        sha256="2972e6184d3ad7beaaa831d9fc2b059dc3ee29df69d1ec593c466a5cd8485d14",
        bytes=1072219, licence=UCI_LICENCE,
        licence_url="https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset",
        members={"online_shoppers_intention.csv": "online_shoppers_intention.csv"}),
    "penguins.csv": dict(
        url="https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv",
        sha256="f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93",
        bytes=15241, licence="CC0 1.0",
        licence_url="https://github.com/allisonhorst/palmerpenguins/blob/main/LICENSE.md"),
    "wb_gdp.zip": dict(
        url="https://api.worldbank.org/v2/en/indicator/NY.GDP.MKTP.CD?downloadformat=csv",
        sha256="b59613307aabc7ae8132ad79d002f9c5d86e3656542fb9bf6cdde48cfa1f6bda",
        bytes=142907, licence="CC BY 4.0",
        licence_url="https://datacatalog.worldbank.org/search/dataset/0037712/World-Development-Indicators",
        prefix_member=("API_", "wb_gdp.csv"), volatile=True),
    "wb_gdp_ar.zip": dict(
        url="https://api.worldbank.org/v2/ar/indicator/NY.GDP.MKTP.CD?downloadformat=csv",
        sha256="c6c09c90d5dbaf1179f42b821365b07d9ed28d86a8a50df2ec5fa5af873a72c3", bytes=139355, licence="CC BY 4.0",
        licence_url="https://datacatalog.worldbank.org/search/dataset/0037712/World-Development-Indicators",
        prefix_member=("API_", "wb_gdp_ar.csv"), volatile=True),
    "wb_gdp_3.json": dict(
        url="https://api.worldbank.org/v2/country/SDN;SAU;EGY/indicator/NY.GDP.MKTP.CD?format=json&per_page=500",
        sha256="acc14bed635d4b8151b09992f7ce0e1c5eb224eb9c7524829f732fd8cfe136df", bytes=41801, licence="CC BY 4.0",
        licence_url="https://datacatalog.worldbank.org/search/dataset/0037712/World-Development-Indicators",
        volatile=True),
    "chinook.sqlite": dict(
        url="https://github.com/lerocha/chinook-database/releases/download/v1.4.5/Chinook_Sqlite.sqlite",
        sha256="bdf635be69850bd3be09c9a2dbeef7ddfb80036bd3ef3381383cd03b61e4a61a",
        bytes=1067008, licence="MIT",
        licence_url="https://github.com/lerocha/chinook-database/blob/master/LICENSE.md"),
    "chinook_data.json": dict(
        url="https://github.com/lerocha/chinook-database/releases/download/v1.4.5/ChinookData.json",
        sha256="2998161de437518e3447e779c7ce7418f081895e388081bff315f3c258752d8c", bytes=1897482, licence="MIT",
        licence_url="https://github.com/lerocha/chinook-database/blob/master/LICENSE.md"),
    # ---- D-060: accounting / financial, Arabic and general public data ----
    "hmt_2024_01.csv": dict(
        url="https://assets.publishing.service.gov.uk/media/6657133edc15efdddf1a84dc/HMT_spend_greater_than__25_000_-_January_2024.csv",
        sha256="8bb085ac3b4a9d6dc78fa0c2a5d82f4ba8f3281c69e7300af7eb908950db81fd", bytes=7456, licence="OGL v3.0",
        licence_url="https://www.gov.uk/government/publications/hmt-spend-greater-than-25000-january-2024"),
    "hmt_2024_03.csv": dict(
        url="https://assets.publishing.service.gov.uk/media/66573ac7dc15efdddf1a84ff/HMT_spend_greater_than__25_000_-_March_2024.csv",
        sha256="ad5961107a7c484e64e762b74bbfbbe270248c4a1d42de7d06c4b0c0c0d238c4", bytes=14770, licence="OGL v3.0",
        licence_url="https://www.gov.uk/government/publications/hmt-spend-greater-than-25000-march-2024"),
    "hmrc_2024_11.csv": dict(
        url="https://assets.publishing.service.gov.uk/media/676972e9be7b2c675de309ee/HMRC_spending_over_25000_for_November_2024.csv",
        sha256="71a1c67df2009242ea45d33ed138b005a0117ba5d92e8598b2949df4a5fffa86", bytes=145654, licence="OGL v3.0",
        licence_url="https://www.gov.uk/government/publications/hmrc-spending-over-25000-november-2024"),
    "uci352.zip": dict(
        url=f"{UCI}/352/online+retail.zip",
        sha256="f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b", bytes=23715478,
        licence=UCI_LICENCE, licence_url="https://archive.ics.uci.edu/dataset/352/online+retail",
        members={"Online Retail.xlsx": "online_retail.xlsx"}),
    "qa_budget_ar.csv": dict(
        url="https://www.data.gov.qa/api/explore/v2.1/catalog/datasets/the-public-budget-of-the-state-of-qatar/exports/csv?lang=ar&use_labels=true",
        sha256="3d9625ed4e16f2d105f2cb8ada48c3e280696d8fbfe25a5d730eac57e467d068", bytes=3095, licence="CC BY 4.0",
        licence_url="https://www.data.gov.qa/explore/dataset/the-public-budget-of-the-state-of-qatar/information/",
        volatile=True),
    "qa_budget_ar.xlsx": dict(
        url="https://www.data.gov.qa/api/explore/v2.1/catalog/datasets/the-public-budget-of-the-state-of-qatar/exports/xlsx?lang=ar&use_labels=true",
        sha256="ec53013f0fe5bdf7c73cd7661eb42dd2f4ec6230e4e39aa69fca8196660e1d23", bytes=2303, licence="CC BY 4.0",
        licence_url="https://www.data.gov.qa/explore/dataset/the-public-budget-of-the-state-of-qatar/information/",
        volatile=True),
    "insee_dep_2026.csv": dict(
        url="https://www.insee.fr/fr/statistiques/fichier/8740222/v_departement_2026.csv",
        sha256="513900ca23edc682ef9b912d7bfc317129eac3a7d71ff19bc22b40ea4838e6eb", bytes=6076,
        licence="Licence Ouverte / Open Licence (Etalab, fr-lo)",
        licence_url="https://www.data.gouv.fr/datasets/code-officiel-geographique-1"),
    "insee_com_2026.csv": dict(
        url="https://www.insee.fr/fr/statistiques/fichier/8740222/v_commune_2026.csv",
        sha256="7be1153de3a63df48fa0ca77f8490c8a0c5c9c4eb12f5cec1ca7f70b0237b1d3", bytes=3565935,
        licence="Licence Ouverte / Open Licence (Etalab, fr-lo)",
        licence_url="https://www.data.gouv.fr/datasets/code-officiel-geographique-1"),
}

# World Bank files are re-published whenever WDI updates ("volatile": True).
# A changed file is a sha256 mismatch: the case is not run on unverified bytes
# until the pin is reviewed and updated here (`download --repin` extracts anyway).


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "aidk-r6-stage-a/1"})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        data = response.read(MAX_DOWNLOAD + 1)
    if len(data) > MAX_DOWNLOAD:
        raise RuntimeError(f"{url} exceeds the {MAX_DOWNLOAD} byte cap")
    target.write_bytes(data)


def _extract(name: str, spec: dict[str, Any]) -> None:
    path = RAW / name
    if "members" in spec:
        with zipfile.ZipFile(path) as archive:
            for member, out in spec["members"].items():
                (EXT / out).write_bytes(archive.read(member))
    if "nested" in spec:
        with zipfile.ZipFile(path) as archive:
            for inner, members in spec["nested"].items():
                with zipfile.ZipFile(io.BytesIO(archive.read(inner))) as nested:
                    for member, out in members.items():
                        (EXT / out).write_bytes(nested.read(member))
    if "prefix_member" in spec:
        prefix, out = spec["prefix_member"]
        with zipfile.ZipFile(path) as archive:
            (member,) = [m for m in archive.namelist() if m.startswith(prefix)]
            (EXT / out).write_bytes(archive.read(member))


def download(repin: bool = False) -> dict[str, Any]:
    for folder in (RAW, EXT, WORK):
        folder.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    for name, spec in SOURCES.items():
        target = RAW / name
        if not target.exists():
            _fetch(spec["url"], target)
        digest = _sha256(target)
        pinned = spec["sha256"]
        ok = pinned is None or digest == pinned
        report[name] = {"sha256": digest, "bytes": target.stat().st_size, "pinned": pinned, "ok": ok}
        if not ok and not repin:
            print(f"SHA256 MISMATCH {name}: {digest} != {pinned}", file=sys.stderr)
            continue
        _extract(name, spec)
    return report


# --------------------------------------------------------------------------- #
# Check helpers
# --------------------------------------------------------------------------- #


class Case:
    def __init__(self, case_id: str) -> None:
        self.case_id = case_id
        self.checks: list[dict[str, Any]] = []
        self.notes: list[str] = []

    def eq(self, name: str, oracle: Any, got: Any, *, rtol: float = 1e-9, atol: float = 1e-9,
           oracle_how: str = "") -> bool:
        ok = _same(oracle, got, rtol, atol)
        self.checks.append({"check": name, "kind": "value", "oracle": _compact(oracle),
                            "aidk": _compact(got), "match": ok, "oracle_how": oracle_how})
        return ok

    def refusal(self, name: str, fn: Callable[[], Any], expected: tuple[str, ...], why: str) -> Any:
        try:
            value = fn()
        except Exception as error:  # noqa: BLE001 - recording which error
            got = type(error).__name__
            ok = got in expected
            self.checks.append({"check": name, "kind": "expected_refusal", "oracle": list(expected),
                                "aidk": got, "match": ok, "message": str(error)[:300], "why": why})
            return None
        self.checks.append({"check": name, "kind": "expected_refusal", "oracle": list(expected),
                            "aidk": "accepted", "match": False, "why": why})
        return value

    def observe(self, name: str, value: Any, note: str = "") -> None:
        """An informational observation (not pass/fail), e.g. a documented default."""
        self.checks.append({"check": name, "kind": "observation", "aidk": _jsonable(value),
                            "match": None, "note": note})

    def result(self) -> dict[str, Any]:
        verdicts = [c["match"] for c in self.checks if c["match"] is not None]
        return {"case": self.case_id, "status": "pass" if verdicts and all(verdicts) else "fail",
                "checks": self.checks, "notes": self.notes,
                "n_checks": len(verdicts), "n_failed": sum(1 for v in verdicts if not v)}


def _same(a: Any, b: Any, rtol: float, atol: float) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], rtol, atol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, rtol, atol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b) and type(a) is type(b) or a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
    return a == b


def _compact(value: Any, limit: int = 400) -> Any:
    """Keep results small: a long structure is recorded as its size and digest."""
    plain = _jsonable(value)
    text = json.dumps(plain, sort_keys=True, ensure_ascii=False)
    if len(text) <= limit:
        return plain
    return {"_digest_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
            "_items": len(plain) if hasattr(plain, "__len__") else None}


def _jsonable(value: Any) -> Any:
    try:
        import numpy as np
        if isinstance(value, np.generic):
            value = value.item()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _csv_rows(path: Path, delimiter: str = ",", encoding: str = "utf-8") -> tuple[list[str], list[list[str]]]:
    with path.open(newline="", encoding=encoding) as handle:
        rows = [r for r in csv.reader(handle, delimiter=delimiter) if r]
    return rows[0], rows[1:]


def _csv_rows_text(text: str, delimiter: str = ",") -> tuple[list[str], list[list[str]]]:
    rows = [r for r in csv.reader(io.StringIO(text, newline=""), delimiter=delimiter) if r]
    return rows[0], rows[1:]


def _col(header: list[str], rows: list[list[str]], name: str) -> list[str]:
    i = header.index(name)
    return [r[i] for r in rows]


def _mean(xs: list[float]) -> float:
    return math.fsum(xs) / len(xs)


def _std1(xs: list[float]) -> float:
    m = _mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1))


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #


def case_a1_breast_cancer(c: Case) -> None:
    """Bundled scikit-learn copy of UCI 17; classification workflow + Welch t."""
    import numpy as np
    from scipy import stats
    from sklearn.datasets import load_breast_cancer
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    from aidatasetkit import AIDataFacade

    frame = load_breast_cancer(as_frame=True).frame
    raw = np.asarray(load_breast_cancer().data)
    f = AIDataFacade(target="target")
    f.load(frame)
    profile = f.profile()
    c.eq("rows x columns", [569, 31], [profile.row_count, profile.column_count], oracle_how="sklearn Bunch.data.shape (+target)")
    c.eq("task", "classification", str(f.task.value), oracle_how="target has 2 labels")
    stats_ = f.statistics()
    x = raw[:, 0]
    s = stats_["mean radius"]
    c.eq("mean radius mean/std/min/max/median",
         [float(np.mean(x)), float(np.std(x, ddof=1)), float(x.min()), float(x.max()), float(np.median(x))],
         [s.mean, s.std, s.minimum, s.maximum, s.median], oracle_how="numpy on Bunch.data, ddof=1")
    y = load_breast_cancer().target
    welch = stats.ttest_ind(x[y == 0], x[y == 1], equal_var=False)
    t = f.ttest_independent(frame.loc[frame.target == 0, "mean radius"], frame.loc[frame.target == 1, "mean radius"])
    c.eq("Welch t statistic / p", [float(welch.statistic), float(welch.pvalue)], [t.statistic, t.p_value],
         oracle_how="scipy.stats.ttest_ind(equal_var=False)")
    f.check_quality()
    f.compare_models(["logistic_regression"])
    f.select_model("logistic_regression")
    trained = f.train()
    report = f.evaluate()
    split = f.comparison.split
    held = frame.iloc[list(split.evaluation_positions)]
    features = held.drop(columns=["target"])
    pred = trained.predict(features)
    proba = trained.predict_proba(features)[:, 1]
    truth = held["target"].to_numpy()
    c.eq("eval rows", len(held), report.row_count, oracle_how="len(split.evaluation_positions)")
    c.eq("accuracy / f1 / roc_auc",
         [accuracy_score(truth, pred), f1_score(truth, pred), roc_auc_score(truth, proba)],
         [report.value_of("accuracy"), report.value_of("f1"), report.value_of("roc_auc")],
         oracle_how="sklearn.metrics on the facade's own held-out positions and model outputs")


def case_a2_wine(c: Case) -> None:
    import pandas as pd

    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import load_table

    fa = AIDataFacade.for_analytics()
    frames = {}
    for colour in ("red", "white"):
        path = EXT / f"winequality-{colour}.csv"
        header, rows = _csv_rows(path, delimiter=";")
        t = load_table(path)
        frames[colour] = t.frame
        c.eq(f"{colour}: delimiter detected", ";", t.metadata.delimiter, oracle_how="file inspection")
        c.eq(f"{colour}: rows x cols", [len(rows), len(header)], list(t.frame.shape), oracle_how="stdlib csv")
        alcohol = [float(v) for v in _col(header, rows, "alcohol")]
        session = AIDataFacade(target="quality", task="regression")
        session.load(t.frame)
        s = session.statistics()["alcohol"]
        c.eq(f"{colour}: alcohol mean/std/q25/q75", [_mean(alcohol), _std1(alcohol),
             float(pd.Series(alcohol).quantile(0.25)), float(pd.Series(alcohol).quantile(0.75))],
             [s.mean, s.std, s.q25, s.q75], oracle_how="stdlib fsum; pandas linear quantile")
        q = [int(v) for v in _col(header, rows, "quality")]
        by_q: dict[int, list[float]] = defaultdict(list)
        for qi, a in zip(q, alcohol):
            by_q[qi].append(a)
        seg = fa.compare_segments(t.frame, segment_column="quality", segment_a=5, segment_b=6,
                                  value_columns=["alcohol"]).frame.set_index("metric").loc["alcohol"]
        c.eq(f"{colour}: segment quality 5 vs 6 mean alcohol",
             [_mean(by_q[5]), _mean(by_q[6]), _mean(by_q[6]) - _mean(by_q[5])],
             [float(seg["a_value"]), float(seg["b_value"]), float(seg["absolute_change"])],
             oracle_how="stdlib grouping")
    comp = fa.compare_datasets(frames["red"], frames["white"], value_columns=["alcohol"], statistic="mean",
                               left_label="red", right_label="white")
    row = comp.frame.set_index("column").loc["alcohol"]
    c.eq("red vs white mean alcohol", [float(frames["red"]["alcohol"].mean()), float(frames["white"]["alcohol"].mean())],
         [float(row["red_value"]), float(row["white_value"])],
         oracle_how="plain pandas mean")
    # Regression workflow on red: metrics recomputed by sklearn on the same split.
    from sklearn.metrics import mean_absolute_error, r2_score

    session = AIDataFacade(target="quality", task="regression")
    session.load(frames["red"])
    session.check_quality()
    session.compare_models(["linear_regression"])
    session.select_model("linear_regression")
    trained = session.train()
    report = session.evaluate()
    held = frames["red"].iloc[list(session.comparison.split.evaluation_positions)]
    pred = trained.predict(held.drop(columns=["quality"]))
    c.eq("red regression r2 / mae", [r2_score(held["quality"], pred), mean_absolute_error(held["quality"], pred)],
         [report.value_of("r2"), report.value_of("mae")], oracle_how="sklearn.metrics on facade split")


def _bike_daily(c: Case):
    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import load_table
    from aidatasetkit.transform import parse_dates_operation

    fa = AIDataFacade.for_analytics()
    t = load_table(EXT / "day.csv")
    c.observe("dteday dtype after load (load does not convert dates)", str(t.frame["dteday"].dtype))
    day = fa.transform(t.frame, parse_dates_operation(["dteday"], format="%Y-%m-%d")).frame
    return fa, day


def case_a3_bike_sharing(c: Case) -> None:
    import numpy as np
    from scipy import stats

    from aidatasetkit.ingestion import load_table

    header, rows = _csv_rows(EXT / "day.csv")
    dates, cnt = _col(header, rows, "dteday"), [int(v) for v in _col(header, rows, "cnt")]
    fa, day = _bike_daily(c)
    c.eq("rows", len(rows), len(day), oracle_how="stdlib csv")
    monthly_oracle: dict[str, int] = defaultdict(int)
    for d, v in zip(dates, cnt):
        monthly_oracle[d[:7]] += v
    agg = fa.aggregate_by_period(day, time_column="dteday", frequency="month",
                                 aggregations=[{"column": "cnt", "fn": "sum", "name": "cnt"}]).frame
    c.eq("monthly cnt sums (24 periods)", dict(sorted(monthly_oracle.items())),
         {str(p): int(v) for p, v in zip(agg["period"], agg["cnt"])}, oracle_how="stdlib dict by YYYY-MM")
    monthly = agg.assign(month_index=range(len(agg)))
    trend = fa.detect_trend(monthly, value_column="cnt", order_by="month_index").frame.iloc[0]
    lr = stats.linregress(np.arange(len(agg)), [monthly_oracle[k] for k in sorted(monthly_oracle)])
    c.eq("monthly OLS slope (cnt/month) + direction", [float(lr.slope), "up" if lr.slope > 0 else "down"],
         [float(trend["trend_magnitude"]), str(trend["trend_direction"])], oracle_how="scipy.stats.linregress")
    # Same trend on the real datetime axis: the unit must be documented.
    trend_dt = fa.detect_trend(day, value_column="cnt", order_by="dteday").frame.iloc[0]
    days = np.array([(np.datetime64(d) - np.datetime64(dates[0])).astype(int) for d in dates], dtype=float)
    lr_day = stats.linregress(days, cnt)
    c.eq("daily OLS slope on the real datetime axis (unit: per day)", float(lr_day.slope),
         float(trend_dt["trend_magnitude"]), oracle_how="scipy.stats.linregress on day offsets")
    series = day.assign(t=range(len(day)))
    cutoff = 700
    fc = fa.forecast(series, value_column="cnt", order_by="t", method="naive", horizon=7, train_cutoff=cutoff)
    future = fc.frame[fc.frame["kind"] == "forecast"] if "kind" in fc.frame else fc.frame
    c.eq("naive forecast = last training value (x7)", [float(cnt[cutoff])] * 7,
         [float(v) for v in future["forecast_value"].tail(7)], oracle_how="hand: y[t<=700][-1]")
    bt = fa.backtest_forecast(series, value_column="cnt", order_by="t", method="naive", horizon=1, min_train=30)
    errors = [abs(cnt[i] - cnt[i - 1]) for i in range(30, len(cnt))]
    c.eq("naive backtest MAE (h=1, min_train=30)", [len(errors), _mean(errors)],
         [int(bt.to_dict()["valid_evaluation_count"]), float(bt.to_dict()["mae"])],
         oracle_how="hand mean |y_t - y_{t-1}| for t>=30")
    # hour.csv -> daily sums must reproduce day.csv cnt exactly (real-data integrity oracle).
    hour = load_table(EXT / "hour.csv").frame
    from aidatasetkit.transform import parse_dates_operation

    hour = fa.transform(hour, parse_dates_operation(["dteday"], format="%Y-%m-%d")).frame
    daily = fa.aggregate_by_period(hour, time_column="dteday", frequency="day",
                                   aggregations=[{"column": "cnt", "fn": "sum", "name": "cnt"}]).frame
    c.eq("hour.csv -> daily sum == day.csv cnt (731 days)", dict(zip(dates, cnt)),
         {str(p): int(v) for p, v in zip(daily["period"], daily["cnt"])}, oracle_how="day.csv via stdlib csv")
    seas = fa.seasonality_indicators(series, value_column="cnt", order_by="t", seasonal_period=7)
    lag = np.corrcoef(np.array(cnt[:-7], dtype=float), np.array(cnt[7:], dtype=float))[0, 1]
    c.eq("weekly seasonality strength (lag-7 Pearson r)", float(lag),
         float(seas.frame.iloc[0]["seasonality_strength"]), oracle_how="numpy.corrcoef(y[:-7], y[7:])")


def case_a4_student(c: Case) -> None:
    from scipy import stats
    from scipy.stats.contingency import association

    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import load_table

    fa = AIDataFacade.for_analytics()
    for subject in ("mat", "por"):
        path = EXT / f"student-{subject}.csv"
        header, rows = _csv_rows(path, delimiter=";")
        t = load_table(path)
        frame = t.frame
        c.eq(f"{subject}: rows x cols", [len(rows), len(header)], list(frame.shape), oracle_how="stdlib csv")
        c.observe(f"{subject}: G1 dtype (quoted digits in source)", str(frame["G1"].dtype))
        sex, g3 = _col(header, rows, "sex"), [float(v) for v in _col(header, rows, "G3")]
        f_vals = [g for s, g in zip(sex, g3) if s == "F"]
        m_vals = [g for s, g in zip(sex, g3) if s == "M"]
        seg = fa.compare_segments(frame, segment_column="sex", segment_a="F", segment_b="M",
                                  value_columns=["G3"]).frame.set_index("metric").loc["G3"]
        c.eq(f"{subject}: mean G3 F vs M", [_mean(f_vals), _mean(m_vals)],
             [float(seg["a_value"]), float(seg["b_value"])], oracle_how="stdlib")
        mw = stats.mannwhitneyu(f_vals, m_vals, alternative="two-sided")
        got = fa.mann_whitney_u(frame.loc[frame.sex == "F", "G3"], frame.loc[frame.sex == "M", "G3"])
        c.eq(f"{subject}: Mann-Whitney U / p", [float(mw.statistic), float(mw.pvalue)],
             [got.statistic, got.p_value], oracle_how="scipy.stats.mannwhitneyu")
        school, higher = _col(header, rows, "school"), _col(header, rows, "higher")
        labels_r, labels_c = sorted(set(school)), sorted(set(higher))
        table = [[sum(1 for a, b in zip(school, higher) if a == r and b == k) for k in labels_c] for r in labels_r]
        chi = stats.chi2_contingency(table, correction=True)
        v = association(table, method="cramer", correction=False)
        assoc = fa.categorical_association(frame, "school", "higher")
        c.eq(f"{subject}: school x higher contingency", table, [list(map(int, r)) for r in assoc.contingency],
             oracle_how="hand count")
        c.eq(f"{subject}: chi2 (Yates) / p / Cramer V", [float(chi.statistic), float(chi.pvalue), float(v)],
             [assoc.chi2, assoc.p_value, assoc.cramers_v],
             oracle_how="scipy.stats.chi2_contingency(correction=True); contingency.association(cramer)")


CLEVELAND_NAMES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang",
                   "oldpeak", "slope", "ca", "thal", "num"]


def case_a5_heart(c: Case) -> None:
    import numpy as np

    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import LoadOptions, load_table
    from aidatasetkit.profiling import DataProfiler
    from aidatasetkit.transform import (
        cast_columns_operation,
        rename_columns_operation,
        replace_values_operation,
    )

    src = EXT / "processed.cleveland.data"
    c.refusal(".data suffix refused", lambda: load_table(src), ("UnsupportedFormatError",),
              "documented: only listed suffixes are read; the operator must name the format")
    target = WORK / "cleveland.csv"
    shutil.copyfile(src, target)
    with target.open(newline="") as handle:
        rows = [r for r in csv.reader(handle) if r]
    t = load_table(target, options=LoadOptions(header=False))
    frame = t.frame
    c.eq("rows x cols", [len(rows), len(rows[0])], list(frame.shape), oracle_how="stdlib csv")
    q_ca = sum(1 for r in rows if r[11] == "?")
    q_thal = sum(1 for r in rows if r[12] == "?")
    c.eq("header=False column names (NEW-R6-003)", [f"column_{i}" for i in range(1, len(rows[0]) + 1)],
         [str(x) for x in frame.columns], oracle_how="R6-fix rule column_<position>, 1-based")
    c.eq("'?' tokens in ca / thal", [q_ca, q_thal],
         [int((frame["column_12"] == "?").sum()), int((frame["column_13"] == "?").sum())], oracle_how="hand count")
    prof = DataProfiler().profile(frame)
    c.observe("ca/thal kind before cleaning ('?' is not guessed as missing)",
              [str(prof.column("column_12").detected_kind), str(prof.column("column_13").detected_kind)])
    fa = AIDataFacade.for_analytics()
    # R6-fix: header=False names are strings, so the library itself names the columns.
    named = fa.transform(frame, rename_columns_operation(
        {f"column_{i}": name for i, name in enumerate(CLEVELAND_NAMES, start=1)})).frame
    c.eq("rename header=False columns inside the library (NEW-R6-003)", CLEVELAND_NAMES,
         [str(x) for x in named.columns], oracle_how="heart-disease.names")
    cleaned = fa.transform(named, replace_values_operation(["ca", "thal"], sentinels=["?"])).frame
    cleaned = fa.transform(cleaned, cast_columns_operation([{"column": "ca", "to": "number"},
                                                            {"column": "thal", "to": "number"}])).frame
    c.eq("missing after explicit '?'->NaN", [q_ca, q_thal],
         [int(cleaned["ca"].isna().sum()), int(cleaned["thal"].isna().sum())],
         oracle_how="hand count of '?'")
    ca = np.array([float(r[11]) for r in rows if r[11] != "?"])
    session = AIDataFacade(target="num", task="classification")
    session.load(cleaned)
    s = session.statistics()
    c.eq("ca count/mean/std after cleaning", [len(ca), float(ca.mean()), float(ca.std(ddof=1))],
         [s["ca"].count, s["ca"].mean, s["ca"].std], oracle_how="numpy on non-'?' values")
    num = Counter(int(r[13]) for r in rows)
    c.eq("target classes (num 0..4)", dict(sorted(num.items())),
         {int(k): int(v) for k, v in sorted(cleaned["num"].value_counts().items())}, oracle_how="Counter")
    session.check_quality()
    c.observe("quality verdict on cleaned Cleveland", str(session.verdict.value))


def case_a6_air_quality(c: Case) -> None:
    import openpyxl
    import pandas as pd

    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import load_table
    from aidatasetkit.transform import replace_values_operation

    csv_header, _csv_body = _csv_rows(EXT / "AirQualityUCI.csv", delimiter=";")
    blank_names = [f"column_{i}" for i, h in enumerate(csv_header, start=1) if h == ""]
    t_csv = load_table(EXT / "AirQualityUCI.csv")
    c.eq("CSV blank trailing headers named by position, with a warning (NEW-R6-002)",
         [blank_names, True],
         [[str(x) for x in t_csv.frame.columns if str(x) in blank_names],
          any("blank" in w for w in t_csv.metadata.warnings)], oracle_how="stdlib csv header cells")
    path = EXT / "AirQualityUCI.xlsx"
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    values = [list(r) for r in ws.iter_rows(values_only=True)]
    wb.close()
    header = values[0]
    body = values[1:]
    nonempty = [r for r in body if any(v is not None for v in r)]
    t = load_table(path)
    frame = t.frame
    xlsx_blank = [f"column_{i}" for i, h in enumerate(header, start=1) if h is None or h == ""]
    c.eq("xlsx blank header cells named by position, with a warning (NEW-R6-002)", [xlsx_blank, True],
         [[str(x) for x in frame.columns if str(x) in xlsx_blank], any("blank" in w for w in t.metadata.warnings)],
         oracle_how="openpyxl header cells")
    c.eq("sheet rows / non-empty rows / cols", [len(body), len(nonempty), len(header)],
         [len(frame), int(frame.notna().any(axis=1).sum()), frame.shape[1]], oracle_how="openpyxl read_only")
    co = header.index("CO(GT)")
    sentinel = sum(1 for r in body if r[co] == -200)
    c.eq("CO(GT) == -200 sentinel count", sentinel, int((frame["CO(GT)"] == -200).sum()), oracle_how="openpyxl")
    fa = AIDataFacade.for_analytics()
    masked = fa.transform(frame, replace_values_operation(["CO(GT)"], sentinels=[-200])).frame
    masked = masked[masked["Date"].notna()]
    daily = fa.aggregate_by_period(masked, time_column="Date", frequency="day",
                                   aggregations=[{"column": "CO(GT)", "fn": "mean", "name": "co"},
                                                 {"column": "CO(GT)", "fn": "count", "name": "n"}]).frame
    oracle: dict[str, list[float]] = defaultdict(list)
    days_seen = set()
    di = header.index("Date")
    for r in body:
        if r[di] is None:
            continue
        key = r[di].strftime("%Y-%m-%d")
        days_seen.add(key)
        if r[co] is not None and r[co] != -200:
            oracle[key].append(float(r[co]))
    oracle_mean = {k: (_mean(oracle[k]) if oracle[k] else "nan") for k in sorted(days_seen)}
    got = {str(p): (float(m) if pd.notna(m) else "nan") for p, m in zip(daily["period"], daily["co"])}
    c.eq("daily mean CO(GT), -200 masked", oracle_mean, got, rtol=1e-12, oracle_how="openpyxl + stdlib")
    c.eq("daily count CO(GT)", {k: len(oracle[k]) for k in sorted(days_seen)},
         {str(p): int(n) for p, n in zip(daily["period"], daily["n"])}, oracle_how="openpyxl + stdlib")


def case_a7_online_shoppers(c: Case) -> None:
    import numpy as np
    from scipy import stats

    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import load_table

    path = EXT / "online_shoppers_intention.csv"
    header, rows = _csv_rows(path)
    t = load_table(path)
    frame = t.frame
    c.eq("rows x cols", [len(rows), len(header)], list(frame.shape), oracle_how="stdlib csv")
    revenue = _col(header, rows, "Revenue")
    c.eq("conversion rate", revenue.count("TRUE") / len(revenue), float(frame["Revenue"].mean()),
         oracle_how="stdlib count of 'TRUE'")
    weekend = _col(header, rows, "Weekend")
    pv = [float(v) for v in _col(header, rows, "PageValues")]
    fa = AIDataFacade.for_analytics()
    seg = fa.compare_segments(frame, segment_column="Weekend", segment_a=True, segment_b=False,
                              value_columns=["PageValues"]).frame.set_index("metric").loc["PageValues"]
    c.eq("mean PageValues weekend vs weekday",
         [_mean([v for w, v in zip(weekend, pv) if w == "TRUE"]), _mean([v for w, v in zip(weekend, pv) if w == "FALSE"])],
         [float(seg["a_value"]), float(seg["b_value"])], oracle_how="stdlib")
    ranks = fa.percentile_ranks(frame["PageValues"])
    oracle = stats.rankdata(pv, method="average") / len(pv) * 100
    c.eq("percentile ranks PageValues (max abs diff)", 0.0, float(np.max(np.abs(ranks - oracle))),
         oracle_how="scipy.stats.rankdata/n*100")
    # Evidence/audit: CLI audit; artefact must not carry raw category values by default.
    out = WORK / "a7_audit"
    shutil.rmtree(out, ignore_errors=True)
    proc = subprocess.run([sys.executable, "-m", "aidatasetkit.cli", "audit", str(path), "--target", "Revenue",
                           "--output", str(out), "--fail-on", "never"], capture_output=True, text=True,
                          timeout=600)
    c.observe("CLI audit exit code", proc.returncode, proc.stderr[-300:])
    current = out / "CURRENT"
    run_id = json.loads(current.read_text(encoding="utf-8"))["run_id"] if current.exists() else "?"
    audit_path = out / "runs" / run_id / "audit.json"
    if audit_path.exists():
        text = audit_path.read_text(encoding="utf-8")
        doc = json.loads(text)
        dataset = doc.get("dataset", {})
        c.eq("audit.json row/column/duplicate-row count",
             [len(rows), len(header), len(rows) - len({tuple(r) for r in rows})],
             [dataset.get("row_count"), dataset.get("column_count"), dataset.get("duplicate_row_count")],
             oracle_how="stdlib csv; duplicates = rows - distinct rows")
        c.eq("audit.json target class balance", round(revenue.count("FALSE") / revenue.count("TRUE"), 12),
             round(doc["target"]["imbalance_ratio"], 12), oracle_how="count FALSE / count TRUE")
        c.observe("audit verdict", doc.get("verdict"))
        leaked = [f"{p.name}:{v}" for p in sorted(audit_path.parent.iterdir())
                  for v in ("Returning_Visitor", "New_Visitor") if v in p.read_text(encoding="utf-8")]
        c.eq("audit/lineage/report/manifest carry no category values by default", [], leaked,
             oracle_how="substring scan of every artefact")
    else:
        c.eq("CLI audit produced audit.json", True, False)
    session = AIDataFacade(target="Revenue")
    session.load(frame)
    session.profile()
    session.check_quality()
    record = json.dumps(session.run_record().to_dict() if hasattr(session.run_record(), "to_dict")
                        else str(session.run_record()))
    c.eq("run_record carries no category values", [],
         [v for v in ("Returning_Visitor", "New_Visitor") if v in record], oracle_how="substring scan")


def case_a8_penguins(c: Case) -> None:
    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import LoadOptions, load_table
    from aidatasetkit.visualization import VisualizationService

    path = RAW / "penguins.csv"
    header, rows = _csv_rows(path)
    na_oracle = {h: sum(1 for r in rows if r[i] == "NA") for i, h in enumerate(header)}
    default = load_table(path)
    c.eq("default load keeps 'NA' as text and names those columns (NEW-R6-001)",
         [{k: v for k, v in na_oracle.items() if v}, 0, sorted(k for k, v in na_oracle.items() if v)],
         [{k: int((default.frame[k] == "NA").sum()) for k, v in na_oracle.items() if v},
          int(default.frame.isna().sum().sum()),
          sorted(k for k in header if any(f"Column {k!r}" in w for w in default.metadata.warnings))],
         oracle_how="stdlib count of literal 'NA'; only empty cells are missing")
    t = load_table(path, options=LoadOptions(na_values=("NA",)))
    frame = t.frame
    c.eq("rows x cols", [len(rows), len(header)], list(frame.shape), oracle_how="stdlib csv")
    c.eq("missing per column ('NA' token)", na_oracle, {k: int(v) for k, v in frame.isna().sum().items()},
         oracle_how="stdlib count of literal 'NA', read with na_values=('NA',)")
    session = AIDataFacade(target="species")
    session.load(frame)
    prof = session.profile()
    s = session.statistics()["body_mass_g"]
    mass = [float(v) for v in _col(header, rows, "body_mass_g") if v != "NA"]
    c.eq("body_mass_g count/mean/std", [len(mass), _mean(mass), _std1(mass)], [s.count, s.mean, s.std],
         oracle_how="stdlib on non-'NA' values")
    del prof
    species = Counter(_col(header, rows, "species"))
    chart = VisualizationService().bar(frame, "species")
    c.eq("bar chart counts (species)", dict(species), dict(zip(chart.data["labels"], chart.data["counts"])),
         oracle_how="collections.Counter")
    plan = VisualizationService().recommend(frame, target="species")
    c.observe("visualization plan chart types", [str(ch.chart_type.value) for ch in plan.charts][:10])
    fa = AIDataFacade.for_analytics()
    assignment = fa.assign_categorical_segments(frame, "species")
    profiles = fa.profile_segments(assignment, value_columns=["body_mass_g"])
    by: dict[str, list[float]] = defaultdict(list)
    for sp, m in zip(_col(header, rows, "species"), _col(header, rows, "body_mass_g")):
        if m != "NA":
            by[sp].append(float(m))
    got = {}
    for p in profiles:
        d = p.to_dict() if hasattr(p, "to_dict") else vars(p)
        got[str(d.get("segment"))] = d
    c.eq("segment sizes", {k: species[k] for k in sorted(species)},
         {k: int(got[k]["row_count"]) for k in sorted(got)}, oracle_how="Counter")
    na_by = {sp: sum(1 for r in rows if r[0] == sp for v in r if v == "NA") for sp in species}
    c.eq("segment total_missing_count", {k: na_by[k] for k in sorted(na_by)},
         {k: int(got[k]["metrics"]["total_missing_count"]) for k in sorted(got)}, oracle_how="stdlib 'NA' count")
    means = {}
    for k, d in got.items():
        means[k] = d["metrics"].get("body_mass_g.mean")
    c.eq("segment mean body_mass_g", {k: _mean(v) for k, v in sorted(by.items())},
         {k: means[k] for k in sorted(means)}, oracle_how="stdlib grouping")


def _wb_body(name: str) -> Path:
    raw = (EXT / name).read_bytes()
    lines = raw.split(b"\n")
    body = lines[4:]
    out = WORK / name.replace(".csv", "_body.csv")
    out.write_bytes(b"\xef\xbb\xbf" + b"\n".join(body) if not body[0].startswith(b"\xef\xbb\xbf") else b"\n".join(body))
    return out


def case_a9_world_bank(c: Case) -> None:
    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import LoadOptions, load_table
    from aidatasetkit.transform import cast_columns_operation, unpivot_operation

    c.refusal("WB CSV with 4-line preamble refused", lambda: load_table(EXT / "wb_gdp.csv"),
              ("MalformedInputError",), "preamble rows have a different field count than the table")
    body = _wb_body("wb_gdp.csv")
    header, rows = _csv_rows(body, encoding="utf-8-sig")
    t = load_table(body)
    frame = t.frame
    c.eq("BOM -> utf-8-sig", "utf-8-sig", t.metadata.encoding, oracle_how="first bytes EF BB BF")
    c.eq("rows x cols", [len(rows), len(header)], list(frame.shape), oracle_how="stdlib csv")
    c.observe("trailing empty header cell becomes column name", [str(x) for x in frame.columns[-1:]],
              "see finding NEW-R6-002")
    years = [h for h in header if h.isdigit()]
    fa = AIDataFacade.for_analytics()
    long = fa.transform(frame[["Country Code", *years]],
                        unpivot_operation(id_vars=["Country Code"], value_vars=years,
                                          var_name="year", value_name="gdp")).frame
    c.eq("unpivot rows", len(rows) * len(years), len(long), oracle_how="rows x year columns")
    oracle_total = {y: 0.0 for y in years}
    yi = {y: header.index(y) for y in years}
    for r in rows:
        for y in years:
            if r[yi[y]] != "":
                oracle_total[y] += float(r[yi[y]])
    sums = long.groupby("year")["gdp"].sum()
    c.observe("note", "unpivot output aggregated with plain pandas; oracle is stdlib csv")
    c.eq("sum of GDP per year across all rows (unpivoted)", {y: oracle_total[y] for y in years},
         {y: float(sums[y]) for y in years}, rtol=1e-12, oracle_how="stdlib float sum")
    sau = long[long["Country Code"] == "SAU"].assign(period=lambda d: d["year"])
    sau = sau[sau["gdp"].notna()]
    pop = fa.period_over_period(sau[["period", "gdp"]], value_column="gdp", frequency="year")
    c.observe("period_over_period columns", list(pop.frame.columns))
    sau_row = next(r for r in rows if r[1] == "SAU")
    series = [(y, float(sau_row[yi[y]])) for y in years if sau_row[yi[y]] != ""]
    oracle_pct = {series[i][0]: (series[i][1] / series[i - 1][1] - 1) * 100 for i in range(1, len(series))}
    pct_col = next((k for k in pop.frame.columns if "percent" in k or "pct" in k), None)
    per_col = next((k for k in pop.frame.columns if k in ("period", "comparison_period")), None)
    got = {str(p): float(v) for p, v in zip(pop.frame[per_col], pop.frame[pct_col])
           if v == v} if pct_col and per_col else {}
    c.eq("SAU GDP year-over-year % change", oracle_pct, got, rtol=1e-9, oracle_how="stdlib (y_t/y_{t-1}-1)*100")
    del cast_columns_operation, LoadOptions


def case_a9b_world_bank_arabic(c: Case) -> None:
    from aidatasetkit.ingestion import LoadOptions, load_table

    body = _wb_body("wb_gdp_ar.csv")
    header, rows = _csv_rows(body, encoding="utf-8-sig")
    t = load_table(body)
    frame = t.frame
    c.eq("BOM -> utf-8-sig", "utf-8-sig", t.metadata.encoding, oracle_how="first bytes")
    c.eq("rows x cols", [len(rows), len(header)], list(frame.shape), oracle_how="stdlib csv")
    names = {r[1]: r[0] for r in rows}
    got = {str(k): ("" if v != v else str(v)) for k, v in zip(frame["Country Code"], frame["Country Name"])}
    c.eq("Arabic country names round-trip (266 codes)", names, got, oracle_how="stdlib csv utf-8-sig")
    c.eq("empty Arabic names -> missing", sum(1 for r in rows if r[0] == ""),
         int(frame["Country Name"].isna().sum()), oracle_how="stdlib count of ''")
    # Same Arabic text as cp1256 bytes (derived from the real file): explicit encoding round-trips,
    # default utf-8 refuses rather than mojibake.
    text = body.read_bytes().decode("utf-8-sig")
    try:
        cp = text.encode("cp1256")
    except UnicodeEncodeError:
        cp = text.encode("cp1256", errors="replace")
        c.notes.append("some characters not representable in cp1256 were replaced")
    cp_path = WORK / "wb_gdp_ar_cp1256.csv"
    cp_path.write_bytes(cp)
    c.refusal("cp1256 bytes under default utf-8 refused", lambda: load_table(cp_path), ("EncodingError",),
              "encodings are never guessed")
    t2 = load_table(cp_path, options=LoadOptions(encoding="cp1256"))
    got2 = {str(k): ("" if v != v else str(v)) for k, v in zip(t2.frame["Country Code"], t2.frame["Country Name"])}
    c.eq("cp1256 explicit encoding round-trips Arabic names", names, got2, oracle_how="stdlib decode")
    t3 = load_table(cp_path, options=LoadOptions(detect_encoding=True))
    c.eq("detect_encoding=True picks cp1256", "cp1256", t3.metadata.encoding, oracle_how="known encoding")


def case_a9c_world_bank_json(c: Case) -> None:
    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import load_table

    src = RAW / "wb_gdp_3.json"
    c.refusal("WB API [meta, records] document refused", lambda: load_table(src), ("MalformedInputError",),
              "top level must be an array of objects")
    doc = json.loads(src.read_text(encoding="utf-8"))
    records = doc[1]
    out = WORK / "wb_gdp_3_records.json"
    out.write_text(json.dumps(records), encoding="utf-8")
    c.refusal("nested records file refused (JSON table must be flat)", lambda: load_table(out),
              ("MalformedInputError",), "documented: nested objects are not flattened implicitly")
    fa = AIDataFacade.for_analytics()
    flattened = fa.flatten_records(records)
    flat = load_table(list(flattened.records)).frame
    c.eq("flatten_records rows", len(records), len(flat), oracle_how="json.loads")
    c.eq("nested key country.value flattened", sorted({r["country"]["value"] for r in records}),
         sorted(set(flat["country.value"])), oracle_how="json")
    jsonl = WORK / "wb_gdp_3_flat.jsonl"
    with jsonl.open("w", encoding="utf-8") as handle:
        for row in flat.to_dict(orient="records"):
            handle.write(json.dumps({k: (None if v != v else v) for k, v in row.items()}) + "\n")
    t = load_table(jsonl)
    c.eq("flattened JSONL reloads (rows x cols)", [len(records), flat.shape[1]], list(t.frame.shape),
         oracle_how="json.loads + flatten")
    oracle: dict[str, float] = defaultdict(float)
    nulls = 0
    for r in records:
        if r["value"] is None:
            nulls += 1
        else:
            oracle[r["countryiso3code"]] += float(r["value"])
    got = t.frame.groupby("countryiso3code")["value"].sum()
    c.eq("sum of GDP per country after flatten + JSONL load", dict(sorted(oracle.items())),
         {k: float(got[k]) for k in sorted(oracle)}, rtol=1e-12, oracle_how="json + stdlib")
    c.eq("null GDP values kept as missing", nulls, int(t.frame["value"].isna().sum()), oracle_how="json null count")


def case_a10_chinook(c: Case) -> None:
    import sqlite3

    from aidatasetkit import AIDataFacade
    from aidatasetkit.contracts import Cardinality, RelationshipContract
    from aidatasetkit.evidence import DeclaredRelationship
    from aidatasetkit.ingestion import load_table
    from aidatasetkit.transform import cast_columns_operation, derive_column_operation

    db = RAW / "chinook.sqlite"
    c.refusal("multi-table SQLite without table= refused", lambda: load_table(db), ("MalformedInputError",),
              "choosing one of 11 tables would be a guess")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    tables = {}
    for name in ("Invoice", "InvoiceLine", "Customer", "Track", "PlaylistTrack"):
        tables[name] = load_table(db, table=name).frame
        n = con.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        c.eq(f"{name} rows", n, len(tables[name]), oracle_how="sqlite3 COUNT(*)")
    c.observe("InvoiceLine dtypes (SQLite read as object)", {k: str(v) for k, v in tables["InvoiceLine"].dtypes.items()})
    from aidatasetkit.profiling import DataProfiler

    prof = DataProfiler().profile(tables["Invoice"])
    storage = {k: sorted(t for (t,) in con.execute(f'SELECT DISTINCT typeof("{k}") FROM Invoice'))
               for k in ("InvoiceId", "Total", "CustomerId")}
    c.eq("SQLite REAL column Total profiled as numeric (NEW-R6-004)",
         {"Total": "numeric"}, {"Total": str(prof.column("Total").detected_kind)},
         oracle_how=f"sqlite3 typeof(): {storage}")
    c.eq("Invoice.Total sum straight from load (no cast)",
         con.execute("SELECT SUM(Total) FROM Invoice").fetchone()[0],
         float(sum(tables["Invoice"]["Total"])), rtol=1e-12, oracle_how="sqlite3 SUM")
    fa = AIDataFacade.for_analytics()
    il = fa.transform(tables["InvoiceLine"], cast_columns_operation(
        [{"column": "UnitPrice", "to": "number"}, {"column": "Quantity", "to": "integer"},
         {"column": "InvoiceId", "to": "integer"}])).frame
    il = fa.transform(il, derive_column_operation(name="revenue", op="mul", left="UnitPrice",
                                                  right="Quantity", left_is_column=True, right_is_column=True)).frame
    inv = fa.transform(tables["Invoice"], cast_columns_operation(
        [{"column": "InvoiceId", "to": "integer"}, {"column": "Total", "to": "number"},
         {"column": "CustomerId", "to": "integer"}])).frame
    one_to_many = RelationshipContract(left_on=("InvoiceId",), right_on=("InvoiceId",),
                                       cardinality=Cardinality.ONE_TO_MANY, how="inner", duplicate_keys="allow")
    report = fa.validate_relationship(inv, il, one_to_many)
    c.eq("Invoice 1:m InvoiceLine verified", "verified", str(report.status.value),
         oracle_how="SQL: InvoiceId unique in Invoice, every InvoiceLine.InvoiceId present")
    agg = fa.cross_dataset_aggregate(inv[["InvoiceId", "BillingCountry"]], il[["InvoiceId", "revenue"]], one_to_many,
                                     group_by=["BillingCountry"],
                                     aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue"}],
                                     fact_side="right").frame
    sql = dict(con.execute("SELECT i.BillingCountry, SUM(il.UnitPrice*il.Quantity) FROM InvoiceLine il "
                           "JOIN Invoice i ON i.InvoiceId = il.InvoiceId GROUP BY i.BillingCountry").fetchall())
    c.eq("revenue by BillingCountry (24 countries)", {k: sql[k] for k in sorted(sql)},
         {str(k): float(v) for k, v in sorted(zip(agg["BillingCountry"], agg["revenue"]))}, rtol=1e-12,
         oracle_how="sqlite3 SUM/GROUP BY")
    total_sql = con.execute("SELECT SUM(Total) FROM Invoice").fetchone()[0]
    c.eq("no double counting: grand total", total_sql, float(agg["revenue"].sum()), rtol=1e-12, oracle_how="SQL SUM(Total)")
    # m:n refusal: PlaylistTrack.TrackId repeats on both sides of a declared one-to-one.
    pt, tr = tables["PlaylistTrack"], tables["Track"]
    bad = RelationshipContract(left_on=("TrackId",), right_on=("TrackId",), cardinality=Cardinality.ONE_TO_ONE)
    r2 = fa.validate_relationship(pt, tr, bad)
    dup = con.execute("SELECT COUNT(*) FROM (SELECT TrackId FROM PlaylistTrack GROUP BY TrackId "
                      "HAVING COUNT(*) > 1)").fetchone()[0]
    c.eq("declared 1:1 on PlaylistTrack->Track not verified; observed many_to_one",
         ["not verified", "many_to_one"],
         ["not verified" if str(r2.status.value) != "verified" else "verified",
          str(getattr(r2.observed_cardinality, "value", r2.observed_cardinality))],
         oracle_how=f"SQL: {dup} TrackIds repeat in PlaylistTrack, TrackId unique in Track")
    c.observe("status for the violated 1:1 contract", str(r2.status.value))
    mn = RelationshipContract(left_on=("PlaylistId",), right_on=("TrackId",), cardinality=Cardinality.MANY_TO_MANY) \
        if hasattr(Cardinality, "MANY_TO_MANY") else None
    if mn is not None:
        c.refusal("many-to-many aggregate refused (double counting)",
                  lambda: fa.cross_dataset_aggregate(pt, pt, RelationshipContract(
                      left_on=("PlaylistId",), right_on=("PlaylistId",), cardinality=Cardinality.MANY_TO_MANY,
                      duplicate_keys="allow"), group_by=["PlaylistId"],
                      aggregations=[{"column": "TrackId", "fn": "count", "name": "n"}]),
                  ("ValidationError", "RelationshipError", "ContractViolationError", "AggregationError",
                   "TransformError", "SchemaError", "RelationshipViolationError"),
                  "aggregating across m:n multiplies fact rows")
    # AI context privacy: customers (fictional names/emails) must not leak.
    cust = tables["Customer"]
    many_to_one = RelationshipContract(left_on=("CustomerId",), right_on=("CustomerId",),
                                       cardinality=Cardinality.MANY_TO_ONE, duplicate_keys="allow")
    inv_raw = tables["Invoice"]
    ctx = fa.build_multi_dataset_context({"Invoice": inv_raw, "Customer": cust},
                                         relationships=[DeclaredRelationship("Invoice", "Customer", many_to_one)])
    from aidatasetkit.evidence import AuditBuilder
    from aidatasetkit.profiling import DataQualityInspector

    cprof = DataProfiler().profile(cust)
    artifact = AuditBuilder(dataset_name="Customer").build(
        cust, profile=cprof, quality=DataQualityInspector().inspect(cust, profile=cprof))
    ctx2 = fa.build_analytical_context(audit=artifact)
    text = json.dumps([ctx.to_dict(), ctx2.to_dict()], ensure_ascii=False, default=str)
    c.observe("audit context sections (Customer)", {k: v.get("status") for k, v in
                                                     ctx2.to_dict().get("sections", {}).items()})
    secrets = [str(v) for col in ("Email", "Phone", "LastName", "Address", "FirstName", "Fax") for v in cust[col].dropna()]
    leaked = sorted({s for s in secrets if s and s in text})
    c.eq("AI context leaks no customer email/phone/name/address values", 0, len(leaked),
         oracle_how="substring scan of every Customer value")
    # Hazard: segmenting by the Email column makes every segment label an email address.
    profiles = {"profiles": [p.to_dict() for p in fa.profile_segments(fa.assign_categorical_segments(cust, "Email"))]}
    emails = [str(e) for e in cust["Email"]]
    redacted = json.dumps(fa.build_analytical_context(segments=profiles).to_dict(), ensure_ascii=False, default=str)
    loose = json.dumps(fa.build_analytical_context(segments=profiles, redact_values=False).to_dict(),
                       ensure_ascii=False, default=str)
    c.eq("segments keyed by Email: default context redacts every email", 0,
         sum(e in redacted for e in emails), oracle_how="substring scan of 59 emails")
    c.eq("control: redact_values=False exposes labels (scan has teeth)", True,
         sum(e in loose for e in emails) > 0, oracle_how="opt-out should show values")
    c.observe("context sections", {k: v.get("status") for k, v in ctx.to_dict().get("sections", {}).items()})
    con.close()


def case_a10b_chinook_json(c: Case) -> None:
    from aidatasetkit.ingestion import load_table

    src = RAW / "chinook_data.json"
    c.refusal("object-of-tables JSON refused", lambda: load_table(src), ("MalformedInputError",),
              "top level must be an array of records; which table to take would be a guess")
    doc = json.loads(src.read_text(encoding="utf-8"))
    out = WORK / "chinook_track.json"
    out.write_text(json.dumps(doc["Track"]), encoding="utf-8")
    t = load_table(out)
    c.eq("Track records", len(doc["Track"]), len(t.frame), oracle_how="json.loads")
    ms = [r["Milliseconds"] for r in doc["Track"]]
    c.eq("sum Milliseconds", math.fsum(ms), float(t.frame["Milliseconds"].sum()), oracle_how="stdlib fsum")
    composers_null = sum(1 for r in doc["Track"] if r.get("Composer") is None)
    c.eq("Composer nulls", composers_null, int(t.frame["Composer"].isna().sum()), oracle_how="json null count")


# --------------------------------------------------------------------------- #
# D-060 cases: accounting / financial, Arabic, general public data
# --------------------------------------------------------------------------- #



def _cents(value: Any) -> str:
    """A money value as an exact 2-dp string. Floats go through repr, never binary expansion."""
    from decimal import ROUND_HALF_EVEN, Decimal

    dec = value if isinstance(value, Decimal) else Decimal(repr(float(value)))
    return str(dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN))


def _gbp(text: str):
    """Oracle parser for the HMT amount format ' 632,000 ' -> Decimal (refuses anything else)."""
    import re
    from decimal import Decimal

    t = text.strip()
    if not re.fullmatch(r"-?\d{1,3}(,\d{3})*(\.\d+)?|-?\d+(\.\d+)?", t):
        raise ValueError(f"unexpected amount format {text!r}")
    return Decimal(t.replace(",", ""))


def case_b1_uk_hmt_spend(c: Case) -> None:
    import pandas as pd

    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import load_table
    from aidatasetkit.transform import cast_columns_operation, group_aggregate_operation, parse_dates_operation

    fa = AIDataFacade.for_analytics()
    frames = []
    oracle_rows = []
    for name in ("hmt_2024_01.csv", "hmt_2024_03.csv"):
        header, rows = _csv_rows(RAW / name, encoding="utf-8-sig")
        t = load_table(RAW / name)
        c.eq(f"{name}: BOM -> utf-8-sig, rows x cols", ["utf-8-sig", len(rows), len(header)],
             [t.metadata.encoding, *t.frame.shape], oracle_how="stdlib csv")
        ai = header.index("Amount")
        c.eq(f"{name}: Amount text preserved verbatim (no silent parse of ' 632,000 ')",
             [r[ai] for r in rows], [str(v) for v in t.frame["Amount"]], oracle_how="stdlib csv field text")
        frames.append(t.frame)
        oracle_rows += rows
    c.refusal("cast_columns(number) on ' 632,000 ' refused, not mis-parsed",
              lambda: fa.transform(frames[0], cast_columns_operation([{"column": "Amount", "to": "number"}])),
              ("ValidationError",), "thousands separators are documented as unsupported; refusing beats guessing")
    ledger = pd.concat(frames, ignore_index=True)
    # Operator normalisation (documented route): strip spaces and thousands commas, then the library casts.
    ledger = ledger.assign(Amount=ledger["Amount"].str.strip().str.replace(",", "", regex=False))
    ledger = fa.transform(ledger, cast_columns_operation([{"column": "Amount", "to": "number"}])).frame
    ledger = fa.transform(ledger, parse_dates_operation(["Payment Date"], format="%d/%m/%Y")).frame
    header = _csv_rows(RAW / "hmt_2024_01.csv", encoding="utf-8-sig")[0]
    ai, ki, di = header.index("Amount"), header.index("Account Code Description"), header.index("Payment Date")
    from decimal import Decimal

    total = sum((_gbp(r[ai]) for r in oracle_rows), Decimal(0))
    c.eq("grand total (Decimal, pence)", _cents(total), _cents(ledger["Amount"].sum()), oracle_how="stdlib Decimal")
    by_acct: dict[str, Decimal] = defaultdict(Decimal)
    by_month: dict[str, Decimal] = defaultdict(Decimal)
    for r in oracle_rows:
        by_acct[r[ki]] += _gbp(r[ai])
        d, m, y = r[di].split("/")
        by_month[f"{y}-{m}"] += _gbp(r[ai])
    agg = fa.transform(ledger, group_aggregate_operation(["Account Code Description"],
                                                         [{"column": "Amount", "fn": "sum", "name": "total"}])).frame
    c.eq("total by account (Decimal, pence)", {k: _cents(v) for k, v in sorted(by_acct.items())},
         {str(k): _cents(v) for k, v in sorted(zip(agg["Account Code Description"], agg["total"]))},
         oracle_how="stdlib Decimal per account description (keys kept verbatim incl. trailing spaces)")
    monthly = fa.aggregate_by_period(ledger, time_column="Payment Date", frequency="month",
                                     aggregations=[{"column": "Amount", "fn": "sum", "name": "total"}]).frame
    c.eq("total by payment month", {k: _cents(v) for k, v in sorted(by_month.items())},
         {str(p): _cents(v) for p, v in zip(monthly["period"], monthly["total"])}, oracle_how="stdlib Decimal")
    vi = header.index("Voucher Number")
    vouchers = Counter(r[vi] for r in oracle_rows)
    c.eq("voucher numbers appearing more than once", sum(1 for v in vouchers.values() if v > 1),
         int((ledger["Voucher Number"].value_counts() > 1).sum()), oracle_how="Counter")
    from aidatasetkit.profiling import DataProfiler

    c.eq("exact duplicate rows", len(oracle_rows) - len({tuple(r) for r in oracle_rows}),
         int(DataProfiler().profile(pd.concat(frames, ignore_index=True)).duplicate_row_count),
         oracle_how="rows - distinct rows")


def case_b2_uk_hmrc_spend(c: Case) -> None:
    from decimal import Decimal

    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import LoadOptions, load_table
    from aidatasetkit.transform import group_aggregate_operation

    path = RAW / "hmrc_2024_11.csv"
    c.refusal("Windows-1252 bytes under default utf-8 refused", lambda: load_table(path), ("EncodingError",),
              "encodings are never guessed")
    detected = load_table(path, options=LoadOptions(detect_encoding=True))
    raw = path.read_bytes()
    _h1252, rows1252 = _csv_rows_text(raw.decode("cp1252"))
    c.eq("detect_encoding=True: cp1252, cells equal stdlib cp1252 decode (NEW-R6-006)",
         ["cp1252", sorted({v for r in rows1252 for v in r if not v.isascii()})],
         [detected.metadata.encoding, sorted({v for col in detected.frame.columns for v in detected.frame[col].dropna()
                                              if isinstance(v, str) and not v.isascii()})],
         oracle_how="stdlib csv over bytes.decode('cp1252'); every non-ASCII cell")
    text = raw.decode("latin-1")  # same codec the library is asked to use, so text keys compare 1:1
    header, rows = text.splitlines()[0].split(","), list(csv.reader(io.StringIO(text)))[1:]
    rows = [r for r in rows if r]
    t = load_table(path, options=LoadOptions(encoding="latin-1"))
    frame = t.frame
    c.eq("rows x cols (explicit latin-1)", [len(rows), len(header)], list(frame.shape), oracle_how="stdlib csv latin-1")
    ai, ei, ti = header.index("Amount"), header.index("Expense type"), header.index("Transaction number")
    amounts = [Decimal(r[ai]) for r in rows]
    c.eq("Amount parsed exactly (every row, pence)", [_cents(a) for a in amounts], [_cents(v) for v in frame["Amount"]],
         oracle_how="Decimal(text)")
    debit = sum((a for a in amounts if a > 0), Decimal(0))
    credit = sum((a for a in amounts if a < 0), Decimal(0))
    c.eq("debits / credits / net (Decimal)", [_cents(debit), _cents(credit), _cents(debit + credit)],
         [_cents(frame.loc[frame.Amount > 0, "Amount"].sum()), _cents(frame.loc[frame.Amount < 0, "Amount"].sum()),
          _cents(frame["Amount"].sum())], oracle_how="stdlib Decimal")
    fa = AIDataFacade.for_analytics()
    by_type: dict[str, Decimal] = defaultdict(Decimal)
    by_txn: dict[str, Decimal] = defaultdict(Decimal)
    for r in rows:
        by_type[r[ei]] += Decimal(r[ai])
        by_txn[r[ti]] += Decimal(r[ai])
    agg = fa.transform(frame, group_aggregate_operation(["Expense type"], [{"column": "Amount", "fn": "sum", "name": "t"}])).frame
    c.eq("net by expense type", {k: _cents(v) for k, v in sorted(by_type.items())},
         {str(k): _cents(v) for k, v in sorted(zip(agg["Expense type"], agg["t"]))}, oracle_how="stdlib Decimal")
    txn = fa.transform(frame, group_aggregate_operation(["Transaction number"],
                                                        [{"column": "Amount", "fn": "sum", "name": "t"},
                                                         {"column": "Amount", "fn": "count", "name": "n"}])).frame
    c.eq("transactions split over several lines (count) / their net", [
        sum(1 for k in by_txn if sum(1 for r in rows if r[ti] == k) > 1),
        _cents(sum((v for k, v in by_txn.items() if sum(1 for r in rows if r[ti] == k) > 1), Decimal(0)))],
        [int((txn["n"] > 1).sum()), _cents(txn.loc[txn["n"] > 1, "t"].sum())], oracle_how="stdlib grouping")
    c.eq("transaction numbers keep their digits", sorted(by_txn), sorted(str(v) for v in txn["Transaction number"]),
         oracle_how="stdlib text")
    bad = [v for col in frame.columns for v in frame[col].dropna() if isinstance(v, str) and "\x96" in v]
    c.observe("cells holding U+0096 after explicit latin-1 (documented: latin-1 never fails, may be wrong text)",
              len(bad))


def case_b3_online_retail(c: Case) -> None:
    from decimal import Decimal

    import openpyxl

    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import load_table
    from aidatasetkit.transform import derive_column_operation, group_aggregate_operation

    path = EXT / "online_retail.xlsx"
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = book.worksheets[0]
    it = sheet.iter_rows(values_only=True)
    header = list(next(it))
    hi = {h: i for i, h in enumerate(header)}
    n = 0
    seen: set[tuple] = set()
    dup = 0
    cancel = 0
    by_country: dict[str, Decimal] = defaultdict(Decimal)
    by_month: dict[str, Decimal] = defaultdict(Decimal)
    numeric_invoice = 0
    for row in it:
        if all(v is None for v in row):
            continue
        n += 1
        if row in seen:
            dup += 1
        else:
            seen.add(row)
        inv = row[hi["InvoiceNo"]]
        if isinstance(inv, str) and inv.startswith("C"):
            cancel += 1
        if isinstance(inv, int):
            numeric_invoice += 1
        value = Decimal(row[hi["Quantity"]]) * Decimal(repr(float(row[hi["UnitPrice"]])))
        by_country[row[hi["Country"]]] += value
        by_month[row[hi["InvoiceDate"]].strftime("%Y-%m")] += value
    book.close()
    del seen
    t = load_table(path)
    frame = t.frame
    c.eq("rows x cols", [n, len(header)], list(frame.shape), oracle_how="openpyxl read_only")
    c.eq("cancellation invoices ('C' prefix) kept as text", cancel,
         int(frame["InvoiceNo"].map(lambda v: isinstance(v, str) and v.startswith("C")).sum()), oracle_how="openpyxl")
    c.eq("numeric InvoiceNo cells stay numeric (as stored)", numeric_invoice,
         int(frame["InvoiceNo"].map(lambda v: isinstance(v, int)).sum()), oracle_how="openpyxl cell types")
    from aidatasetkit.profiling import DataProfiler

    c.eq("exact duplicate rows", dup, int(DataProfiler().profile(frame).duplicate_row_count), oracle_how="set of tuples")
    fa = AIDataFacade.for_analytics()
    frame = fa.transform(frame, derive_column_operation(name="revenue", op="mul", left="Quantity", right="UnitPrice",
                                                        left_is_column=True, right_is_column=True)).frame
    total = sum(by_country.values(), Decimal(0))
    c.eq("net revenue incl. cancellations (Decimal, pence)", _cents(total), _cents(frame["revenue"].sum()),
         oracle_how="Decimal(qty) * Decimal(repr(price))")
    agg = fa.transform(frame, group_aggregate_operation(["Country"], [{"column": "revenue", "fn": "sum", "name": "r"}])).frame
    c.eq("revenue by country (38 countries, pence)", {k: _cents(v) for k, v in sorted(by_country.items())},
         {str(k): _cents(v) for k, v in sorted(zip(agg["Country"], agg["r"]))}, oracle_how="stdlib Decimal")
    monthly = fa.aggregate_by_period(frame, time_column="InvoiceDate", frequency="month",
                                     aggregations=[{"column": "revenue", "fn": "sum", "name": "r"}]).frame
    c.eq("revenue by month (pence)", {k: _cents(v) for k, v in sorted(by_month.items())},
         {str(p): _cents(v) for p, v in zip(monthly["period"], monthly["r"])}, oracle_how="stdlib Decimal")


def case_b4_qatar_budget_arabic(c: Case) -> None:
    from decimal import Decimal

    import openpyxl

    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import LoadOptions, load_table
    from aidatasetkit.transform import cast_columns_operation, pivot_operation

    path = RAW / "qa_budget_ar.csv"
    header, rows = _csv_rows(path, delimiter=";", encoding="utf-8-sig")
    t = load_table(path)
    frame = t.frame
    c.eq("Arabic headers, BOM, ';' detected", [header, "utf-8-sig", ";"],
         [[str(x) for x in frame.columns], t.metadata.encoding, t.metadata.delimiter], oracle_how="stdlib csv")
    c.eq("rows", len(rows), len(frame), oracle_how="stdlib csv")
    year, item, value = header
    oracle = {(r[0], r[1]): Decimal(r[2]) for r in rows}
    got = {(str(y), str(i)): Decimal(str(v)) for y, i, v in zip(frame[year], frame[item], frame[value])}
    c.eq("every (year, Arabic item) -> amount exact", {f"{k[0]}|{k[1]}": str(v) for k, v in sorted(oracle.items())},
         {f"{k[0]}|{k[1]}": str(v) for k, v in sorted(got.items())}, oracle_how="Decimal(text)")
    fa = AIDataFacade.for_analytics()
    wide = fa.transform(frame, pivot_operation(index=[year], columns=item, values=value)).frame
    rev, exp, bal = "إجمالي الإيرادات", "إجمالي المصروفات", "الفائض/العجز الموازنة العامة"
    years = sorted({r[0] for r in rows})
    c.eq("pivot: revenue - expenditure per year (Decimal)",
         {y: str(oracle[(y, rev)] - oracle[(y, exp)]) for y in years if (y, rev) in oracle and (y, exp) in oracle},
         {str(y): str(Decimal(str(int(r))) - Decimal(str(int(e)))) for y, r, e in zip(wide[year], wide[rev], wide[exp])
          if r == r and e == e}, oracle_how="Decimal from text")
    c.observe("publisher's own balance line vs revenue - expenditure (data fact, not library)",
              {y: str(oracle[(y, rev)] - oracle[(y, exp)] - oracle[(y, bal)]) for y in years
               if all((y, k) in oracle for k in (rev, exp, bal))})
    # xlsx twin
    book = openpyxl.load_workbook(RAW / "qa_budget_ar.xlsx", read_only=True, data_only=True)
    xrows = [list(r) for r in book.worksheets[0].iter_rows(values_only=True)]
    book.close()
    x = load_table(RAW / "qa_budget_ar.xlsx").frame
    c.eq("xlsx: Arabic headers + rows", [[str(h) for h in xrows[0]], len(xrows) - 1],
         [[str(h) for h in x.columns], len(x)], oracle_how="openpyxl")
    c.eq("xlsx and csv carry the same amounts", sorted(str(Decimal(str(v))) for v in frame[value]),
         sorted(str(Decimal(str(r[2]))) for r in xrows[1:]), oracle_how="openpyxl vs stdlib csv")
    # Derived variants of the real file: Arabic-Indic digits, and cp1256 bytes.
    indic = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
    lines = path.read_bytes().decode("utf-8-sig").splitlines()
    body = [lines[0]] + [";".join([a, b, v.translate(indic)]) for a, b, v in (ln.split(";") for ln in lines[1:])]
    ipath = WORK / "qa_budget_indic.csv"
    ipath.write_text("\n".join(body) + "\n", encoding="utf-8")
    it_ = load_table(ipath).frame
    c.eq("Arabic-Indic amounts are kept as text, never mis-parsed", [r[2].translate(indic) for r in rows],
         [str(v) for v in it_[value]], oracle_how="str.translate")
    try:
        cast = fa.transform(it_, cast_columns_operation([{"column": value, "to": "number"}])).frame
        outcome = [_cents(v) for v in cast[value]]
        c.eq("cast of Arabic-Indic digits, if accepted, is exact", [_cents(Decimal(r[2])) for r in rows], outcome,
             oracle_how="Decimal of the Western-digit original")
    except Exception as error:  # noqa: BLE001
        c.checks.append({"check": "cast of Arabic-Indic digits refused (not mis-parsed)", "kind": "expected_refusal",
                         "oracle": ["ValidationError"], "aidk": type(error).__name__,
                         "match": type(error).__name__ == "ValidationError", "why": "no locale digit folding"})
    cpath = WORK / "qa_budget_cp1256.csv"
    cpath.write_bytes(path.read_bytes().decode("utf-8-sig").encode("cp1256"))
    c.refusal("cp1256 twin under default utf-8 refused", lambda: load_table(cpath), ("EncodingError",), "never guessed")
    cp = load_table(cpath, options=LoadOptions(encoding="cp1256")).frame
    c.eq("cp1256 twin: same Arabic items and amounts", sorted(f"{a}|{b}|{v}" for a, b, v in rows),
         sorted(f"{a}|{b}|{v}" for a, b, v in zip(cp.iloc[:, 0], cp.iloc[:, 1], cp.iloc[:, 2])), oracle_how="stdlib")


def case_b5_insee_codes(c: Case) -> None:
    from aidatasetkit.ingestion import load_table

    path = RAW / "insee_dep_2026.csv"
    header, rows = _csv_rows(path)
    frame = load_table(path).frame
    c.eq("departements rows x cols", [len(rows), len(header)], list(frame.shape), oracle_how="stdlib csv")
    for col in ("DEP", "REG", "CHEFLIEU"):
        src = _col(header, rows, col)
        c.eq(f"departements {col}: codes whose leading zeros are lost (NEW-R6-007)", 0,
             sum(1 for a, v in zip(src, frame[col]) if a != str(v)), oracle_how="stdlib csv text vs loaded value")
    cpath = RAW / "insee_com_2026.csv"
    header, rows = _csv_rows(cpath)
    frame = load_table(cpath).frame
    c.eq("communes rows x cols", [len(rows), len(header)], list(frame.shape), oracle_how="stdlib csv")
    def as_code(v: Any) -> str:
        if v != v:
            return ""
        if isinstance(v, float) and v.is_integer():
            return str(int(v))  # forgive the float spelling; count only codes whose digits are lost
        return str(v)

    c.observe("communes code column dtypes", {k: str(frame[k].dtype) for k in ("COM", "REG", "COMPARENT")})
    for col in ("COM", "REG", "COMPARENT"):
        src = _col(header, rows, col)
        lost = sum(1 for a, v in zip(src, frame[col]) if a != as_code(v))
        c.eq(f"communes {col}: codes whose leading zeros are lost (NEW-R6-007)", 0, lost,
             oracle_how="stdlib csv text vs loaded value")
    reg = Counter(_col(header, rows, "REG"))
    c.observe("distinct REG codes source vs loaded", [len(reg), int(frame["REG"].nunique(dropna=False))])


def case_c1_accounting_formats_control(c: Case) -> None:
    """SYNTHETIC control derived from real HMT amounts: formats not seen in the real files."""
    from aidatasetkit import AIDataFacade
    from aidatasetkit.ingestion import load_table
    from aidatasetkit.transform import cast_columns_operation, parse_dates_operation

    header, rows = _csv_rows(RAW / "hmt_2024_01.csv", encoding="utf-8-sig")
    amounts = [r[header.index("Amount")].strip() for r in rows][:8]
    variants = {"parentheses": lambda a: f"({a}.50)", "pound_sign": lambda a: f"£{a}.50",
                "european": lambda a: a.replace(",", ".") + ",50"}
    fa = AIDataFacade.for_analytics()
    for name, fn in variants.items():
        path = WORK / f"control_{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["account", "amount"])
            for i, a in enumerate(amounts):
                writer.writerow([f"ACC{i}", fn(a)])
        frame = load_table(path).frame
        c.eq(f"{name}: amounts kept verbatim as text", [fn(a) for a in amounts], [str(v) for v in frame["amount"]],
             oracle_how="written text")
        c.refusal(f"{name}: cast to number refused", lambda f=frame: fa.transform(
            f, cast_columns_operation([{"column": "amount", "to": "number"}])), ("ValidationError",),
            "no locale guessing for accounting formats")
    mixed = WORK / "control_dates.csv"
    mixed.write_text("d,v\n2024-01-03,1\n03/01/2024,2\n3 Jan 2024,3\n", encoding="utf-8")
    frame = load_table(mixed).frame
    c.refusal("mixed date formats refused by single-format parse_dates",
              lambda: fa.transform(frame, parse_dates_operation(["d"], format="%d/%m/%Y")), ("ValidationError",),
              "a date the format does not describe is not guessed")
    c.notes.append("SYNTHETIC control derived from real HMT amounts; not counted as a real-world dataset")


CASES: dict[str, dict[str, Any]] = {
    "A1_breast_cancer": dict(fn=case_a1_breast_cancer, sources=[], fmt="in-memory (sklearn bundled)",
                             caps="profiling;statistics;ttest;classification workflow"),
    "A2_wine_quality": dict(fn=case_a2_wine, sources=["uci186.zip"], fmt="csv ';'",
                            caps="delimiter detection;statistics;segments;compare_datasets;regression"),
    "A3_bike_sharing": dict(fn=case_a3_bike_sharing, sources=["uci275.zip"], fmt="csv",
                            caps="parse_dates;aggregate_by_period;detect_trend;forecast;backtest;seasonality"),
    "A4_student_performance": dict(fn=case_a4_student, sources=["uci320.zip"], fmt="csv ';' (nested zip)",
                                   caps="compare_segments;mann_whitney;categorical_association"),
    "A5_heart_cleveland": dict(fn=case_a5_heart, sources=["uci45.zip"], fmt=".data (headerless csv)",
                               caps="refusal;header=False;'?' sentinel;replace_values;cast;quality"),
    "A6_air_quality": dict(fn=case_a6_air_quality, sources=["uci360.zip"], fmt="xlsx + csv",
                           caps="xlsx ingestion;-200 sentinel;daily aggregation;duplicate-header refusal"),
    "A7_online_shoppers": dict(fn=case_a7_online_shoppers, sources=["uci468.zip"], fmt="csv",
                               caps="segments;percentile ranks;CLI audit;evidence privacy"),
    "A8_palmer_penguins": dict(fn=case_a8_penguins, sources=["penguins.csv"], fmt="csv ('NA' tokens)",
                               caps="profiling missing;statistics;visualization;segment profiles"),
    "A9_world_bank_gdp": dict(fn=case_a9_world_bank, sources=["wb_gdp.zip"], fmt="csv UTF-8 BOM + preamble",
                              caps="refusal;BOM;unpivot;period_over_period"),
    "A9b_world_bank_gdp_arabic": dict(fn=case_a9b_world_bank_arabic, sources=["wb_gdp_ar.zip"],
                                      fmt="csv UTF-8 BOM Arabic; derived cp1256",
                                      caps="Arabic text;encodings;detect_encoding"),
    "A9c_world_bank_json": dict(fn=case_a9c_world_bank_json, sources=["wb_gdp_3.json"], fmt="json",
                                caps="json refusal;json records;flatten_records"),
    "A10_chinook_sqlite": dict(fn=case_a10_chinook, sources=["chinook.sqlite"], fmt="sqlite",
                               caps="sqlite table=;cast;derive;validate_relationship;cross_dataset_aggregate;"
                                    "m:n refusal;AI context privacy"),
    "A10b_chinook_json": dict(fn=case_a10b_chinook_json, sources=["chinook_data.json"], fmt="json",
                              caps="json refusal;json records;null handling"),
    "B1_uk_hmt_spend": dict(fn=case_b1_uk_hmt_spend, sources=["hmt_2024_01.csv", "hmt_2024_03.csv"],
                            fmt="csv UTF-8 BOM, amounts ' 632,000 '",
                            caps="accounting ledger;thousands separators;Decimal totals by account/month;duplicates"),
    "B2_uk_hmrc_spend": dict(fn=case_b2_uk_hmrc_spend, sources=["hmrc_2024_11.csv"], fmt="csv Windows-1252",
                             caps="accounting ledger;encoding refusal;negatives (credits);split transactions;Decimal"),
    "B3_uci_online_retail": dict(fn=case_b3_online_retail, sources=["uci352.zip"], fmt="xlsx 541,909 rows",
                                 caps="sales transactions;cancellations;duplicates;Decimal revenue by country/month"),
    "B4_qatar_budget_arabic": dict(fn=case_b4_qatar_budget_arabic, sources=["qa_budget_ar.csv", "qa_budget_ar.xlsx"],
                                   fmt="csv ';' UTF-8 BOM Arabic headers + xlsx; derived Arabic-Indic and cp1256",
                                   caps="Arabic budget;pivot;reconciliation;Arabic-Indic digits;cp1256"),
    "B5_insee_geo_codes": dict(fn=case_b5_insee_codes, sources=["insee_dep_2026.csv", "insee_com_2026.csv"],
                               fmt="csv quoted codes with leading zeros", caps="code preservation (leading zeros)"),
    "C1_accounting_formats_control": dict(fn=case_c1_accounting_formats_control, sources=["hmt_2024_01.csv"],
                                          fmt="SYNTHETIC csv derived from HMT amounts",
                                          caps="(1,234.50) / £ / 1.234,50 refusal;mixed date formats"),
}


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #


def run_case(case_id: str) -> dict[str, Any]:
    c = Case(case_id)
    for source in CASES[case_id]["sources"]:
        path, pinned = RAW / source, SOURCES[source]["sha256"]
        if not path.exists() or _sha256(path) != pinned:
            out = c.result()
            out["status"] = "unverified"
            out["error"] = f"{source} is missing or does not match its pinned sha256; not run"
            return out
    try:
        CASES[case_id]["fn"](c)
        out = c.result()
    except Exception as error:  # noqa: BLE001 - an unexpected crash is a finding
        out = c.result()
        out["status"] = "error"
        out["error"] = f"{type(error).__name__}: {str(error)[:500]}"
        out["traceback"] = traceback.format_exc()[-2500:]
    return out


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(var, "1")
    env.setdefault("MPLBACKEND", "Agg")
    return env


def run_isolated(case_id: str, python: str, mem_mb: int, timeout: int = 900) -> dict[str, Any]:
    cap = mem_mb * 1024 * 1024

    def limit() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    start = time.perf_counter()
    proc = subprocess.Popen([python, str(Path(__file__).resolve()), "run-case", case_id],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=limit,
                            env=_child_env())
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
    wall = time.perf_counter() - start
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        result = json.loads(out.decode("utf-8").strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        result = {"case": case_id, "status": "error", "error": "no JSON from child",
                  "stderr": err.decode("utf-8", "replace")[-2000:], "returncode": proc.returncode}
    result["wall_seconds"] = round(wall, 2)
    result["_children_maxrss_kb"] = usage.ru_maxrss
    return result


def environment(python: str) -> dict[str, Any]:
    code = ("import json,sys,platform,pandas,numpy,scipy,sklearn;"
            "print(json.dumps({'python':platform.python_version(),'pandas':pandas.__version__,"
            "'numpy':numpy.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__}))")
    versions = json.loads(subprocess.run([python, "-c", code], capture_output=True, text=True,
                                         env=_child_env()).stdout)
    cpu = ""
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in subprocess.run(["lscpu"], capture_output=True, text=True)
                   .stdout.splitlines() if l.startswith("Model name"))
    except Exception:  # noqa: BLE001
        cpu = platform.processor()
    mem_kb = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemTotal"))
    return {**versions, "cpu": cpu, "ram_gib": round(mem_kb / 1024 / 1024, 1), "os": platform.platform(),
            "interpreter": python}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--repin", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--cases", nargs="*", default=None)
    r.add_argument("--python", default=sys.executable)
    r.add_argument("--mem-mb", type=int, default=DEFAULT_MEM_MB)
    r.add_argument("--out", type=Path, default=None)
    one = sub.add_parser("run-case")
    one.add_argument("case")
    sub.add_parser("list")
    args = parser.parse_args(argv)
    if args.cmd == "download":
        print(json.dumps(download(args.repin), indent=1))
        return 0
    if args.cmd == "list":
        print("\n".join(CASES))
        return 0
    if args.cmd == "run-case":
        start = time.perf_counter()
        result = run_case(args.case)
        result["inprocess_seconds"] = round(time.perf_counter() - start, 2)
        result["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        result["peak_rss_grandchildren_mb"] = round(
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    if not EXT.exists():
        print(f"data cache {DATA} is absent; run `download` first", file=sys.stderr)
        return 2
    results = []
    for case_id in args.cases or list(CASES):
        res = run_isolated(case_id, args.python, args.mem_mb)
        results.append(res)
        print(f"{case_id:28} {res['status']:6} checks={res.get('n_checks')} failed={res.get('n_failed')} "
              f"wall={res['wall_seconds']}s rss={res.get('peak_rss_mb')}MB", flush=True)
    doc = {"environment": environment(args.python), "mem_cap_mb": args.mem_mb, "results": results}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if all(r["status"] == "pass" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
