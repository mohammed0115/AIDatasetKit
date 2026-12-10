"""Write the three small, synthetic records fixtures in this folder.

Each sub-folder (``image``, ``text``, ``audio``) holds a ``records.csv`` and a
``schema.json`` in the format the image, text and audio kits write (schema
``<producer>.records`` 1.x, column roles id/path/target/group/split/feature/
qa/meta, the CSV dialect with its text-escape rule, feature families, the CSV's
SHA-256). Every value is generated here from a fixed seed: there is no real
image, text or sound behind any row, and no kit is imported.

    python examples/kit_records/make_fixtures.py

The same seed writes the same bytes, so the committed files can be checked
against this script.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ESCAPE_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
ESCAPE_MARK = "'"
CSV_DIALECT: dict[str, Any] = {
    "encoding": "utf-8", "delimiter": ",", "quotechar": '"', "line_terminator": "\n",
    "header": True, "null": "", "true": "true", "false": "false",
    "text_escape": {
        "applies_to": "string columns", "prefixes": list(ESCAPE_PREFIXES),
        "mark": ESCAPE_MARK,
        "rule": "a string cell starting with one of prefixes or with mark is written with "
                "mark in front; readers remove one leading mark",
    },
}


def col(name: str, role: str, dtype: str, nullable: bool, description: str,
        family: str | None = None, normalisation: str | None = None) -> dict[str, Any]:
    return {"name": name, "role": role, "dtype": dtype, "nullable": nullable,
            "description": description, "family": family, "normalisation": normalisation}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cell(value: Any, dtype: str) -> str:
    if value is None:
        return ""
    if dtype == "bool":
        return "true" if value else "false"
    if dtype == "float64":
        return repr(float(value))
    if dtype == "int64":
        return str(int(value))
    text = str(value)
    return ESCAPE_MARK + text if text.startswith((*ESCAPE_PREFIXES, ESCAPE_MARK)) else text


def write(folder: str, producer: str, version: str, columns: list[dict[str, Any]],
          rows: list[list[Any]], families: dict[str, str], settings: dict[str, Any]) -> None:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([c["name"] for c in columns])
    for row in rows:
        writer.writerow([cell(v, c["dtype"]) for v, c in zip(row, columns, strict=True)])
    data = buffer.getvalue().encode("utf-8")
    entries = []
    for name, description in families.items():
        members = [c for c in columns if c["family"] == name]
        entries.append({"name": name, "dims": len(members), "description": description,
                        "normalisation": members[0]["normalisation"]})
    sidecar = {
        "schema": f"{producer}.records",
        "schema_version": version,
        "producer": {"name": producer, "version": "0.0.0+fixture"},
        "index_fingerprint": sha(f"{producer}-fixture-index"),
        "rows": len(rows),
        "files": {"csv": {"name": "records.csv", "sha256": hashlib.sha256(data).hexdigest(),
                          "bytes": len(data)}, "parquet": None},
        "csv": CSV_DIALECT,
        "columns": columns,
        "feature_families": entries,
        "settings": settings,
        "excluded": {},
        "index_truncated": False,
        "qa_truncated": False,
        "guidance": {"summary": "Synthetic fixture; no real samples.", "caveats": [],
                     "next_steps": []},
        "caveats": [],
        "next_steps": [],
    }
    out = HERE / folder
    out.mkdir(parents=True, exist_ok=True)
    (out / "records.csv").write_bytes(data)
    (out / "schema.json").write_text(json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8", newline="\n")


def quantised_histogram(rng: np.random.Generator, labels: list[str], classes: list[str]
                        ) -> list[float]:
    """A sparse histogram bin: 0 for one class, a few shared values for a second,
    one-off values for the rest -- a weak per-feature association, as in real
    colour histograms on a small dataset."""
    zero, shared = rng.choice(len(classes), size=2, replace=False)
    levels = np.round(rng.uniform(0.05, 0.9, 5), 6)
    values = []
    for label in labels:
        k = classes.index(label)
        if k == zero:
            values.append(0.0)
        elif k == shared:
            values.append(float(rng.choice(levels)))
        else:
            values.append(float(np.round(rng.uniform(0.05, 0.9), 6)))
    return values


def image(rng: np.random.Generator) -> None:
    classes = ["apple", "banana", "cherry"]
    per_group = rng.permutation([classes[k % 3] for k in range(30)])
    labels = [str(per_group[i // 2]) for i in range(60)]
    groups = [f"g{(i // 2):02d}" for i in range(60)]
    split_of = {g: ("train" if k < 18 else "val" if k < 24 else "test")
                for k, g in enumerate(sorted(set(groups)))}
    color = [quantised_histogram(rng, labels, classes) if j % 4 == 0 else
             [float(np.round(rng.uniform(0.0, 0.3), 6)) for _ in labels] for j in range(16)]
    centre = {"apple": 0.0, "banana": 0.6, "cherry": -0.6}
    hog = [[float(np.round(centre[lab] * (j % 3 == 0) + rng.normal(0, 1), 6))
            for lab in labels] for j in range(16)]
    texture = [[float(np.round(rng.uniform(0, 1), 6)) for _ in labels] for _ in range(4)]
    columns = [
        col("image_id", "id", "string", False, "SHA-256 of the file bytes"),
        col("relpath", "path", "string", False, "file relative to the dataset root"),
        col("label", "target", "string", True, "label of the file"),
        col("split", "split", "string", True, "split of the file"),
        col("group_id", "group", "string", False, "near-duplicate and declared group"),
        *(col(f"feat.color.h{j:02d}", "feature", "float64", False, "hue histogram share",
              "color", "share of pixels, 0-1") for j in range(16)),
        *(col(f"feat.texture.t{j}", "feature", "float64", False, "texture statistic",
              "texture", "0-1") for j in range(4)),
        *(col(f"feat.hog.c{j:02d}", "feature", "float64", False, "HOG cell", "hog",
              "standardised") for j in range(16)),
        col("status", "qa", "string", False, "QA status"),
        col("blur_score", "qa", "float64", True, "blur check number"),
        col("leak", "qa", "bool", False, "the group has files in more than one split"),
        col("width", "meta", "int64", False, "width in pixels"),
        col("height", "meta", "int64", False, "height in pixels"),
        col("phash", "meta", "string", False, "perceptual hash (hex)"),
    ]
    rows = []
    for i, label in enumerate(labels):
        folder = "-dark" if i == 7 else label
        rows.append([
            sha(f"image-{i}"), f"{folder}/img_{i:03d}.png", label, split_of[groups[i]],
            groups[i], *(c[i] for c in color), *(t[i] for t in texture), *(h[i] for h in hog),
            "ok", None if i % 11 == 0 else float(np.round(rng.uniform(50, 400), 3)), False,
            64, 48, f"{int(rng.integers(0, 2**63)):016x}",
        ])
    write("image", "aiimagekit", "1.1.0", columns, rows,
          {"color": "hue histogram", "texture": "texture statistics", "hog": "HOG cells"},
          {"features": ["color", "texture", "hog"], "include_quality_as_features": False})


def text(rng: np.random.Generator) -> None:
    per_group = rng.permutation(["news" if k % 2 else "sport" for k in range(20)])
    labels: list[str | None] = [str(per_group[i // 2]) for i in range(40)]
    labels[5] = labels[17] = None
    groups = [f"t{(i // 2):02d}" for i in range(40)]
    split_of = {g: ("train" if k < 15 else "test") for k, g in enumerate(sorted(set(groups)))}
    columns = [
        col("text_id", "id", "string", False, "SHA-256 of the text in NFC"),
        col("ref", "path", "string", False, "row holding the text"),
        col("label", "target", "string", True, "label of the row (empty: unlabelled)"),
        col("split", "split", "string", True, "split of the row"),
        col("group_id", "group", "string", False, "duplicate cluster and declared group"),
        *(col(f"feat.length.{n}", "feature", "float64", False, "length", "length", "log1p")
          for n in ("log_chars", "log_words", "log_lines", "mean_word_chars")),
        *(col(f"feat.script.{n}", "feature", "float64", False, "script shares", "script",
              "0-1") for n in ("arabic_share", "latin_share", "other_share", "diacritic_ratio")),
        *(col(f"feat.ngram.{j:03d}", "feature", "float64", False, "hashed character n-grams",
              "ngram", "L2-normalised") for j in range(16)),
        col("status", "qa", "string", False, "QA status"),
        col("language", "qa", "string", False, "language hint"),
        col("pii_count", "qa", "int64", False, "e-mail addresses and phone numbers"),
        col("dialect_hint", "qa", "string", True, "possible dialectal features"),
        col("chars", "meta", "int64", False, "characters"),
        col("words", "meta", "int64", False, "words"),
    ]
    rows = []
    for i, label in enumerate(labels):
        shift = 0.4 if label == "news" else 0.0
        ngram = rng.normal(shift, 1, 16)
        ngram = ngram / np.linalg.norm(ngram)
        chars = int(rng.integers(20, 400))
        rows.append([
            sha(f"text-{i}"), f"row:{i + 2}", label, split_of[groups[i]], groups[i],
            *np.round([np.log1p(chars), np.log1p(chars / 5), 0.0, 5.0 + rng.normal()], 6),
            *np.round([0.9 + 0.05 * rng.random(), 0.05 * rng.random(), 0.0, rng.random() / 10], 6),
            *np.round(ngram, 6),
            "ok", "ar", int(i == 3), None if i % 3 else "dialect_marker", chars, chars // 5,
        ])
    write("text", "aitextkit", "1.0.0", columns, rows,
          {"length": "lengths", "script": "script shares", "ngram": "hashed n-grams"},
          {"features": ["length", "script", "ngram"], "ngram_dims": 16})


def audio(rng: np.random.Generator) -> None:
    classes = ["speech", "music", "noise"]
    per_group = rng.permutation([classes[k % 3] for k in range(10)])
    labels = [str(per_group[i // 3]) for i in range(30)]
    groups = [f"a{(i // 3):02d}" for i in range(30)]
    split_of = {g: ("train" if k < 7 else "test") for k, g in enumerate(sorted(set(groups)))}
    columns = [
        col("audio_id", "id", "string", False, "SHA-256 of the file bytes"),
        col("relpath", "path", "string", False, "file relative to the dataset root"),
        col("label", "target", "string", True, "label of the file"),
        col("split", "split", "string", True, "split of the file"),
        col("group_id", "group", "string", False, "near-duplicate and declared group"),
        *(col(f"feat.spectral.b{j}", "feature", "float64", False, "band energy", "spectral",
              "dB, standardised") for j in range(8)),
        *(col(f"feat.mfcc.c{j:02d}", "feature", "float64", False, "MFCC mean", "mfcc",
              "standardised") for j in range(12)),
        col("status", "qa", "string", False, "QA status"),
        col("quality_verdict", "qa", "string", True, "pass or fail"),
        col("snr_db", "qa", "float64", True, "estimated SNR, dB"),
        col("sample_rate", "meta", "int64", False, "sample rate in Hz"),
        col("duration_s", "meta", "float64", False, "duration in seconds"),
        col("transcript", "meta", "string", True, "speech-to-text output, never a feature"),
    ]
    rows = []
    for i, label in enumerate(labels):
        k = classes.index(label)
        transcript = None
        if label == "speech":
            first = labels.index("speech") == i
            transcript = "=1+1, said \"twice\"" if first else f"sample sentence {i}"
        rows.append([
            sha(f"audio-{i}"), f"{label}/clip_{i:03d}.wav", label, split_of[groups[i]],
            groups[i],
            *np.round(rng.normal(k * 0.5, 1, 8), 6), *np.round(rng.normal(0, 1, 12), 6),
            "ok", "pass", None if i % 7 == 0 else float(np.round(rng.uniform(5, 40), 3)),
            16000, float(np.round(rng.uniform(1, 5), 3)), transcript,
        ])
    write("audio", "aiaudiokit", "1.0.0", columns, rows,
          {"spectral": "band energies", "mfcc": "MFCC means"},
          {"features": ["spectral", "mfcc"]})


def main() -> None:
    image(np.random.default_rng(20261210))
    text(np.random.default_rng(20261211))
    audio(np.random.default_rng(20261212))


if __name__ == "__main__":
    main()
