"""A data card built from a profile and provenance only (G2-GOV-02).

The card is a list of fields, each a ``(label, key, value)`` where ``key`` is a
``/``-separated path into the card's ``source`` and ``value`` is the value
there, unchanged -- the same contract as the W4 model card. ``source`` holds:

* ``profile``: :meth:`DatasetProfile.to_dict` (from
  :class:`~aidatasetkit.profiling.DataProfiler`), minus the withheld keys;
* ``provenance``: the dataset and schema fingerprints (when a frame is
  given), the library and environment versions
  (:func:`~aidatasetkit.core.provenance.capture_environment`), how the data was
  loaded (an ingestion ``LoadMetadata``, which records no path and no value),
  the card's creation time and the privacy setting.

Privacy, following the library's defaults (``docs/privacy.md``): a column's
most frequent value is a raw cell, so it is **never** on a card. With
``redact_values=True`` (the default) the single real values that a summary
exposes -- a numeric column's minimum and maximum, histogram bin edges, a
datetime column's first and last timestamp -- are withheld too; every withheld
key is listed in :attr:`DataCard.withheld`. Counts, ratios, means, standard
deviations, quartiles and histogram counts remain.
"""

from __future__ import annotations

import datetime as _datetime
from collections.abc import Mapping
from typing import Any

import pandas as pd

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import GovernanceError
from aidatasetkit.core.fingerprint import ALGORITHM, dataset_fingerprint, schema_fingerprint
from aidatasetkit.core.provenance import capture_environment
from aidatasetkit.core.types import DatasetProfile
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.governance.types import DataCard
from aidatasetkit.lifecycle.card import manifest_value
from aidatasetkit.lifecycle.types import CardField, CardSection
from aidatasetkit.profiling import DataProfiler

__all__ = ["card_value", "data_card"]

#: Keys withheld from every column when ``redact_values`` is on (paths inside a column).
_EXTREMES: tuple[tuple[str, ...], ...] = (
    ("numeric", "minimum"), ("numeric", "maximum"), ("numeric", "histogram_bins"),
    ("datetime", "minimum"), ("datetime", "maximum"),
)

_DATASET_FIELDS: tuple[tuple[str, str], ...] = (
    ("Name", "provenance/dataset_name"),
    ("Rows", "profile/row_count"),
    ("Columns", "profile/column_count"),
    ("Duplicate rows", "profile/duplicate_row_count"),
    ("Duplicate row share", "profile/duplicate_row_ratio"),
    ("Missing cells", "profile/total_missing_count"),
    ("Missing cell share", "profile/total_missing_ratio"),
    ("Memory (bytes)", "profile/memory_usage_bytes"),
)

_PROVENANCE_FIELDS: tuple[tuple[str, str], ...] = (
    ("Dataset fingerprint", "provenance/dataset_fingerprint"),
    ("Schema fingerprint", "provenance/schema_fingerprint"),
    ("Card created at (UTC)", "provenance/created_at"),
    ("aidatasetkit", "provenance/environment/aidatasetkit"),
    ("Python", "provenance/environment/python"),
    ("NumPy", "provenance/environment/numpy"),
    ("pandas", "provenance/environment/pandas"),
    ("SciPy", "provenance/environment/scipy"),
    ("scikit-learn", "provenance/environment/scikit_learn"),
    ("Values redacted", "provenance/redact_values"),
    ("Source kind", "provenance/load/source_kind"),
    ("Format", "provenance/load/format"),
    ("Encoding", "provenance/load/encoding"),
    ("Load warnings", "provenance/load/warnings"),
)

_COLUMN_FIELDS: tuple[tuple[str, str], ...] = (
    ("Kind", "detected_kind"),
    ("dtype", "pandas_dtype"),
    ("Present values", "count"),
    ("Missing share", "missing_ratio"),
    ("Distinct values", "unique_count"),
    ("Looks like an identifier", "is_id_like"),
    ("Constant", "is_constant"),
    ("High cardinality", "is_high_cardinality"),
    ("Mean", "numeric/mean"),
    ("Standard deviation", "numeric/std"),
    ("Median", "numeric/median"),
    ("Lower quartile", "numeric/q25"),
    ("Upper quartile", "numeric/q75"),
    ("Minimum", "numeric/minimum"),
    ("Maximum", "numeric/maximum"),
    ("Zeros", "numeric/zero_count"),
    ("Negatives", "numeric/negative_count"),
    ("Mean text length", "text/mean_length"),
    ("Empty strings", "text/empty_string_count"),
    ("First timestamp", "datetime/minimum"),
    ("Last timestamp", "datetime/maximum"),
    ("Observed cadence", "datetime/observed_cadence"),
)

#: The ``/``-path reader shared with the model card.
card_value = manifest_value


def data_card(
    data: Any,
    *,
    name: str | None = None,
    load_metadata: Any = None,
    redact_values: bool = True,
    config: KitConfig | None = None,
) -> DataCard:
    """Build a data card from a frame (profiled here) or an existing profile.

    Args:
        data: A DataFrame, a ``LoadedTable`` from :func:`aidatasetkit.ingestion.load_table`
            (its ``metadata`` is used), or a
            :class:`~aidatasetkit.core.types.DatasetProfile` (then no fingerprint).
        name: A label for the dataset (metadata, not identity).
        load_metadata: An ingestion ``LoadMetadata`` (anything with ``to_dict()``).
        redact_values: Withhold minimum/maximum values and bin edges (default).
        config: Profiling thresholds for a frame.

    Raises:
        GovernanceError: For any other input.
    """
    frame, profile, load_metadata = _inputs(data, load_metadata, config)
    profile_dict, withheld = _sanitised(profile.to_dict(), redact_values)
    source = {"profile": profile_dict, "provenance": _provenance(frame, name, load_metadata,
                                                                 redact_values)}
    sections = [
        _section("Dataset", _DATASET_FIELDS, source),
        _section("Provenance", _PROVENANCE_FIELDS, source),
    ]
    for index, column in enumerate(profile_dict["column_profiles"]):
        prefix = f"profile/column_profiles/{index}"
        sections.append(_section(
            f"Column: {column['name']}",
            tuple((label, f"{prefix}/{key}") for label, key in _COLUMN_FIELDS), source,
        ))
    title = name or "dataset"
    return DataCard(
        name=title, sections=tuple(sections), source=source, withheld=tuple(withheld),
        guidance=_guidance(profile, frame is not None, redact_values, withheld),
        markdown=_markdown(title, sections, withheld),
    )


def _inputs(
    data: Any, load_metadata: Any, config: KitConfig | None
) -> tuple[pd.DataFrame | None, DatasetProfile, Any]:
    if isinstance(data, DatasetProfile):
        return None, data, load_metadata
    if not isinstance(data, pd.DataFrame) and isinstance(getattr(data, "frame", None),
                                                          pd.DataFrame):
        load_metadata = load_metadata or getattr(data, "metadata", None)
        data = data.frame
    if not isinstance(data, pd.DataFrame):
        raise GovernanceError(
            f"data_card needs a DataFrame, a LoadedTable or a DatasetProfile; got "
            f"{type(data).__name__}."
        )
    if load_metadata is not None and not callable(getattr(load_metadata, "to_dict", None)):
        raise GovernanceError("load_metadata must be an ingestion LoadMetadata (with to_dict()).")
    return data, DataProfiler(config).profile(data), load_metadata


def _sanitised(profile: dict[str, Any], redact: bool) -> tuple[dict[str, Any], list[str]]:
    withheld: list[str] = []
    for index, column in enumerate(profile["column_profiles"]):
        prefix = f"profile/column_profiles/{index}"
        column.pop("dominant_value", None)
        withheld.append(f"{prefix}/dominant_value")
        if not redact:
            continue
        for part, key in _EXTREMES:
            section = column.get(part)
            if isinstance(section, dict) and key in section:
                del section[key]
                withheld.append(f"{prefix}/{part}/{key}")
    return profile, withheld


def _provenance(
    frame: pd.DataFrame | None, name: str | None, load_metadata: Any, redact: bool
) -> dict[str, Any]:
    return {
        "dataset_name": name,
        "dataset_fingerprint": (
            None if frame is None else f"{ALGORITHM}:{dataset_fingerprint(frame)}"
        ),
        "schema_fingerprint": None if frame is None else schema_fingerprint(frame),
        "created_at": _datetime.datetime.now(_datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "environment": capture_environment().to_dict(),
        "load": None if load_metadata is None else dict(load_metadata.to_dict()),
        "redact_values": bool(redact),
    }


def _section(
    title: str, fields: tuple[tuple[str, str], ...], source: Mapping[str, Any]
) -> CardSection:
    present = []
    for label, key in fields:
        try:
            value = card_value(source, key)
        except (KeyError, IndexError, ValueError):
            continue
        if value is not None:
            present.append(CardField(label, key, value))
    return CardSection(title, tuple(present))


def _render(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) if value else "none"
    return str(value)


def _markdown(title: str, sections: list[CardSection], withheld: list[str]) -> str:
    lines = [f"# Data card: {title}", "",
             "Every line below is a value from the profile or provenance; its key follows it.",
             ""]
    for section in sections:
        lines += [f"## {section.title}", ""]
        lines += [f"- **{f.label}**: {_render(f.value)} `{f.key}`" for f in section.fields]
        lines.append("" if section.fields else "none\n")
    lines += ["## Withheld", "", f"{len(withheld)} value(s) withheld for privacy "
              "(most frequent values; extremes when redaction is on).", ""]
    return "\n".join(lines)


def _guidance(
    profile: DatasetProfile, fingerprinted: bool, redact: bool, withheld: list[str]
) -> Any:
    id_like = [str(c.name) for c in profile.column_profiles if c.is_id_like]
    return build_guidance(
        f"Data card of {profile.row_count} rows and {profile.column_count} columns from the "
        f"profile and provenance; {len(withheld)} value(s) withheld.",
        [
            None if fingerprinted else "Built from a profile without the frame, so the card "
            "has no dataset fingerprint to identify the exact data.",
            None if redact else "redact_values=False: minimum and maximum values are on the "
            "card; they are real values from the data.",
            "Column names, counts, quartiles and the median are on the card; on a small "
            "dataset a quartile can be one person's value, and a column name can be "
            "disclosive on its own.",
            (f"Columns {id_like[:5]} look like identifiers; do not share them with the data."
             if id_like else None),
            "The card describes the data; it says nothing about consent, licence or "
            "collection process. Add those yourself.",
        ],
        [
            "Keep the card with the dataset and re-generate it after any change.",
            "Add purpose, collection method, consent and licence in your own documentation.",
        ],
    )
