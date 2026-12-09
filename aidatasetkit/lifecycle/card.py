"""A model card generated only from a manifest (G2-LIF-05).

Every field on the card is a value read from ``manifest.json`` at a key the
field names (a ``/``-separated path such as ``model/name`` or
``files/model.skops/sha256``). Nothing is computed, rounded or invented; a
reader can check any line against the manifest, and a test does.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from aidatasetkit.core.exceptions import ModelArtifactError
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.lifecycle.files import read_manifest
from aidatasetkit.lifecycle.types import (
    CardField,
    CardSection,
    LoadedModel,
    ModelCard,
    ModelManifest,
    SavedModel,
)

__all__ = ["manifest_value", "model_card"]

#: (section title, [(label, key)]) for the fixed fields; per-item sections follow.
_FIXED: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("Model", (
        ("Model", "model/name"),
        ("Kind", "model/kind"),
        ("Task", "model/task_type"),
        ("Estimator", "model/estimator_class"),
        ("Probabilities", "model/supports_predict_proba"),
        ("Random state", "model/random_state"),
        ("Saved at (UTC)", "created_at"),
        ("Library version", "library/version"),
        ("Model file SHA-256", "files/model.skops/sha256"),
    )),
    ("Target", (
        ("Target column", "target/name"),
        ("Classes", "target/classes"),
        ("Positive label", "target/positive_label"),
    )),
    ("Training data", (
        ("Training rows", "training/row_count"),
        ("Feature columns", "training/feature_count"),
        ("Model inputs after preprocessing", "training/transformed_feature_count"),
        ("Class weighting", "training/class_weighting"),
    )),
    ("Preprocessing", (
        ("Plan fingerprint", "preprocessing/plan_fingerprint"),
        ("Numeric columns", "preprocessing/numeric"),
        ("Nominal columns", "preprocessing/nominal"),
        ("Binary columns", "preprocessing/binary"),
        ("Ordinal columns", "preprocessing/ordinal"),
        ("Excluded columns", "preprocessing/excluded"),
        ("Held for review", "preprocessing/review"),
    )),
    ("Calibration", (("Calibration", "calibration"),)),
    ("Environment at save time", (
        ("Python", "environment/python"),
        ("scikit-learn", "environment/scikit-learn"),
        ("NumPy", "environment/numpy"),
        ("pandas", "environment/pandas"),
        ("SciPy", "environment/scipy"),
        ("skops", "environment/skops"),
    )),
    ("Trust", (("Types needing the caller's trust", "trust/requires_caller_trust"),)),
)


def manifest_value(manifest: Mapping[str, Any], key: str) -> Any:
    """The value at a ``/``-separated key of a manifest dictionary.

    A list index is a number (``signature/columns/0``). Raises ``KeyError``
    when the key is absent, so a card can never cite a key that is not there.
    """
    value: Any = manifest
    for part in key.split("/"):
        if isinstance(value, list):
            value = value[int(part)]
        elif isinstance(value, Mapping):
            value = value[part]
        else:
            raise KeyError(key)
    return value


def model_card(source: Any) -> ModelCard:
    """Build the model card of a saved or loaded model from its manifest only.

    Args:
        source: A :class:`LoadedModel`, a :class:`SavedModel`, a
            :class:`ModelManifest`, a manifest dictionary, or the path of a
            saved model directory (only ``manifest.json`` is read).
    """
    manifest = _manifest_of(source)
    data = manifest.to_dict()
    sections = [
        CardSection(title, tuple(CardField(label, key, manifest_value(data, key))
                                 for label, key in fields))
        for title, fields in _FIXED
    ]
    sections.insert(2, _indexed("Inputs (signature)", data, "signature/columns", _column_label))
    sections.append(_indexed("Validation evidence", data, "evidence", _evidence_label))
    sections.append(CardSection("Metadata", tuple(
        CardField(str(k), f"metadata/{k}", v) for k, v in sorted(data["metadata"].items())
    )))
    name = str(data["model"]["name"])
    sha = str(manifest.model_sha256)
    return ModelCard(
        model_name=name,
        sha256=sha,
        sections=tuple(sections),
        guidance=_guidance(manifest),
        markdown=_markdown(name, sections),
    )


def _manifest_of(source: Any) -> ModelManifest:
    if isinstance(source, ModelManifest):
        return source
    if isinstance(source, (LoadedModel, SavedModel)):
        return source.manifest
    if isinstance(source, Mapping):
        return ModelManifest.from_dict(source)
    if isinstance(source, (str, os.PathLike)):
        return read_manifest(source)
    raise ModelArtifactError(
        f"model_card needs a LoadedModel, SavedModel, ModelManifest, manifest dict or path; "
        f"got {type(source).__name__}."
    )


def _indexed(title: str, data: Mapping[str, Any], key: str, label: Any) -> CardSection:
    items = manifest_value(data, key)
    return CardSection(title, tuple(
        CardField(label(item), f"{key}/{index}", item) for index, item in enumerate(items)
    ))


def _column_label(column: Mapping[str, Any]) -> str:
    return f"{column['name']} ({column['kind']}{', required' if column['required'] else ''})"


def _evidence_label(item: Mapping[str, Any]) -> str:
    return str(item.get("schema", "evidence")).split(".", 1)[-1]


def _render(value: Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, Mapping):
        return "; ".join(
            f"{k}: {_render(v)}" for k, v in sorted(value.items()) if v not in (None, [], {})
        )
    if isinstance(value, list):
        return ", ".join(_render(v) for v in value) if value else "none"
    return str(value)


def _markdown(name: str, sections: list[CardSection]) -> str:
    lines = [f"# Model card: {name}", "",
             "Every line below is a value from manifest.json; the key is shown after it.", ""]
    for section in sections:
        lines += [f"## {section.title}", ""]
        if not section.fields:
            lines += ["none", ""]
            continue
        lines += [f"- **{f.label}**: {_render(f.value)} `{f.key}`" for f in section.fields]
        lines.append("")
    return "\n".join(lines)


def _guidance(manifest: ModelManifest) -> Any:
    out_of_scope = [c.name for c in manifest.signature.columns if c.categories is None
                    and c.kind == "categorical"]
    return build_guidance(
        f"Model card of {manifest.model['name']} from its manifest: "
        f"{len(manifest.signature.columns)} input column(s), {len(manifest.evidence)} "
        "evidence record(s).",
        [
            None if manifest.evidence else (
                "The manifest holds no validation evidence, so the card cannot say how well "
                "the model performs."
            ),
            (f"Categories of {out_of_scope} were too many to list; unseen values there are "
             "not reported at inference." if out_of_scope else None),
        ],
        ["Keep the card with the model and re-generate it from the manifest after any change."],
    )
