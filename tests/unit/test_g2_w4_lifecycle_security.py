"""G2-LIF-02 security: tampering, untrusted types and path traversal are refused before loading.

Each refusal is checked to happen *before* anything is deserialised: the
crafted types below record every construction in ``CONSTRUCTED``, and that
list must stay empty whenever the library refuses.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

skops_io = pytest.importorskip("skops.io")

from aidatasetkit.core.exceptions import (  # noqa: E402
    ArtifactIntegrityError,
    ModelArtifactError,
    UntrustedTypeError,
)
from aidatasetkit.lifecycle import MANIFEST_FILE, MODEL_FILE, load_model, save_model  # noqa: E402
from aidatasetkit.profiling import TaskDetector  # noqa: E402
from aidatasetkit.security.offline import scan_package_for_forbidden_patterns  # noqa: E402
from aidatasetkit.training import ModelTrainer  # noqa: E402

#: Every construction of a crafted object lands here.
CONSTRUCTED: list[str] = []


class Crafted:
    """Stands in for a hostile object: its state hook records that it ran."""

    def __init__(self) -> None:
        self.marker = "planted"

    def __setstate__(self, state: dict) -> None:
        CONSTRUCTED.append("Crafted.__setstate__")
        self.__dict__.update(state)


@pytest.fixture(autouse=True)
def _clean() -> None:
    CONSTRUCTED.clear()


@pytest.fixture
def saved(tmp_path: Path) -> Path:
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"a": rng.normal(size=120), "b": rng.choice(["x", "y"], 120)})
    frame["y"] = np.where(frame["a"] > 0, "p", "q")
    profile = TaskDetector().detect(frame["y"], target_name="y")
    result = ModelTrainer().train(frame, target="y", model="logistic_regression",
                                  target_profile=profile)
    save_model(result, tmp_path / "model")
    return tmp_path / "model"


def _replace_model_bytes(path: Path, data: bytes) -> None:
    """Swap model.skops and re-sign the manifest, as a forger with write access would."""
    (path / MODEL_FILE).write_bytes(data)
    manifest = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))
    manifest["files"][MODEL_FILE] = {"sha256": hashlib.sha256(data).hexdigest(),
                                     "bytes": len(data)}
    (path / MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def spy(monkeypatch) -> list[str]:
    """Records every call into skops' deserialiser."""
    calls: list[str] = []
    original = skops_io.loads

    def recording(*args, **kwargs):
        calls.append("loads")
        return original(*args, **kwargs)

    monkeypatch.setattr(skops_io, "loads", recording)
    return calls


# --------------------------------------------------------------------------- #
# Integrity
# --------------------------------------------------------------------------- #


def test_one_modified_byte_is_refused_before_deserialising(saved: Path, spy) -> None:
    data = bytearray((saved / MODEL_FILE).read_bytes())
    data[len(data) // 2] ^= 0x01
    (saved / MODEL_FILE).write_bytes(bytes(data))
    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        load_model(saved)
    assert spy == []


def test_a_truncated_or_oversized_file_is_refused(saved: Path, spy) -> None:
    data = (saved / MODEL_FILE).read_bytes()
    with pytest.raises(ArtifactIntegrityError, match="max_model_bytes"):
        load_model(saved, max_model_bytes=len(data) - 1)
    (saved / MODEL_FILE).write_bytes(data[:-10])
    with pytest.raises(ArtifactIntegrityError, match="truncated"):
        load_model(saved)
    assert spy == []


def test_a_valid_load_goes_through_the_deserialiser_once(saved: Path, spy) -> None:
    load_model(saved)
    assert spy == ["loads"]


# --------------------------------------------------------------------------- #
# Trusted types
# --------------------------------------------------------------------------- #


def test_a_crafted_type_is_refused_and_never_constructed(saved: Path, spy) -> None:
    _replace_model_bytes(saved, skops_io.dumps({"estimator": Crafted()}))
    with pytest.raises(UntrustedTypeError) as caught:
        load_model(saved)
    name = f"{__name__}.Crafted"
    assert caught.value.types == (name,)
    assert name in str(caught.value) and "trusted=" in str(caught.value)
    assert CONSTRUCTED == [] and spy == []


def test_trust_is_the_gate_a_named_type_is_constructed_only_when_trusted(saved: Path) -> None:
    _replace_model_bytes(saved, skops_io.dumps({"estimator": Crafted()}))
    with pytest.raises(ModelArtifactError, match="does not hold the objects"):
        load_model(saved, trusted=[f"{__name__}.Crafted"])
    assert CONSTRUCTED == ["Crafted.__setstate__"]


def test_a_function_reference_is_refused(saved: Path, spy) -> None:
    _replace_model_bytes(saved, skops_io.dumps({"estimator": os.system}))
    with pytest.raises(UntrustedTypeError) as caught:
        load_model(saved)
    assert any("system" in name for name in caught.value.types)
    assert spy == []


@pytest.mark.parametrize("trusted", [True, "everything", [""], [3]])
def test_trusting_everything_is_not_offered(saved: Path, trusted) -> None:
    with pytest.raises(ModelArtifactError, match="trusted"):
        load_model(saved, trusted=trusted)


def test_a_file_that_is_not_skops_is_refused(saved: Path, spy) -> None:
    _replace_model_bytes(saved, b"PK\x03\x04 not a skops archive")
    with pytest.raises(ModelArtifactError, match="not a readable skops file"):
        load_model(saved)
    assert spy == []


# --------------------------------------------------------------------------- #
# File names from the manifest
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "name",
    ["../model.skops", "/etc/passwd", "sub/model.skops", "..\\model.skops", "..", ".",
     "model.skops\x00", ""],
)
def test_path_traversal_in_manifest_file_names_is_refused(saved: Path, name: str, spy) -> None:
    location = saved / MANIFEST_FILE
    manifest = json.loads(location.read_text(encoding="utf-8"))
    manifest["files"] = {name: manifest["files"][MODEL_FILE]}
    location.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="path traversal"):
        load_model(saved)
    assert spy == []


def test_an_extra_listed_file_is_refused(saved: Path) -> None:
    location = saved / MANIFEST_FILE
    manifest = json.loads(location.read_text(encoding="utf-8"))
    manifest["files"]["other.bin"] = {"sha256": "0" * 64}
    location.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="exactly one file"):
        load_model(saved)


def test_symbolic_links_are_refused(saved: Path, tmp_path: Path, spy) -> None:
    outside = tmp_path / "outside.skops"
    outside.write_bytes((saved / MODEL_FILE).read_bytes())
    (saved / MODEL_FILE).unlink()
    os.symlink(outside, saved / MODEL_FILE)
    with pytest.raises(ArtifactIntegrityError, match="not a regular file"):
        load_model(saved)
    real_manifest = tmp_path / "manifest-copy.json"
    real_manifest.write_bytes((saved / MANIFEST_FILE).read_bytes())
    (saved / MANIFEST_FILE).unlink()
    os.symlink(real_manifest, saved / MANIFEST_FILE)
    with pytest.raises(ArtifactIntegrityError, match="not a regular file"):
        load_model(saved)
    assert spy == []


def test_the_lifecycle_package_spells_no_pickle_or_joblib() -> None:
    import aidatasetkit.lifecycle as lifecycle

    root = Path(lifecycle.__file__).parent
    assert scan_package_for_forbidden_patterns(root) == []
    for path in root.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "import pickle" not in text and "import joblib" not in text
