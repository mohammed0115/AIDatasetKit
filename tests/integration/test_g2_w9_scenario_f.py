"""Scenario F (GEN2_EXECUTION_PLAN §3, W9): multimodal alignment by sample id.

Three modalities describe the same samples: images as a ``TensorBatch``, texts
as kit-style records (``RecordsFrame``) and audio as a plain list of ids, each
in its own order and each missing a few samples. Pass condition: split
consistency across modalities by sample id -- the folds are drawn once over
sample ids (group-aware), so in every fold each modality evaluates exactly the
same samples, no sample and no group is on both sides, and an existing
per-modality split that disagrees is found.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import aidatasetkit
from aidatasetkit.core.exceptions import AlignmentError
from aidatasetkit.interop import (
    ArrayBatch,
    align_samples,
    check_split_consistency,
    load_records,
    split_by_sample,
)

MAKER = Path(aidatasetkit.__file__).parent.parent / "examples" / "kit_records" / "make_fixtures.py"
N = 48


def _maker(tmp_path: Path):  # noqa: ANN202 - a module object
    spec = importlib.util.spec_from_file_location("make_fixtures", MAKER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HERE = tmp_path
    return module


def _sample(i: int) -> str:
    return f"sample{i:03d}"


def _group(i: int) -> str:
    return f"scene{i // 4:02d}"  # four near-identical shots per scene


def _split(i: int) -> str:
    return "test" if (i // 4) % 4 == 0 else "train"  # whole scenes per split


def _text_records(tmp_path: Path, *, broken: set[int] = frozenset()):  # noqa: ANN202
    """Text records for samples 2..N-1 in reverse order, kit format, same sample ids."""
    maker = _maker(tmp_path)
    rng = np.random.default_rng(1)
    columns = [
        maker.col("sample_id", "id", "string", False, "the shared sample id"),
        maker.col("ref", "path", "string", False, "row of the caption"),
        maker.col("label", "target", "string", True, "label"),
        maker.col("split", "split", "string", True, "split"),
        maker.col("group_id", "group", "string", False, "scene"),
        *(maker.col(f"feat.ngram.{j:02d}", "feature", "float64", False, "n-grams", "ngram",
                    "L2") for j in range(6)),
        maker.col("language", "qa", "string", False, "language hint"),
    ]
    rows = []
    for i in reversed(range(2, N)):
        split = ("train" if _split(i) == "test" else "test") if i in broken else _split(i)
        rows.append([_sample(i), f"row:{i}", "cat" if i % 2 else "dog", split, _group(i),
                     *np.round(rng.normal(size=6), 6), "en"])
    maker.write("captions", "aitextkit", "1.0.0", columns, rows, {"ngram": "n-grams"},
                {"features": ["ngram"]})
    return load_records(tmp_path / "captions" / "records.csv")


def _modalities(tmp_path: Path):  # noqa: ANN202
    rng = np.random.default_rng(0)
    image_index = [i for i in range(N) if i != 5]
    images = ArrayBatch(rng.integers(0, 255, (len(image_index), 4, 4, 3)).astype(np.uint8),
                        tuple(_sample(i) for i in image_index))
    captions = _text_records(tmp_path)
    audio_ids = [_sample(i) for i in rng.permutation(N) if i != 40]
    return images, captions, audio_ids


def test_scenario_f_folds_agree_across_modalities_by_sample_id(tmp_path: Path) -> None:
    images, captions, audio_ids = _modalities(tmp_path)
    alignment = align_samples({"image": images, "text": captions, "audio": audio_ids})
    expected = sorted({_sample(i) for i in range(2, N)} - {_sample(5), _sample(40)})
    assert list(alignment.sample_ids) == expected
    assert alignment.unmatched == {"image": 3, "text": 2, "audio": 3}

    groups = {s: _group(int(s[-3:])) for s in alignment.sample_ids}
    folds = split_by_sample(alignment, groups=groups, n_splits=4)
    sources = {"image": images.sample_ids, "text": captions.sample_ids, "audio": audio_ids}
    evaluated: list[str] = []
    for fold in range(folds.n_splits):
        evaluate = set(folds.sample_ids(fold))
        train = set(folds.sample_ids(fold, side="train"))
        assert not evaluate & train
        assert not {groups[s] for s in evaluate} & {groups[s] for s in train}
        for modality, ids in sources.items():
            train_pos, eval_pos = folds.positions(modality, fold)
            assert {ids[p] for p in eval_pos} == evaluate, modality
            assert {ids[p] for p in train_pos} == train, modality
        evaluated.extend(evaluate)
    assert sorted(evaluated) == expected

    # Rows of each modality, reordered to the alignment, line up sample by sample.
    text_rows = alignment.take("text", captions.frame())
    assert list(text_rows["sample_id"]) == expected
    image_rows = alignment.take("image", images)
    assert image_rows.shape == (len(expected), 4, 4, 3)


def test_the_kit_split_columns_are_checked_for_consistency(tmp_path: Path) -> None:
    images, captions, _ = _modalities(tmp_path)
    image_split = {s: _split(int(s[-3:])) for s in images.sample_ids}
    text_split = dict(zip(captions.sample_ids, captions.split_series(), strict=True))
    groups = dict(zip(captions.sample_ids, captions.group_series(), strict=True))
    report = check_split_consistency({"image": image_split, "text": text_split},
                                     groups=groups)
    assert report.consistent, report.guidance.summary
    report.raise_if_inconsistent()


def test_a_modality_that_moved_samples_is_found(tmp_path: Path) -> None:
    images, _, _ = _modalities(tmp_path)
    broken = _text_records(tmp_path / "broken", broken={9, 10})
    image_split = {s: _split(int(s[-3:])) for s in images.sample_ids}
    text_split = dict(zip(broken.sample_ids, broken.split_series(), strict=True))
    groups = dict(zip(broken.sample_ids, broken.group_series(), strict=True))
    report = check_split_consistency({"image": image_split, "text": text_split},
                                     groups=groups)
    assert report.conflicting_samples == 2
    assert set(report.conflict_examples) == {_sample(9), _sample(10)}
    assert report.groups_across_splits == 1 and list(report.group_examples) == ["scene02"]
    with pytest.raises(AlignmentError, match="Inconsistent splits"):
        report.raise_if_inconsistent()
    # The text records alone also refuse their predefined split: scene02 spans both.
    with pytest.raises(AlignmentError, match="1 group"):
        broken.split_frames()


def test_alignment_never_modifies_its_inputs(tmp_path: Path) -> None:
    images, captions, audio_ids = _modalities(tmp_path)
    before_images = np.asarray(images).copy()
    before_text = captions.frame()
    before_audio = list(audio_ids)
    alignment = align_samples({"image": images, "text": captions, "audio": audio_ids})
    split_by_sample(alignment, groups={s: _group(int(s[-3:])) for s in alignment.sample_ids},
                    n_splits=3)
    taken = alignment.take("text", captions.frame())
    taken.iloc[:, 0] = "changed"
    np.testing.assert_array_equal(np.asarray(images), before_images)
    pd.testing.assert_frame_equal(captions.frame(), before_text)
    assert audio_ids == before_audio
