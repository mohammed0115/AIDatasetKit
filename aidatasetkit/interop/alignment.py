"""Samples of several modalities, aligned by sample id; splits that agree (G2-INT-01).

Scenario F of the Gen II plan: an image, its caption and its recording are one
*sample* when they share a sample id. Every modality must then put that sample
on the same side of every split, and every sample of a group on one side, or a
model scored on "unseen" images has already seen their captions.

* :func:`align_samples` -- the samples every modality has, in one order, with
  the position of each in every source (a :class:`SampleAlignment`).
* :func:`split_by_sample` -- folds drawn **once over sample ids**
  (scikit-learn ``GroupKFold`` with groups, ``KFold`` without) and applied to
  every modality through the alignment (an :class:`AlignedFolds`): one sample
  id, or one group, is never in two folds' evaluation sets and never on both
  sides of one fold.
* :func:`check_split_consistency` -- an existing per-modality split assignment
  (for example the ``split`` column of each kit's records) checked for samples
  assigned differently in two modalities and for groups spanning two splits (a
  :class:`SplitConsistencyReport`).

What it does not do: decide which modality is right when two disagree, move
a sample between splits, or read any file. Splitters are scikit-learn's.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from aidatasetkit.core.exceptions import AlignmentError, InteropError
from aidatasetkit.core.guidance import Guidance, build_guidance
from aidatasetkit.interop.protocols import check_sample_ids

__all__ = [
    "ALIGNED_FOLDS_SCHEMA",
    "SAMPLE_ALIGNMENT_SCHEMA",
    "SPLIT_CONSISTENCY_SCHEMA",
    "AlignedFolds",
    "SampleAlignment",
    "SplitConsistencyReport",
    "align_samples",
    "check_split_consistency",
    "split_by_sample",
]

SAMPLE_ALIGNMENT_SCHEMA = "aidatasetkit.interop.sample_alignment/1"
ALIGNED_FOLDS_SCHEMA = "aidatasetkit.interop.aligned_folds/1"
SPLIT_CONSISTENCY_SCHEMA = "aidatasetkit.interop.split_consistency/1"
_EXAMPLES = 5


def _ids_of(source: Any, modality: str) -> tuple[str, ...]:
    """Sample ids of a source: a sequence of ids, a TensorBatch or RecordsFrame."""
    ids = getattr(source, "sample_ids", source)
    if isinstance(ids, Mapping):
        raise InteropError(f"Modality {modality!r}: give a sequence of sample ids, a "
                           "TensorBatch or a RecordsFrame, not a mapping.")
    try:
        return check_sample_ids(list(ids), where=f"modality {modality!r}")
    except InteropError as error:
        raise AlignmentError(str(error)) from error


@dataclass(frozen=True, slots=True)
class SampleAlignment:
    """Which samples every modality has, and where each one sits in each source.

    Attributes:
        modalities: The modality names, in the order given.
        sample_ids: The shared sample ids, sorted (the alignment order).
        positions: ``{modality: positions}``: ``positions[k]`` is the row of
            ``sample_ids[k]`` in that modality's source.
        source_sizes: Samples per modality before alignment.
        unmatched: ``{modality: n}``: samples of that modality that some other
            modality lacks (left out of the alignment).
        guidance: What was aligned and what was left out.
    """

    modalities: tuple[str, ...]
    sample_ids: tuple[str, ...]
    positions: Mapping[str, np.ndarray] = field(repr=False)
    source_sizes: Mapping[str, int]
    unmatched: Mapping[str, int]
    guidance: Guidance

    def __len__(self) -> int:
        return len(self.sample_ids)

    def take(self, modality: str, values: Any) -> Any:
        """``values`` of ``modality`` reordered to the alignment (rows or first axis).

        Accepts a NumPy array (or anything ``numpy.asarray`` reads, such as a
        TensorBatch), a pandas object (positional rows) or a sequence. The
        input is not modified.
        """
        if modality not in self.positions:
            raise AlignmentError(f"Unknown modality {modality!r}; known: {list(self.modalities)}.")
        where = self.positions[modality]
        if hasattr(values, "iloc"):
            if len(values) != self.source_sizes[modality]:
                raise AlignmentError(
                    f"{modality!r} had {self.source_sizes[modality]} samples at alignment; "
                    f"these values have {len(values)}.")
            return values.iloc[where].copy()
        array = np.asarray(values)
        if array.ndim == 0 or array.shape[0] != self.source_sizes[modality]:
            raise AlignmentError(
                f"{modality!r} had {self.source_sizes[modality]} samples at alignment; "
                f"these values have shape {array.shape}.")
        return array[where].copy()

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping (ids are counted, not listed)."""
        return {
            "schema": SAMPLE_ALIGNMENT_SCHEMA,
            "modalities": list(self.modalities),
            "aligned_samples": len(self.sample_ids),
            "source_sizes": dict(self.source_sizes),
            "unmatched": dict(self.unmatched),
            "guidance": self.guidance.to_dict(),
        }


def align_samples(
    sources: Mapping[str, Sequence[str] | Any],
    *,
    require_complete: bool = False,
) -> SampleAlignment:
    """Align several modalities on the sample ids they all have.

    Args:
        sources: ``{modality: ids}``; each value is a sequence of sample ids, or
            any object with a ``sample_ids`` attribute (a ``TensorBatch``, a
            ``RecordsFrame``).
        require_complete: Refuse when any sample is missing from any modality,
            instead of leaving it out.

    Returns:
        A :class:`SampleAlignment` over the shared ids, sorted.

    Raises:
        AlignmentError: Fewer than two modalities, an empty or repeated id in
            one modality, no shared sample, or (with ``require_complete``) a
            sample missing from a modality.
    """
    if not isinstance(sources, Mapping) or len(sources) < 2:
        raise AlignmentError("Alignment needs a mapping of at least two modalities to ids.")
    ids = {str(modality): _ids_of(source, str(modality)) for modality, source in sources.items()}
    sets = {modality: set(values) for modality, values in ids.items()}
    shared = set.intersection(*sets.values())
    union = set.union(*sets.values())
    unmatched = {modality: len(values - shared) for modality, values in sets.items()}
    if not shared:
        raise AlignmentError("No sample id is shared by every modality; check that they use "
                             "the same id (the sample, not the file hash of each modality).")
    if require_complete and shared != union:
        missing = {m: len(union - s) for m, s in sets.items() if union - s}
        raise AlignmentError(f"Samples are missing from some modalities: {missing} "
                             "(require_complete=True).")
    order = tuple(sorted(shared))
    positions: dict[str, np.ndarray] = {}
    for modality, values in ids.items():
        index = {sample: k for k, sample in enumerate(values)}
        where = np.fromiter((index[s] for s in order), dtype=np.intp, count=len(order))
        where.setflags(write=False)
        positions[modality] = where
    left_out = sorted(m for m, n in unmatched.items() if n)
    guidance = build_guidance(
        f"{len(order)} sample(s) are present in all {len(ids)} modalities "
        f"({', '.join(ids)}); {len(union) - len(order)} sample(s) present in only some "
        "were left out.",
        caveats=(
            "Alignment is by exact sample id; samples whose ids differ only by case or "
            "spacing are different samples.",
            f"Modalities with left-out samples: {left_out}." if left_out else None,
        ),
        next_steps=(
            "Draw folds once over the aligned ids with interop.split_by_sample (pass the "
            "groups), and index every modality with alignment.take.",
        ),
    )
    return SampleAlignment(
        modalities=tuple(ids), sample_ids=order, positions=positions,
        source_sizes={m: len(v) for m, v in ids.items()}, unmatched=unmatched,
        guidance=guidance)


@dataclass(frozen=True, slots=True)
class AlignedFolds:
    """Folds drawn once over aligned sample ids, valid for every modality.

    Attributes:
        alignment: The alignment the folds index.
        n_splits: Number of folds.
        strategy: ``"group_kfold"`` (scikit-learn ``GroupKFold``) or ``"kfold"``.
        fold_of: ``fold_of[k]`` is the evaluation fold of ``alignment.sample_ids[k]``.
        group_aware: Whether groups kept their samples together.
        guidance: What the folds guarantee.
    """

    alignment: SampleAlignment = field(repr=False)
    n_splits: int
    strategy: str
    fold_of: np.ndarray = field(repr=False)
    group_aware: bool
    guidance: Guidance

    def sample_ids(self, fold: int, *, side: str = "evaluate") -> tuple[str, ...]:
        """Sample ids of one side (``"train"`` or ``"evaluate"``) of ``fold``."""
        mask = self._mask(fold, side)
        return tuple(s for s, keep in zip(self.alignment.sample_ids, mask, strict=True) if keep)

    def _mask(self, fold: int, side: str) -> np.ndarray:
        if not 0 <= fold < self.n_splits:
            raise AlignmentError(f"fold must be in 0..{self.n_splits - 1}, got {fold}.")
        if side not in ("train", "evaluate"):
            raise AlignmentError(f"side must be 'train' or 'evaluate', got {side!r}.")
        evaluate = self.fold_of == fold
        return evaluate if side == "evaluate" else ~evaluate

    def positions(self, modality: str, fold: int) -> tuple[np.ndarray, np.ndarray]:
        """``(train_positions, evaluate_positions)`` in ``modality``'s own source order."""
        where = self.alignment.positions.get(modality)
        if where is None:
            raise AlignmentError(
                f"Unknown modality {modality!r}; known: {list(self.alignment.modalities)}.")
        return where[self._mask(fold, "train")].copy(), where[self._mask(fold, "evaluate")].copy()

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping (fold sizes, not ids)."""
        sizes = [int((self.fold_of == k).sum()) for k in range(self.n_splits)]
        return {
            "schema": ALIGNED_FOLDS_SCHEMA,
            "n_splits": self.n_splits,
            "strategy": self.strategy,
            "group_aware": self.group_aware,
            "modalities": list(self.alignment.modalities),
            "aligned_samples": len(self.alignment),
            "evaluation_fold_sizes": sizes,
            "guidance": self.guidance.to_dict(),
        }


def split_by_sample(
    alignment: SampleAlignment,
    *,
    groups: Mapping[str, str] | None = None,
    n_splits: int = 5,
    random_state: int = 0,
) -> AlignedFolds:
    """Draw folds once over the aligned sample ids; every modality uses the same folds.

    Args:
        alignment: From :func:`align_samples`.
        groups: ``{sample_id: group}``; samples of one group stay in one fold
            (``GroupKFold``). Every aligned sample needs a group.
        n_splits: Number of folds (at least 2).
        random_state: Seed of ``KFold`` when there are no groups (shuffled).

    Raises:
        AlignmentError: Too few samples or groups for ``n_splits``, or an
            aligned sample has no group.
    """
    from sklearn.model_selection import GroupKFold, KFold

    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise AlignmentError(f"n_splits must be an integer >= 2, got {n_splits!r}.")
    ids = alignment.sample_ids
    placeholder = np.zeros((len(ids), 1))
    if groups is not None:
        missing = [s for s in ids if s not in groups]
        if missing:
            raise AlignmentError(f"{len(missing)} aligned sample(s) have no group "
                                 f"(first: {missing[:3]}).")
        labels = np.array([str(groups[s]) for s in ids], dtype=object)
        distinct = len(set(labels))
        if distinct < n_splits:
            raise AlignmentError(f"{distinct} group(s) cannot fill {n_splits} folds; "
                                 "lower n_splits or check the groups.")
        splits = GroupKFold(n_splits=n_splits).split(placeholder, groups=labels)
        strategy = "group_kfold"
    else:
        if len(ids) < n_splits:
            raise AlignmentError(f"{len(ids)} aligned sample(s) cannot fill {n_splits} folds.")
        splits = KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(
            placeholder)
        strategy = "kfold"
        distinct = len(ids)
    fold_of = np.full(len(ids), -1, dtype=np.intp)
    for fold, (_, evaluate) in enumerate(splits):
        fold_of[evaluate] = fold
    fold_of.setflags(write=False)
    guidance = build_guidance(
        f"{n_splits} folds over {len(ids)} aligned sample(s) of "
        f"{len(alignment.modalities)} modalities ({strategy}"
        + (f", {distinct} groups" if groups is not None else "") + "): every modality "
        "evaluates the same samples in each fold.",
        caveats=(
            None if groups is not None else
            "No groups were given: near-duplicate samples (same scene, same speaker) can "
            "be on both sides of a fold. Pass groups when such samples exist.",
            "GroupKFold balances fold sizes by group size, not by class; check the class "
            "mix of each fold on small data." if groups is not None else None,
        ),
        next_steps=("Index each modality with folds.positions(modality, fold) and fit on the "
                    "train positions only.",),
    )
    return AlignedFolds(alignment=alignment, n_splits=n_splits, strategy=strategy,
                        fold_of=fold_of, group_aware=groups is not None, guidance=guidance)


@dataclass(frozen=True, slots=True)
class SplitConsistencyReport:
    """Whether per-modality split assignments agree by sample id and by group.

    Attributes:
        modalities: Modalities checked.
        samples: Distinct sample ids seen in any modality.
        conflicting_samples: Samples assigned to different splits in two modalities.
        conflict_examples: Up to five ``{sample_id: {modality: split}}`` entries.
        groups: Distinct groups checked (0 without groups).
        groups_across_splits: Groups whose samples sit in more than one split.
        group_examples: Up to five ``{group: [splits]}`` entries.
        guidance: The verdict in words.
    """

    modalities: tuple[str, ...]
    samples: int
    conflicting_samples: int
    conflict_examples: Mapping[str, Mapping[str, str]]
    groups: int
    groups_across_splits: int
    group_examples: Mapping[str, tuple[str, ...]]
    guidance: Guidance

    @property
    def consistent(self) -> bool:
        """No sample and no group is on two sides."""
        return not self.conflicting_samples and not self.groups_across_splits

    def raise_if_inconsistent(self) -> None:
        """Raise :class:`AlignmentError` unless :attr:`consistent`."""
        if not self.consistent:
            raise AlignmentError(self.guidance.summary)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": SPLIT_CONSISTENCY_SCHEMA,
            "consistent": self.consistent,
            "modalities": list(self.modalities),
            "samples": self.samples,
            "conflicting_samples": self.conflicting_samples,
            "conflict_examples": {k: dict(v) for k, v in self.conflict_examples.items()},
            "groups": self.groups,
            "groups_across_splits": self.groups_across_splits,
            "group_examples": {k: list(v) for k, v in self.group_examples.items()},
            "guidance": self.guidance.to_dict(),
        }


def check_split_consistency(
    assignments: Mapping[str, Mapping[str, str]],
    *,
    groups: Mapping[str, str] | None = None,
) -> SplitConsistencyReport:
    """Check that every modality puts each sample, and each group, in one split.

    Args:
        assignments: ``{modality: {sample_id: split}}`` (for example built from
            each records file's id and split columns). A sample may be absent
            from a modality; an empty split value means "no split" and is
            ignored.
        groups: ``{sample_id: group}``; a group whose samples sit in two splits
            (in any modality) is reported.

    Returns:
        A :class:`SplitConsistencyReport`; it raises nothing for a conflict --
        call :meth:`SplitConsistencyReport.raise_if_inconsistent` to refuse.

    Raises:
        AlignmentError: Fewer than one modality, or an assignment that is not a
            mapping of sample ids to split names.
    """
    if not isinstance(assignments, Mapping) or not assignments:
        raise AlignmentError("Give {modality: {sample_id: split}} for at least one modality.")
    by_sample: dict[str, dict[str, str]] = defaultdict(dict)
    for modality, mapping in assignments.items():
        if not isinstance(mapping, Mapping):
            raise AlignmentError(f"Modality {modality!r}: the assignment must map sample ids "
                                 "to split names.")
        for sample, split in mapping.items():
            if not isinstance(sample, str) or not sample:
                raise AlignmentError(f"Modality {modality!r}: sample ids must be non-empty "
                                     "strings.")
            if split is None or split == "":
                continue
            by_sample[sample][str(modality)] = str(split)
    conflicts = {s: m for s, m in sorted(by_sample.items()) if len(set(m.values())) > 1}
    group_splits: dict[str, set[str]] = defaultdict(set)
    if groups is not None:
        for sample, per_modality in by_sample.items():
            if sample in groups:
                group_splits[str(groups[sample])].update(per_modality.values())
    spanning = {g: tuple(sorted(s)) for g, s in sorted(group_splits.items()) if len(s) > 1}
    modalities = tuple(str(m) for m in assignments)
    ok = not conflicts and not spanning
    if ok:
        summary = (f"Consistent: {len(by_sample)} sample(s) across {len(modalities)} "
                   "modalities each sit in one split"
                   + (f", and each of {len(group_splits)} groups in one split."
                      if groups is not None else "."))
    else:
        summary = (f"Inconsistent splits: {len(conflicts)} sample(s) are in different splits "
                   f"in different modalities and {len(spanning)} group(s) span more than "
                   "one split. A model would be scored on samples it was trained on.")
    guidance = build_guidance(
        summary,
        caveats=(
            "Without groups, near-duplicate samples with different ids are not checked."
            if groups is None else None,
            "Only samples with a split value were checked; empty values were ignored.",
        ),
        next_steps=(
            None if ok else "Re-split once over sample ids (interop.split_by_sample with "
            "groups) and apply the same assignment to every modality.",
        ),
    )
    return SplitConsistencyReport(
        modalities=modalities, samples=len(by_sample), conflicting_samples=len(conflicts),
        conflict_examples=dict(list(conflicts.items())[:_EXAMPLES]),
        groups=len(group_splits), groups_across_splits=len(spanning),
        group_examples=dict(list(spanning.items())[:_EXAMPLES]), guidance=guidance)
