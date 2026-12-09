"""The plain-language guidance block of every Generation II result (G2-GUI-01).

This module holds only the block itself (:class:`Guidance`) and the function
that assembles one (:func:`build_guidance`). They live in the foundation layer
so that an engine at any layer can attach guidance to its results, including
the learning layer (``aidatasetkit.deep``, Gen II W7), which sits below
``evidence`` and may not import it (D-105).

:mod:`aidatasetkit.evidence.guidance` re-exports both names unchanged (the same
objects) together with the caveat builders, so every existing import keeps
working.

What it does not do: compute, read data or decide anything. It imports nothing
from the rest of the library.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = ["Guidance", "build_guidance"]


@dataclass(frozen=True, slots=True)
class Guidance:
    """What a result means, what to watch for, and what to do next.

    Attributes:
        summary: One or two plain sentences, with the measured numbers.
        caveats: Risks and assumptions that apply to this result. Empty when
            none of the known risky cases was detected -- which is not a
            guarantee that the result is sound.
        next_steps: Concrete actions, most important first.
    """

    summary: str
    caveats: tuple[str, ...] = ()
    next_steps: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe mapping of the block."""
        return {
            "summary": self.summary,
            "caveats": list(self.caveats),
            "next_steps": list(self.next_steps),
        }


def build_guidance(
    summary: str,
    caveats: Iterable[str | None] = (),
    next_steps: Iterable[str | None] = (),
) -> Guidance:
    """Assemble a :class:`Guidance`, dropping caveats and steps that did not fire.

    Duplicates are removed while keeping first-seen order, so two builders that
    word the same risk identically do not repeat it to the reader.
    """
    return Guidance(
        summary=summary,
        caveats=tuple(dict.fromkeys(text for text in caveats if text)),
        next_steps=tuple(dict.fromkeys(text for text in next_steps if text)),
    )
