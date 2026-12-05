"""NEW-R7-002: the code-protection gate of CSV loading must not change results.

R7 made ``protect_codes`` cheaper (a tighter byte gate for 16+ digit integers,
and one list pass instead of Arrow element iteration). The oracle is the
pre-R7 implementation, loaded verbatim from git object 0bcea0a, compared on
randomly generated CSV bytes with the same pandas parse; plus hand cases.
"""

from __future__ import annotations

import importlib.util
import io
import random
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from aidatasetkit.ingestion import text_values
from aidatasetkit.ingestion.loader import load_table

ROOT = Path(__file__).resolve().parents[2]
OLD_SHA = "0bcea0a"


def _old_module() -> ModuleType:
    try:
        src = subprocess.run(
            ["git", "show", f"{OLD_SHA}:aidatasetkit/ingestion/text_values.py"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history with the pre-R7 text_values.py is not available")
    spec = importlib.util.spec_from_loader("_r7_old_text_values", loader=None)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    exec(compile(src, "old_text_values.py", "exec"), module.__dict__)
    return module


def _token(rng: random.Random, kinds: tuple[int, ...] = tuple(range(9))) -> str:
    kind = rng.choice(kinds)
    if kind == 0:
        return "0" + str(rng.randrange(10**rng.randrange(1, 6)))  # leading zero
    if kind == 1:
        return str(rng.randrange(10**15, 10**19))  # 16+ digit integer
    if kind == 2:
        return repr(rng.random())  # full-precision float
    if kind == 3:
        return f"{rng.uniform(-1e6, 1e6):.6f}"
    if kind == 4:
        return str(rng.randrange(-1000, 1000))
    if kind == 5:
        return rng.choice(["", " 0012", "+012", "-0.5", "1e-05", "0.0001234567890123456", "00012345678901234567"])
    if kind == 6:
        return f"{rng.random():.20e}"
    if kind == 7:
        return f"\"{rng.randrange(10**16, 10**17)}\""
    return str(rng.randrange(10))


def _frames(data: bytes) -> tuple[pd.DataFrame, Callable[[list[int]], pd.DataFrame]]:
    frame = pd.read_csv(io.BytesIO(data), keep_default_na=False, na_values=[""])

    def read_text(positions: list[int]) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(data), keep_default_na=False, na_values=[""], usecols=positions, dtype=str)

    return frame, read_text


@pytest.mark.parametrize("seed", range(6))
def test_protect_codes_matches_pre_r7_implementation(seed: int) -> None:
    old = _old_module()
    rng = random.Random(seed)
    for _ in range(40):
        columns = rng.randrange(1, 4)
        # half the files hold only plain numbers (the gate must then stay shut),
        # the other half mix in codes; a code is planted rarely so both outcomes occur
        kinds = (2, 3, 4, 6) if rng.random() < 0.5 else tuple(range(9))
        rows = [
            ",".join(_token(rng, kinds if rng.random() < 0.9 else tuple(range(9))) for _ in range(columns))
            for _ in range(rng.randrange(1, 30))
        ]
        data = ("\n".join([",".join(f"c{i}" for i in range(columns)), *rows]) + "\n").encode()
        frame, read_text = _frames(data)
        new_frame, new_notes = text_values.protect_codes(frame, data, ",", read_text)
        old_frame, old_notes = old.protect_codes(frame, data, ",", read_text)
        assert new_notes == old_notes, data
        pd.testing.assert_frame_equal(new_frame, old_frame)


@pytest.mark.parametrize(
    ("text", "kept_as_text"),
    [
        ("a\n0.6369616873214543\n0.25\n", False),  # float mantissa is not a code
        ("a\n1234567890123456\n2.5\n", True),  # 16-digit integer in a float column
        ("a\n00012345678901234567\n1.5\n", True),
        ("a\n0.0001234567890123456\n1.5\n", False),
        ("a\n012\n13\n", True),  # leading zero
        ("a\n1.2345678901234567e+20\n3.5\n", False),
    ],
)
def test_hand_cases(tmp_path: Path, text: str, kept_as_text: bool) -> None:
    path = tmp_path / "c.csv"
    path.write_text(text, encoding="utf-8")
    frame = load_table(path).frame
    assert (not pd.api.types.is_numeric_dtype(frame["a"].dtype)) is kept_as_text
