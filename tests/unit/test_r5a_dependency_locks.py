"""R5-A: the dependency floors and the hash-pinned locks agree with the constraints.

* DEP-003: the ``parquet`` extra may not resolve a pyarrow below 17.0.0.
* DEP-002: the ``boosting`` extra may not resolve a lightgbm below 4.6.0.
* The locks under ``constraints/locks/`` pin exactly what the constraint sets
  pin, and every locked requirement carries at least one sha256 hash, so
  ``pip install --require-hashes`` can use them.

Pure file checks: no network, no install.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_PIN = re.compile(r"^([a-z0-9][a-z0-9_.-]*)==([^\s;\\]+)", re.IGNORECASE)


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _constraint_pins(*names: str) -> dict[str, str]:
    pins: dict[str, str] = {}
    for name in names:
        for line in (ROOT / "constraints" / name).read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                package, _, version = line.partition("==")
                pins[_canonical(package)] = version
    return pins


def _lock(name: str) -> dict[str, tuple[str, int]]:
    """Package -> (version, number of hashes) for one lock file."""
    text = (ROOT / "constraints" / "locks" / name).read_text(encoding="utf-8")
    entries: dict[str, tuple[str, int]] = {}
    for block in re.split(r"\n(?=[A-Za-z0-9])", text):
        match = _PIN.match(block)
        if match:
            entries[_canonical(match.group(1))] = (match.group(2), len(re.findall(r"--hash=sha256:[0-9a-f]{64}", block)))
    return entries


def _floor(extra: str, package: str) -> str:
    with open(ROOT / "pyproject.toml", "rb") as handle:
        items = tomllib.load(handle)["project"]["optional-dependencies"][extra]
    for item in items:
        name, _, spec = item.partition(">=")
        if _canonical(name) == package:
            return spec
    raise AssertionError(f"{package} is not in the {extra} extra")


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


class TestAdvisoryFloors:
    def test_pyarrow_floor_excludes_cve_2024_52338(self):
        assert _version(_floor("parquet", "pyarrow")) >= (17, 0, 0)

    def test_lightgbm_floor_excludes_pysec_2024_231(self):
        assert _version(_floor("boosting", "lightgbm")) >= (4, 6, 0)


LOCKS = {
    "minimum-py311.txt": ("minimum.txt",),
    "reference-py312.txt": ("reference.txt", "quality.txt"),
}


@pytest.mark.parametrize("lock", sorted(LOCKS))
class TestHashLocks:
    def test_every_constraint_pin_is_locked_at_the_same_version(self, lock):
        locked = _lock(lock)
        for package, version in _constraint_pins(*LOCKS[lock]).items():
            assert package in locked, f"{package} missing from {lock}"
            assert locked[package][0] == version, (package, locked[package][0], version)

    def test_every_locked_requirement_carries_a_hash(self, lock):
        locked = _lock(lock)
        assert len(locked) > len(_constraint_pins(*LOCKS[lock]))  # transitive deps included
        assert {package for package, (_, hashes) in locked.items() if hashes == 0} == set()

    def test_the_build_backend_is_locked_for_an_offline_editable_install(self, lock):
        assert {"setuptools", "wheel"} <= set(_lock(lock))
