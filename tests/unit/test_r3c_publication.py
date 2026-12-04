"""R3-C: publication confinement and bounded reads (SEC-011, SEC-012, SEC-013).

Oracle: the filesystem itself -- what exists under a directory outside the
output after a publish, and what the reader returns for a planted link, FIFO or
device. Symlink cases skip where the platform does not allow creating links.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

import pytest

from aidatasetkit.core.exceptions import CorruptPublicationError, PublicationError
from aidatasetkit.evidence.publication import (
    CURRENT_NAME,
    MANIFEST_NAME,
    publish_run,
    read_current,
)

from _bounded_child import run_bounded

FILES = {"audit.json": '{"ok": true}\n', "report.html": "<p>ok</p>\n"}


def _symlink(target: Path, link: Path, *, directory: bool = False) -> None:
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError) as error:  # Windows without the privilege
        pytest.skip(f"symlinks unavailable here: {error}")


def _files_under(root: Path) -> list[Path]:
    return [path for path in root.rglob("*")]


# --------------------------------------------------------------------- SEC-012


@pytest.mark.parametrize("planted", ["runs", ".staging"])
def test_a_planted_directory_symlink_is_refused_and_nothing_is_written_outside(
    tmp_path: Path, planted: str
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    output = tmp_path / "out"
    output.mkdir()
    _symlink(outside, output / planted, directory=True)

    with pytest.raises(PublicationError):
        publish_run(output, FILES)

    assert _files_under(outside) == []
    assert not (output / CURRENT_NAME).exists()


@pytest.mark.parametrize("planted", ["runs", ".staging"])
def test_a_layout_entry_that_is_a_file_is_refused(tmp_path: Path, planted: str) -> None:
    output = tmp_path / "out"
    output.mkdir()
    (output / planted).write_text("not a directory", encoding="utf-8")
    with pytest.raises(PublicationError):
        publish_run(output, FILES)
    assert not (output / CURRENT_NAME).exists()


def test_a_dangling_runs_symlink_is_refused(tmp_path: Path) -> None:
    output = tmp_path / "out"
    output.mkdir()
    _symlink(tmp_path / "missing", output / "runs", directory=True)
    with pytest.raises(PublicationError):
        publish_run(output, FILES)
    assert not (tmp_path / "missing").exists()


def test_an_output_directory_that_is_itself_a_link_is_the_callers_choice(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    _symlink(real, tmp_path / "link", directory=True)
    run = publish_run(tmp_path / "link", FILES)
    assert read_current(tmp_path / "link").run_id == run.run_id
    assert (real / "runs" / run.run_id / "audit.json").is_file()


# --------------------------------------------------------------------- SEC-011


def _published(tmp_path: Path) -> tuple[Path, Path]:
    output = tmp_path / "out"
    run = publish_run(output, FILES)
    return output, output / "runs" / run.run_id


def test_a_member_symlinked_outside_is_never_returned(tmp_path: Path) -> None:
    output, directory = _published(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_bytes(FILES["audit.json"].encode())  # same bytes: digest would match
    (directory / "audit.json").unlink()
    _symlink(secret, directory / "audit.json")
    with pytest.raises(CorruptPublicationError):
        read_current(output)


def test_a_manifest_symlinked_to_a_valid_copy_is_refused(tmp_path: Path) -> None:
    output, directory = _published(tmp_path)
    copy = tmp_path / "manifest-copy.json"
    copy.write_bytes((directory / MANIFEST_NAME).read_bytes())
    (directory / MANIFEST_NAME).unlink()
    _symlink(copy, directory / MANIFEST_NAME)
    with pytest.raises(CorruptPublicationError):
        read_current(output)


def test_current_as_a_symlink_is_refused(tmp_path: Path) -> None:
    output, _ = _published(tmp_path)
    copy = tmp_path / "current-copy"
    copy.write_bytes((output / CURRENT_NAME).read_bytes())
    (output / CURRENT_NAME).unlink()
    _symlink(copy, output / CURRENT_NAME)
    with pytest.raises(CorruptPublicationError):
        read_current(output)


def test_a_run_directory_symlink_is_refused(tmp_path: Path) -> None:
    output, directory = _published(tmp_path)
    moved = tmp_path / "moved-run"
    directory.rename(moved)
    _symlink(moved, directory, directory=True)
    with pytest.raises(CorruptPublicationError):
        read_current(output)


def test_a_member_longer_than_its_manifest_is_refused(tmp_path: Path) -> None:
    output, directory = _published(tmp_path)
    with open(directory / "audit.json", "ab") as handle:
        handle.write(b"x" * 4096)
    with pytest.raises(CorruptPublicationError):
        read_current(output)


@pytest.mark.parametrize("declared", [True, -1, "12", None])
def test_a_manifest_size_that_is_not_a_count_is_refused(tmp_path: Path, declared) -> None:
    output = tmp_path / "out"
    run = publish_run(output, FILES)
    directory = output / "runs" / run.run_id
    manifest = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["files"]["audit.json"]["bytes"] = declared
    body = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    (directory / MANIFEST_NAME).write_bytes(body)
    pointer = json.loads((output / CURRENT_NAME).read_text(encoding="utf-8"))
    import hashlib

    pointer["manifest_sha256"] = hashlib.sha256(body).hexdigest()
    (output / CURRENT_NAME).write_text(json.dumps(pointer), encoding="utf-8")
    with pytest.raises(CorruptPublicationError):
        read_current(output)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs only")
@pytest.mark.parametrize("victim", ["audit.json", MANIFEST_NAME])
def test_a_fifo_in_the_run_neither_hangs_nor_is_read(tmp_path: Path, victim: str) -> None:
    output, directory = _published(tmp_path)
    (directory / victim).unlink()
    os.mkfifo(directory / victim)
    outcome: list[BaseException | None] = []

    def read() -> None:
        try:
            read_current(output)
            outcome.append(None)
        except BaseException as error:  # noqa: BLE001 - recorded for the assertion
            outcome.append(error)

    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    worker.join(10)
    if worker.is_alive():  # unblock the reader so the test process can exit
        with open(os.open(directory / victim, os.O_WRONLY | os.O_NONBLOCK), "wb"):
            pass
        pytest.fail("read_current blocked on a FIFO")
    assert isinstance(outcome[0], CorruptPublicationError)


@pytest.mark.skipif(not Path("/dev/zero").exists(), reason="needs /dev/zero")
@pytest.mark.parametrize("victim", ["audit.json", MANIFEST_NAME])
def test_a_device_is_refused_without_reading_it(tmp_path: Path, victim: str) -> None:
    output, directory = _published(tmp_path)
    (directory / victim).unlink()
    _symlink(Path("/dev/zero"), directory / victim)
    result = run_bounded(
        """
        import json, sys
        from aidatasetkit.evidence.publication import read_current
        before = peak_mb()
        try:
            read_current(sys.argv[1])
            outcome = "returned"
        except Exception as error:
            outcome = type(error).__name__
        print(json.dumps({"outcome": outcome, "grew_mb": peak_mb() - before}))
        """,
        str(output),
    )
    assert result["outcome"] == "CorruptPublicationError"
    assert result["grew_mb"] < 64


# --------------------------------------------------------------------- SEC-013


@pytest.mark.parametrize("name", ["audit.json\n", "audit.json\r\n", "audit.json\n\n"])
def test_a_name_with_a_trailing_newline_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(PublicationError):
        publish_run(tmp_path / "out", {name: "x"})
    assert not (tmp_path / "out" / CURRENT_NAME).exists()


def test_a_pointer_whose_run_id_ends_in_a_newline_is_refused(tmp_path: Path) -> None:
    output, _ = _published(tmp_path)
    pointer = json.loads((output / CURRENT_NAME).read_text(encoding="utf-8"))
    pointer["run_id"] += "\n"
    (output / CURRENT_NAME).write_text(json.dumps(pointer), encoding="utf-8")
    with pytest.raises(CorruptPublicationError):
        read_current(output)


def test_an_ordinary_round_trip_is_unchanged(tmp_path: Path) -> None:
    output = tmp_path / "out"
    first = publish_run(output, FILES)
    second = publish_run(output, {"audit.json": "{}\n"})
    current = read_current(output)
    assert current.run_id == second.run_id != first.run_id
    assert current.contents == {"audit.json": b"{}\n"}
    assert sys.getsizeof(current.contents["audit.json"]) < 1024
