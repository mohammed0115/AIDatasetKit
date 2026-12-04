"""Publishing a run's artifacts as one set, and reading back only complete sets.

Writing ``audit.json``, ``lineage.json`` and ``report.html`` one after another
into a directory cannot be made safe file by file. ``os.replace`` makes each
*file* atomic, but a failure after the first leaves a new ``audit.json`` beside
an old ``report.html``, and two audits into the same directory interleave. A
reader then holds a set that no run ever produced. So the unit of publication
is the run, and there is exactly one commit point:

.. code-block:: text

    output/
      CURRENT                      <- the only thing a reader trusts first
      runs/<run_id>/
        audit.json  lineage.json  report.html
        manifest.json              <- run id, created_at, name/size/sha256 of each file
      .staging/<run_id>/           <- private to one writer until it is renamed

**The writer** creates a staging directory no other run can name, writes every
file in full with ``flush`` and ``fsync``, writes the manifest the same way,
re-reads every staged file against the manifest, renames the staging directory to
``runs/<run_id>``, and only then points ``CURRENT`` at it by writing a new
pointer beside it and ``os.replace``-ing it into place. ``CURRENT`` names the run
*and the sha256 of its manifest*. Every step before that replace can fail and the
previous ``CURRENT`` is untouched; the replace itself either happens or does not.

**The reader** reads ``CURRENT``, reads the manifest it names and checks its
digest, then checks that the run holds exactly the files the manifest lists, each
of the listed size and digest. Anything else -- a missing, extra, resized or
altered file, a manifest that is not the one ``CURRENT`` names, a pointer it
cannot parse -- is refused whole with :class:`CorruptPublicationError`. The bytes
it returns are the bytes it verified, held in memory, so nothing can change
between the check and the use.

**Concurrency is "the last complete run wins", without a lock.** Each writer has
its own staging directory and its own run directory, so two writers never touch
the same file until the final replace, and that replace swaps one complete
pointer for another. A lock would add a failure mode -- a writer killed while
holding it -- and remove none: there is no state a reader could see that the
lock would prevent. On Windows ``os.replace`` fails with ``PermissionError``
while another process has ``CURRENT`` open; the writer retries for a bounded
time and then fails, leaving the previous run current.

What is deliberately not done: finished runs are never deleted (a reader may be
holding one), and staging directories left by a killed writer are not swept
(one may belong to a writer that is still running). Neither is ever read.

**Confinement (SEC-011, SEC-012).** The library never creates a symbolic link,
so a link inside the layout was planted by someone else and is refused:

* the writer refuses ``runs/`` or ``.staging/`` when either is a symlink or not a
  directory, checks again just before the rename, and checks that the staging
  directory it created resolves inside ``output``. ``output`` itself is the
  caller's choice and may be a link.
* the reader opens ``CURRENT``, the manifest and every member without following
  a final symlink (``lstat`` before, ``O_NOFOLLOW`` where the platform has it,
  ``fstat`` after), refuses anything that is not a regular file -- a FIFO or a
  device is never read, and the open does not block -- and reads at most the
  bytes it expects plus one: a member its manifest size, the manifest
  :data:`MAX_MANIFEST_BYTES`, the pointer :data:`MAX_POINTER_BYTES`.

Residual: a process that can write into ``output`` *while* a run is being
published can still race the checks (they are path-based, not descriptor-based).
That process can already replace ``CURRENT`` itself; the output directory must be
writable only by its owner.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aidatasetkit.core.exceptions import (
    CorruptPublicationError,
    NoPublishedRunError,
    PublicationError,
)

__all__ = [
    "CURRENT_NAME",
    "MANIFEST_NAME",
    "MAX_MANIFEST_BYTES",
    "MAX_POINTER_BYTES",
    "PUBLICATION_SCHEMA_VERSION",
    "PublishedRun",
    "publish_run",
    "read_current",
]

#: Version of the pointer-and-manifest layout, separate from the artifact schema.
PUBLICATION_SCHEMA_VERSION = "1.0"

CURRENT_NAME = "CURRENT"
MANIFEST_NAME = "manifest.json"
RUNS_DIRECTORY = "runs"
STAGING_DIRECTORY = ".staging"

#: The most a reader reads of ``CURRENT``; a real pointer is under 300 bytes.
MAX_POINTER_BYTES = 64 * 1024

#: The most a reader reads of a manifest, and the most a writer will write: about
#: 150 bytes per published file, so room for tens of thousands of files.
MAX_MANIFEST_BYTES = 4 * 1024 * 1024

#: ``20260927T101530123456Z-<32 hex>``: sortable by time, unique by UUID4.
#: Used with ``fullmatch``: ``$`` would also accept a trailing newline (SEC-013).
_RUN_ID = re.compile(r"\d{8}T\d{12}Z-[0-9a-f]{32}")

#: A published file name: one path component, no separators, no leading dot.
#: Used with ``fullmatch``, so ``'audit.json\n'`` is refused (SEC-013).
_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

#: How long a writer keeps retrying ``os.replace`` on ``PermissionError``, and a
#: reader keeps retrying opening ``CURRENT``. Windows reports a file that another
#: process holds open this way; the holder is a reader that is done in
#: milliseconds, so a few seconds separates contention from a real refusal.
_RETRY_SECONDS = 5.0
_RETRY_INTERVAL = 0.02


@dataclass(frozen=True)
class PublishedRun:
    """One complete, verified run.

    Attributes:
        run_id: The run's identifier, also the name of its directory.
        directory: ``runs/<run_id>``.
        manifest: The parsed manifest, as verified.
        contents: Every published file's bytes, exactly as verified against the
            manifest. Read these rather than re-opening the files: they are the
            ones that were checked.
    """

    run_id: str
    directory: Path
    manifest: dict[str, Any]
    contents: Mapping[str, bytes] = field(repr=False)

    @property
    def created_at(self) -> str:
        return str(self.manifest["created_at"])

    def path(self, name: str) -> Path:
        """Where a published file lives. For display; read :meth:`text` instead."""
        if name not in self.contents:
            raise KeyError(f"{name!r} is not part of run {self.run_id}.")
        return self.directory / name

    def text(self, name: str) -> str:
        """A published file's verified contents, decoded as UTF-8."""
        return self.contents[name].decode("utf-8")

    def json(self, name: str) -> Any:
        return json.loads(self.text(name))


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #


def publish_run(
    output: Path,
    files: Mapping[str, str | bytes],
    *,
    created_at: str | None = None,
) -> PublishedRun:
    """Publish ``files`` as one run under ``output`` and make it current.

    Args:
        output: The output directory. Created if missing.
        files: Published name to content. Text is encoded as UTF-8.
        created_at: Recorded in the manifest; defaults to now, in UTC.

    Returns:
        The run as a reader would see it.

    Raises:
        PublicationError: If the run could not be published. The run that was
            current before the call is still current, unchanged.
    """
    payload = _encoded(files)
    run_id = _new_run_id()
    output = Path(output)
    staging = output / STAGING_DIRECTORY / run_id
    final = output / RUNS_DIRECTORY / run_id

    try:
        output.mkdir(parents=True, exist_ok=True)
        _ensure_own_directory(output / STAGING_DIRECTORY)
        _ensure_own_directory(output / RUNS_DIRECTORY)
        staging.mkdir()
        _require_inside(staging, output)

        entries: dict[str, dict[str, Any]] = {}
        for name, data in payload.items():
            _write_file(staging / name, data)
            entries[name] = {"bytes": len(data), "sha256": _sha256(data)}

        manifest = {
            "publication_schema_version": PUBLICATION_SCHEMA_VERSION,
            "run_id": run_id,
            "created_at": created_at or _utc_now(),
            "files": entries,
        }
        manifest_bytes = _canonical(manifest)
        if len(manifest_bytes) > MAX_MANIFEST_BYTES:
            raise CorruptPublicationError(
                f"the manifest would be {len(manifest_bytes)} bytes, over the "
                f"{MAX_MANIFEST_BYTES}-byte limit a reader accepts."
            )
        _write_file(staging / MANIFEST_NAME, manifest_bytes)

        _verify_directory(staging, manifest, manifest_bytes)
        _fsync_directory(staging)
        _check_own_directory(output / RUNS_DIRECTORY)
        _rename(staging, final)
        _fsync_directory(final.parent)
    except OSError as error:
        _discard(staging)
        raise PublicationError(
            f"Run {run_id} could not be written to {output}: {error}. Nothing was "
            "published; the previous run, if any, is still current."
        ) from error
    except CorruptPublicationError as error:
        _discard(staging)
        raise PublicationError(
            f"Run {run_id} did not match its own manifest after writing: {error} "
            "Nothing was published; the previous run, if any, is still current."
        ) from error
    except PublicationError:
        _discard(staging)
        raise

    pointer = _canonical(
        {
            "publication_schema_version": PUBLICATION_SCHEMA_VERSION,
            "run_id": run_id,
            "manifest_sha256": _sha256(manifest_bytes),
        }
    )
    _commit(output, run_id, pointer)
    return PublishedRun(
        run_id=run_id, directory=final, manifest=manifest, contents=dict(payload)
    )


def _commit(output: Path, run_id: str, pointer: bytes) -> None:
    """Swap ``CURRENT`` for a pointer to ``run_id``. The single commit point."""
    candidate = output / f"{CURRENT_NAME}.{run_id}.tmp"
    try:
        _write_file(candidate, pointer)
    except OSError as error:
        _remove(candidate)
        raise PublicationError(
            f"Run {run_id} was written but could not be made current: {error}. "
            "The previous run is still current."
        ) from error

    deadline = time.monotonic() + _RETRY_SECONDS
    while True:
        try:
            _replace(candidate, output / CURRENT_NAME)
            break
        except PermissionError as error:
            if time.monotonic() >= deadline:
                _remove(candidate)
                raise PublicationError(
                    f"Run {run_id} was written but {CURRENT_NAME} stayed locked "
                    f"for {_RETRY_SECONDS:g}s: {error}. The previous run is still "
                    "current."
                ) from error
            time.sleep(_RETRY_INTERVAL)
        except OSError as error:
            _remove(candidate)
            raise PublicationError(
                f"Run {run_id} was written but could not be made current: {error}. "
                "The previous run is still current."
            ) from error
    try:
        _fsync_directory(output)
    except OSError:
        # The replace has happened. A failed directory sync can lose it on a power
        # cut, which restores the previous complete run -- never a partial one.
        pass


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #


def read_current(output: Path) -> PublishedRun:
    """Return the current run of ``output``, verified whole, or refuse it.

    Raises:
        NoPublishedRunError: If ``output`` holds no ``CURRENT``.
        CorruptPublicationError: If anything about the current run disagrees with
            its manifest or its pointer.
    """
    output = Path(output)
    pointer_bytes = _read_pointer(output / CURRENT_NAME)
    pointer = _parse(pointer_bytes, CURRENT_NAME)
    run_id = pointer.get("run_id")
    expected_manifest = pointer.get("manifest_sha256")
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise CorruptPublicationError(
            f"{CURRENT_NAME} names {run_id!r}, which is not a run identifier."
        )
    if not isinstance(expected_manifest, str):
        raise CorruptPublicationError(f"{CURRENT_NAME} carries no manifest digest.")

    directory = output / RUNS_DIRECTORY / run_id
    _require_real_directory(output / RUNS_DIRECTORY)
    _require_real_directory(directory)
    manifest_bytes = _read_regular(
        directory / MANIFEST_NAME,
        MAX_MANIFEST_BYTES,
        f"{CURRENT_NAME} names run {run_id}, whose manifest",
    )
    if _sha256(manifest_bytes) != expected_manifest:
        raise CorruptPublicationError(
            f"The manifest of run {run_id} is not the one {CURRENT_NAME} names."
        )
    manifest = _parse(manifest_bytes, MANIFEST_NAME)
    if manifest.get("run_id") != run_id:
        raise CorruptPublicationError(
            f"The manifest in {directory} describes run {manifest.get('run_id')!r}."
        )
    contents = _verify_directory(directory, manifest, manifest_bytes)
    return PublishedRun(
        run_id=run_id, directory=directory, manifest=manifest, contents=contents
    )


def _read_pointer(path: Path) -> bytes:
    deadline = time.monotonic() + _RETRY_SECONDS
    while True:
        try:
            return _read_bounded(path, MAX_POINTER_BYTES)
        except FileNotFoundError as error:
            raise NoPublishedRunError(
                f"{path.parent} holds no completed run: {CURRENT_NAME} is absent."
            ) from error
        except (PermissionError, _Replaced) as error:
            # Windows, while a writer's replace is in flight.
            if time.monotonic() >= deadline:
                raise CorruptPublicationError(
                    f"{path} stayed unreadable for {_RETRY_SECONDS:g}s: {error}"
                ) from error
            time.sleep(_RETRY_INTERVAL)
        except OSError as error:
            raise CorruptPublicationError(f"{path} cannot be read: {error}") from error


class _NotRegularFile(OSError):
    """A path in the layout is a symlink, FIFO, device or directory, not a file."""


class _Replaced(OSError):
    """The file changed between ``lstat`` and ``open`` (platforms without O_NOFOLLOW)."""


class _TooLarge(OSError):
    """A file holds more bytes than the reader is prepared to read."""


def _read_bounded(path: Path, limit: int) -> bytes:
    """Read a regular file that is not a symlink, at most ``limit`` bytes.

    Raises ``OSError`` (``FileNotFoundError`` and ``PermissionError`` included,
    so the caller can tell them apart), :class:`_NotRegularFile` or
    :class:`_TooLarge`.
    """
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    before = None
    if not nofollow:
        # No O_NOFOLLOW (Windows): refuse a link by lstat, then prove the file
        # opened is the one inspected.
        before = os.lstat(path)
        if not stat.S_ISREG(before.st_mode):
            raise _NotRegularFile(f"{path.name} is not a regular file")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | nofollow | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        if nofollow and error.errno == errno.ELOOP:
            raise _NotRegularFile(f"{path.name} is a symbolic link") from error
        raise
    with os.fdopen(descriptor, "rb") as handle:
        opened = os.fstat(handle.fileno())
        if not stat.S_ISREG(opened.st_mode):
            raise _NotRegularFile(f"{path.name} is not a regular file")
        if before is not None and not _same_file(before, opened):
            raise _Replaced(f"{path.name} was replaced while it was opened")
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise _TooLarge(f"{path.name} is larger than {limit} bytes")
    return data


def _same_file(first: os.stat_result, second: os.stat_result) -> bool:
    # Windows may report st_ino 0 for one of the two calls; compare only when known.
    if first.st_ino and second.st_ino:
        return (first.st_dev, first.st_ino) == (second.st_dev, second.st_ino)
    return True


def _read_regular(path: Path, limit: int, what: str) -> bytes:
    """:func:`_read_bounded` for the reader: every failure is a corrupt run."""
    try:
        return _read_bounded(path, limit)
    except _NotRegularFile as error:
        raise CorruptPublicationError(
            f"{what} is not a regular file in the run ({error}); a symlink, FIFO or "
            "device is never read."
        ) from error
    except _TooLarge as error:
        raise CorruptPublicationError(f"{what} is larger than expected ({error}).") from error
    except OSError as error:
        raise CorruptPublicationError(f"{what} cannot be read: {error}") from error


def _require_real_directory(path: Path) -> None:
    """Reader side: ``path`` must be a directory, not a symlink to one."""
    try:
        mode = os.lstat(path).st_mode
    except OSError as error:
        raise CorruptPublicationError(f"{path} cannot be read: {error}") from error
    if not stat.S_ISDIR(mode):
        raise CorruptPublicationError(
            f"{path} is not a directory of this output (a symlink or another kind of "
            "file); it is not followed."
        )


def _verify_directory(
    directory: Path, manifest: Mapping[str, Any], manifest_bytes: bytes
) -> dict[str, bytes]:
    """Check a run directory against its manifest and return what was checked."""
    entries = manifest.get("files")
    if not isinstance(entries, dict) or not entries:
        raise CorruptPublicationError(f"The manifest in {directory} lists no files.")
    try:
        present = {entry.name for entry in directory.iterdir()}
    except OSError as error:
        raise CorruptPublicationError(f"{directory} cannot be listed: {error}") from error
    expected = set(entries) | {MANIFEST_NAME}
    if present != expected:
        missing, extra = sorted(expected - present), sorted(present - expected)
        raise CorruptPublicationError(
            f"{directory} does not hold exactly the manifest's files "
            f"(missing {missing}, unexpected {extra})."
        )
    contents: dict[str, bytes] = {}
    for name, entry in entries.items():
        declared = entry.get("bytes") if isinstance(entry, dict) else None
        if not isinstance(declared, int) or isinstance(declared, bool) or declared < 0:
            raise CorruptPublicationError(
                f"The manifest in {directory} declares no valid size for {name!r}."
            )
        data = _read_regular(directory / name, declared, f"{name} in {directory}")
        if len(data) != entry.get("bytes"):
            raise CorruptPublicationError(
                f"{name} in {directory} is {len(data)} bytes; the manifest says "
                f"{entry.get('bytes')}."
            )
        if _sha256(data) != entry.get("sha256"):
            raise CorruptPublicationError(
                f"{name} in {directory} does not match the digest in its manifest."
            )
        contents[name] = data
    return contents


# --------------------------------------------------------------------------- #
# Primitives. Each is a separate function so that tests can make exactly one
# step fail and assert what a reader sees afterwards.
# --------------------------------------------------------------------------- #


def _write_file(path: Path, data: bytes) -> None:
    """Create ``path`` (it must not exist), write ``data`` in full, flush, fsync."""
    with open(path, "xb") as handle:
        handle.write(data)
        handle.flush()
        _fsync_file(handle.fileno())


def _fsync_file(descriptor: int) -> None:
    os.fsync(descriptor)


def _fsync_directory(path: Path) -> None:
    """Persist a directory entry. POSIX only: Windows cannot open a directory."""
    if os.name != "posix":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rename(source: Path, target: Path) -> None:
    os.rename(source, target)


def _replace(source: Path, target: Path) -> None:
    os.replace(source, target)


def _ensure_own_directory(path: Path) -> None:
    """Create ``path`` if missing; refuse it if it is a symlink or not a directory."""
    try:
        path.mkdir(exist_ok=True)
    except FileExistsError:
        pass  # a non-directory (or a dangling link): refused just below
    _check_own_directory(path)


def _check_own_directory(path: Path) -> None:
    mode = os.lstat(path).st_mode
    if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
        raise PublicationError(
            f"{path} is a symlink or not a directory. The library never creates "
            "links in an output directory, so it was planted; it is not followed "
            "and nothing was written."
        )


def _require_inside(path: Path, root: Path) -> None:
    """``path`` must resolve under ``root`` (both resolved through any link)."""
    resolved = Path(os.path.realpath(path))
    base = Path(os.path.realpath(root))
    if resolved != base and base not in resolved.parents:
        raise PublicationError(
            f"{path} resolves outside the output directory {root}; nothing was "
            "published."
        )


def _discard(staging: Path) -> None:
    """Best-effort removal of a staging directory that will never be renamed."""
    try:
        if not stat.S_ISDIR(os.lstat(staging).st_mode):
            return  # missing, or a link: never followed to delete through it
    except OSError:
        return
    for entry in staging.iterdir():
        _remove(entry)
    try:
        staging.rmdir()
    except OSError:
        pass


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _encoded(files: Mapping[str, str | bytes]) -> dict[str, bytes]:
    if not files:
        raise PublicationError("A run needs at least one file to publish.")
    encoded: dict[str, bytes] = {}
    for name, content in files.items():
        if (
            not isinstance(name, str)
            or not _FILE_NAME.fullmatch(name)
            or name == MANIFEST_NAME
        ):
            raise PublicationError(
                f"{name!r} cannot be published: a name must be a single path "
                f"component without a leading dot, and {MANIFEST_NAME!r} is reserved."
            )
        encoded[name] = content.encode("utf-8") if isinstance(content, str) else bytes(content)
    return encoded


def _new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{stamp}-{uuid.uuid4().hex}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse(data: bytes, what: str) -> dict[str, Any]:
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise CorruptPublicationError(f"{what} is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise CorruptPublicationError(f"{what} is not a JSON object.")
    return value
