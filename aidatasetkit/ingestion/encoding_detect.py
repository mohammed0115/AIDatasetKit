"""Conservative encoding detection for text table files (G1-17).

Never auto-selects ``latin-1`` (it accepts every byte sequence). Prefers BOM,
then strict utf-8 / utf-8-sig, then cp1256. Raises :class:`EncodingError` when
detection is ambiguous or fails.
"""

from __future__ import annotations

from pathlib import Path

from aidatasetkit.core.exceptions import EncodingError

__all__ = ["detect_text_encoding"]

_UTF8_BOM = b"\xef\xbb\xbf"
_PROBE_BYTES = 64 * 1024


def detect_text_encoding(path: Path) -> tuple[str, tuple[str, ...]]:
    """Return ``(encoding, notes)`` for a text file, or raise EncodingError."""
    probe = path.read_bytes()[:_PROBE_BYTES]
    notes: list[str] = []
    if not probe:
        return "utf-8", ("Empty probe; defaulting to utf-8.",)
    if probe.startswith(_UTF8_BOM):
        return "utf-8-sig", ("UTF-8 BOM detected.",)
    if b"\x00" in probe:
        raise EncodingError(
            f"{path.name} contains NUL bytes; UTF-16/binary encodings are not "
            "auto-detected. Name an explicit supported encoding if appropriate."
        )
    for encoding in ("utf-8", "cp1256"):
        try:
            probe.decode(encoding)
        except UnicodeDecodeError:
            continue
        notes.append(f"Detected encoding {encoding} via strict decode probe.")
        return encoding, tuple(notes)
    raise EncodingError(
        f"{path.name} encoding could not be detected safely. "
        "Name one of: utf-8, utf-8-sig, latin-1, cp1256."
    )
