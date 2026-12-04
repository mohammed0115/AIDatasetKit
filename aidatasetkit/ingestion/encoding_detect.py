"""Conservative encoding detection for text table files (G1-17, R6-fix NEW-R6-006).

Never auto-selects ``latin-1`` (it accepts every byte sequence). The probe is,
in order:

1. a UTF-8 byte-order mark -> ``utf-8-sig``;
2. a strict ``utf-8`` decode -> ``utf-8`` (a multi-byte character cut by the
   end of the bounded probe is not a decoding failure);
3. otherwise the file is a single-byte Windows code page, and the probe decides
   between **cp1256** (Arabic) and **cp1252** (Western European) from how the
   non-ASCII bytes sit in the text, because both code pages decode almost every
   byte and a decode that merely succeeds proves nothing:

   * A *word* is a maximal run of ASCII letters and bytes >= 0x80.
   * Under cp1256, a word made only of non-ASCII bytes that decodes to Arabic
     letters is an **Arabic word**. A word mixing ASCII letters with bytes that
     cp1256 decodes to Arabic characters (``Mu\\xf1oz`` -> ``Muًoz``) is
     **Arabic mixed into a Latin word**, which real Arabic text does not do.
   * No Arabic character at all under cp1256 -> ``cp1252``.
   * Arabic words and no mixed word (or mixed words fewer than 1 in 20) ->
     ``cp1256``; mixed words and no Arabic word (or Arabic words fewer than 1
     in 20) -> ``cp1252``. Bytes cp1252 leaves undefined (0x81, 0x8D, 0x8F,
     0x90, 0x9D) rule cp1252 out.
   * Anything else is ambiguous and refused with :class:`EncodingError` naming
     both candidates: the caller names the encoding.

The note returned says which evidence decided, so the choice is never silent.
Text is decoded strictly and never transliterated.
"""

from __future__ import annotations

import re
from pathlib import Path

from aidatasetkit.core.exceptions import EncodingError
from aidatasetkit.ingestion.types import _SUPPORTED_ENCODINGS_TEXT

__all__ = ["detect_text_encoding"]

_UTF8_BOM = b"\xef\xbb\xbf"
_PROBE_BYTES = 64 * 1024

#: A word: ASCII letters and non-ASCII bytes, split on everything else.
_WORD = re.compile(rb"[A-Za-z\x80-\xff]+")
_HAS_ASCII_LETTER = re.compile(rb"[A-Za-z]")
_HAS_HIGH = re.compile(rb"[\x80-\xff]")

#: One side must outnumber the other by this factor to decide.
_DOMINANCE = 20


def detect_text_encoding(path: Path) -> tuple[str, tuple[str, ...]]:
    """Return ``(encoding, notes)`` for a text file, or raise EncodingError."""
    probe = path.read_bytes()[:_PROBE_BYTES]
    if not probe:
        return "utf-8", ("Empty probe; defaulting to utf-8.",)
    if probe.startswith(_UTF8_BOM):
        return "utf-8-sig", ("UTF-8 BOM detected.",)
    if b"\x00" in probe:
        raise EncodingError(
            f"{path.name} contains NUL bytes; UTF-16/binary encodings are not "
            "auto-detected. Name an explicit supported encoding if appropriate."
        )
    if _is_utf8(probe, truncated=len(probe) == _PROBE_BYTES):
        return "utf-8", ("Detected encoding utf-8 via strict decode probe.",)
    return _single_byte_code_page(path.name, probe)


def _is_utf8(probe: bytes, *, truncated: bool) -> bool:
    try:
        probe.decode("utf-8")
    except UnicodeDecodeError as error:
        # The probe may end inside a multi-byte character of a longer file.
        return truncated and error.reason == "unexpected end of data" and error.end == len(probe)
    return True


def _is_arabic(char: str) -> bool:
    code = ord(char)
    return 0x0600 <= code <= 0x06FF or 0x0750 <= code <= 0x077F or 0xFB50 <= code <= 0xFEFF


def _decodes_arabic(word: bytes) -> bool:
    return any(_is_arabic(char) for char in word.decode("cp1256"))


def _word_evidence(probe: bytes) -> tuple[int, int]:
    """``(arabic_words, mixed_words)`` of the probe read as cp1256."""
    arabic = mixed = 0
    for match in _WORD.finditer(probe):
        word = match.group()
        if not _HAS_HIGH.search(word) or not _decodes_arabic(word):
            continue
        if _HAS_ASCII_LETTER.search(word):
            mixed += 1
        else:
            arabic += 1
    return arabic, mixed


def _single_byte_code_page(name: str, probe: bytes) -> tuple[str, tuple[str, ...]]:
    try:
        probe.decode("cp1252")
        cp1252_possible = True
    except UnicodeDecodeError:
        cp1252_possible = False
    if not any(_is_arabic(char) for char in probe.decode("cp1256")):
        if cp1252_possible:
            return "cp1252", (
                "Detected encoding cp1252 (Windows-1252): the file is not utf-8, and no "
                "byte reads as an Arabic letter under cp1256.",
            )
        raise _ambiguous(name, "it holds bytes cp1252 leaves undefined and no Arabic text")
    arabic, mixed = _word_evidence(probe)
    if not cp1252_possible or mixed * _DOMINANCE <= arabic:
        if mixed * _DOMINANCE > arabic:
            raise _ambiguous(name, f"{mixed} Latin word(s) would carry Arabic letters under cp1256")
        return "cp1256", (
            f"Detected encoding cp1256 (Arabic): {arabic} word(s) decode as Arabic and "
            f"{mixed} mix Arabic letters into a Latin word.",
        )
    if arabic * _DOMINANCE <= mixed:
        return "cp1252", (
            f"Detected encoding cp1252 (Windows-1252): under cp1256, {mixed} Latin word(s) "
            f"would carry Arabic letters and {arabic} word(s) would be Arabic.",
        )
    raise _ambiguous(
        name, f"{arabic} word(s) read as Arabic and {mixed} as Latin words with Arabic letters"
    )


def _ambiguous(name: str, why: str) -> EncodingError:
    return EncodingError(
        f"{name} is not utf-8, and whether it is cp1256 (Arabic) or cp1252 "
        f"(Windows-1252) cannot be decided safely: {why}. Name the encoding "
        f"(supported: {_SUPPORTED_ENCODINGS_TEXT})."
    )
