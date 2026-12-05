"""Arabic-Indic digits and separators (ADK-1).

Text written in Arabic often carries numbers in Arabic-Indic digits
(U+0660..U+0669, ``٠١٢٣٤٥٦٧٨٩``) or Eastern Arabic-Indic digits (U+06F0..U+06F9,
``۰۱۲۳۴۵۶۷۸۹``), with the Arabic decimal separator U+066B (``٫``) and the Arabic
thousands separator U+066C (``٬``). pandas does not read them as numbers, so a
cast without normalisation turns ``"١٢٣"`` into a missing value.

:func:`normalize_digits` rewrites them to ASCII: digits to ``0``-``9``, the
decimal separator to ``.``, the thousands separator removed. Nothing else is
touched: the ASCII comma, the Arabic comma U+060C and the Arabic percent sign
are left as they are, so a value that still does not parse stays a failure and
is counted, never guessed.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["PHONE_LIKE", "has_non_ascii_digits", "normalize_digits"]

#: An E.164-style phone number: a leading ``+`` and 8 to 15 digits (ADK-7).
#: Read as a number it loses the ``+`` (``+966512345678`` -> ``966512345678``),
#: and the result is no longer a dialable international number.
PHONE_LIKE = re.compile(r"\s*\+\d{8,15}\s*")

_TABLE: dict[int, str | None] = {
    **{0x0660 + offset: str(offset) for offset in range(10)},
    **{0x06F0 + offset: str(offset) for offset in range(10)},
    0x066B: ".",
    0x066C: None,
}

_NON_ASCII_DIGIT = re.compile("[٠-٩۰-۹]")


def normalize_digits(value: Any) -> Any:
    """``value`` with Arabic-Indic digits and separators made ASCII; non-text unchanged."""
    if isinstance(value, str):
        return value.translate(_TABLE)
    return value


def has_non_ascii_digits(value: Any) -> bool:
    """Whether ``value`` is text holding an Arabic-Indic or Eastern Arabic-Indic digit."""
    return isinstance(value, str) and _NON_ASCII_DIGIT.search(value) is not None
