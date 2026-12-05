"""Message catalogues for human-facing labels (ADK-15).

Structure only, deliberately small. A label shown to a person -- a report
heading, a column header -- is looked up by a **stable message id** in a
per-language catalogue. English is the default and the fallback: an id missing
from a catalogue is shown in English, never as the id and never as an empty
string. Finding messages, recommendations and errors are not translated; their
``code`` is the stable identifier a caller can translate from.

Add a language by adding a catalogue; add a label by adding its id to
``"en"`` first (a test checks every other catalogue only uses ids ``"en"`` has).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from aidatasetkit.core.exceptions import ValidationError

__all__ = [
    "MESSAGE_CATALOGUES",
    "RIGHT_TO_LEFT_LANGUAGES",
    "SUPPORTED_LANGUAGES",
    "message",
    "require_language",
    "text_direction",
]

_EN: dict[str, str] = {
    "report.title": "AIDatasetKit audit",
    "report.section.date_inference": "Date inference",
    "report.section.schema_contract": "Schema contract",
    "report.section.input": "Input",
    "report.section.identity": "Dataset identity",
    "report.section.columns": "Columns",
    "report.section.datetimes": "Datetime profiling",
    "report.section.findings": "Safety findings",
    "report.section.decisions": "Preprocessing plan",
    "report.section.lineage": "Feature lineage",
    "report.section.model": "Model compatibility",
    "report.section.limitations": "Known limitations",
    "report.section.provenance": "Provenance",
}

_AR: dict[str, str] = {
    "report.title": "تدقيق AIDatasetKit",
    "report.section.date_inference": "استنتاج التواريخ",
    "report.section.schema_contract": "عقد المخطط",
    "report.section.input": "المدخلات",
    "report.section.identity": "هوية مجموعة البيانات",
    "report.section.columns": "الأعمدة",
    "report.section.datetimes": "تحليل أعمدة التاريخ والوقت",
    "report.section.findings": "نتائج السلامة",
    "report.section.decisions": "خطة المعالجة المسبقة",
    "report.section.lineage": "تتبّع الخصائص",
    "report.section.model": "توافق النموذج",
    "report.section.limitations": "القيود المعروفة",
    "report.section.provenance": "المصدر",
}

#: Language code -> read-only catalogue of message id -> text.
MESSAGE_CATALOGUES: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {"en": MappingProxyType(_EN), "ar": MappingProxyType(_AR)}
)

#: Languages a caller may request.
SUPPORTED_LANGUAGES: tuple[str, ...] = tuple(MESSAGE_CATALOGUES)

#: Languages written right to left.
RIGHT_TO_LEFT_LANGUAGES: frozenset[str] = frozenset({"ar"})


def require_language(language: object) -> str:
    """Return ``language`` if supported, else raise ``ValidationError``."""
    if not isinstance(language, str) or language not in MESSAGE_CATALOGUES:
        raise ValidationError(
            f"language must be one of {list(SUPPORTED_LANGUAGES)}, got {language!r}."
        )
    return language


def text_direction(language: str) -> str:
    """``"rtl"`` for a right-to-left language, else ``"ltr"``."""
    return "rtl" if require_language(language) in RIGHT_TO_LEFT_LANGUAGES else "ltr"


def message(message_id: str, language: str = "en") -> str:
    """The text of ``message_id`` in ``language``, falling back to English.

    Raises:
        ValidationError: Unsupported language, or an id English does not define.
    """
    catalogue = MESSAGE_CATALOGUES[require_language(language)]
    if message_id not in _EN:
        raise ValidationError(f"Unknown message id {message_id!r}.")
    return catalogue.get(message_id, _EN[message_id])
