"""Table and report export helpers (G8-13/15/16/17/18).

Spreadsheet formula policy (SEC-010)
------------------------------------
A text cell whose first character a spreadsheet reads as the start of a formula
can run that formula when the exported file is opened (``=HYPERLINK(...)``
exfiltrating a neighbouring cell is the classic case). Both table exports
neutralise such cells by default; ``neutralize_formulas=False`` opts out for a
machine-to-machine round trip.

* **What is a risky text cell.** A ``str`` value -- a data cell or a column
  header -- that starts with one of :data:`FORMULA_PREFIXES`: ``=``, ``+``,
  ``-``, ``@``, tab, carriage return, line feed, or the full-width forms
  ``＝ ＋ － ＠``. A string that is exactly a plain decimal number (``"-5"``,
  ``"+1.5e3"``) cannot be a formula and is left alone.
* **Numbers are never touched.** Integer, float, boolean, datetime and other
  non-``str`` values -- including genuine negative numbers, wherever they sit --
  are written exactly as before.
* **CSV.** A risky text cell gets a leading apostrophe (``'=HYPERLINK(...)``), the
  OWASP-recommended neutralisation. The apostrophe is real content in the file,
  so a reader that wants the original drops exactly one leading ``'`` from cells
  the export result counts.
* **Excel (.xlsx).** No apostrophe is added: every text cell is written as a
  string cell (openpyxl ``data_type 's'``), never as a formula, so the value
  reads back unchanged and nothing is evaluated on open.

The number of neutralised cells and the policy are reported in
:attr:`ExportResult.limitations`, so the change is never silent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from aidatasetkit.core.exceptions import MissingDependencyError, ValidationError

__all__ = [
    "CSV_LINE_TERMINATORS",
    "FORMULA_PREFIXES",
    "ExportResult",
    "export_csv",
    "export_excel",
    "export_pdf_report",
    "neutralize_formula_text",
    "write_markdown_report",
    "write_neutralized_csv",
]

#: First characters that make a spreadsheet treat a text cell as a formula (or,
#: for tab / CR / LF, that a spreadsheet strips before reading one), plus their
#: full-width forms, which some spreadsheet input paths normalise to ASCII.
FORMULA_PREFIXES: tuple[str, ...] = (
    "=",
    "+",
    "-",
    "@",
    "\t",
    "\r",
    "\n",
    "\uff1d",  # FULLWIDTH EQUALS SIGN
    "\uff0b",  # FULLWIDTH PLUS SIGN
    "\uff0d",  # FULLWIDTH HYPHEN-MINUS
    "\uff20",  # FULLWIDTH COMMERCIAL AT
)

#: A string that is exactly one plain decimal number cannot be a formula.
_PLAIN_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)

_CSV_POLICY = (
    "SEC-010 formula policy: {count} text cell(s) (data or header) starting with "
    "= + - @ tab CR LF or a full-width form were prefixed with an apostrophe; "
    "numeric cells were not changed."
)
_EXCEL_POLICY = (
    "SEC-010 formula policy: every text cell is written as a string cell, never a "
    "formula; {count} text cell(s) (data or header) started with a formula "
    "character and are stored verbatim as text."
)
_POLICY_OFF = (
    "SEC-010 formula neutralisation was disabled by the caller "
    "(neutralize_formulas=False); {count} text cell(s) start with a formula "
    "character and may be evaluated by a spreadsheet."
)


def _is_risky(value: object) -> bool:
    return (
        isinstance(value, str)
        and value.startswith(FORMULA_PREFIXES)
        and _PLAIN_NUMBER.fullmatch(value) is None
    )


def neutralize_formula_text(value: object) -> object:
    """Return ``value`` with a leading apostrophe if it is a risky text cell.

    Only ``str`` values change; every other value (numbers included) is
    returned as is. See the module docstring for the policy.
    """
    if _is_risky(value):
        return "'" + str(value)
    return value


def _text_columns(frame: pd.DataFrame) -> list[int]:
    """Positions of columns that can hold ``str`` values.

    Object, string and categorical columns. Numeric, boolean and datetime
    columns cannot hold a ``str`` and are never touched.
    """
    positions = []
    for position in range(frame.shape[1]):
        dtype = frame.dtypes.iloc[position]
        if dtype == object or isinstance(dtype, (pd.StringDtype, pd.CategoricalDtype)):
            positions.append(position)
    return positions


def _neutralized(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """A copy of ``frame`` with risky text cells escaped, and how many there were.

    The caller's frame is never modified. Values that are not risky keep their
    dtype; a column with at least one risky cell becomes ``object``.
    """
    count = 0
    columns = list(frame.columns)
    new_columns = []
    for name in columns:
        if _is_risky(name):
            count += 1
            new_columns.append(neutralize_formula_text(name))
        else:
            new_columns.append(name)
    replacements: dict[int, pd.Series] = {}
    for position in _text_columns(frame):
        column = frame.iloc[:, position].astype(object)
        mask = column.map(_is_risky).astype(bool)
        hits = int(mask.sum())
        if hits:
            count += hits
            escaped = column.copy()
            escaped[mask] = escaped[mask].map(neutralize_formula_text)
            replacements[position] = escaped
    if count == 0:
        return frame, 0
    out = frame.copy()
    for position, series in replacements.items():
        out.isetitem(position, series.to_numpy(dtype=object))
    if new_columns != columns:
        out.columns = pd.Index(new_columns, dtype=object)
    return out, count


def _count_risky(frame: pd.DataFrame) -> int:
    count = sum(1 for name in frame.columns if _is_risky(name))
    for position in _text_columns(frame):
        column = frame.iloc[:, position].astype(object)
        count += int(column.map(_is_risky).astype(bool).sum())
    return count


@dataclass(frozen=True, slots=True)
class ExportResult:
    kind: str
    status: str
    path: str
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "status": self.status,
            "path": self.path,
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
        }


#: Line endings :func:`export_csv` accepts. ``"\n"`` is the default on every
#: platform (ADK-2): pandas would otherwise use ``os.linesep``, so the same call
#: wrote different bytes on Windows and on Linux.
CSV_LINE_TERMINATORS: tuple[str, ...] = ("\n", "\r\n")


def _csv_write_options(bom: object, line_terminator: object) -> dict[str, str]:
    if not isinstance(bom, bool):
        raise ValidationError(f"bom must be True or False, got {bom!r}.")
    if not isinstance(line_terminator, str) or line_terminator not in CSV_LINE_TERMINATORS:
        raise ValidationError(
            "line_terminator must be '\\n' or '\\r\\n', got "
            f"{line_terminator!r}."
        )
    return {
        "encoding": "utf-8-sig" if bom else "utf-8",
        "lineterminator": line_terminator,
    }


def write_neutralized_csv(
    frame: pd.DataFrame,
    path: str | Path,
    *,
    neutralize_formulas: bool = True,
    bom: bool = False,
    line_terminator: str = "\n",
) -> tuple[str, ...]:
    """Write ``frame`` as CSV under the SEC-010 policy; return the limitation note.

    Shared by :func:`export_csv` and the ``aidatasetkit transform`` command so the
    two cannot drift apart. UTF-8, without a byte-order mark unless ``bom=True``;
    rows end with ``line_terminator`` (``"\n"`` by default, on every platform).
    """
    options = _csv_write_options(bom, line_terminator)
    if neutralize_formulas:
        safe, count = _neutralized(frame)
        safe.to_csv(Path(path), index=False, **options)  # type: ignore[call-overload]
        return (_CSV_POLICY.format(count=count),)
    frame.to_csv(Path(path), index=False, **options)  # type: ignore[call-overload]
    return (_POLICY_OFF.format(count=_count_risky(frame)),)


def export_csv(
    frame: pd.DataFrame,
    path: str | Path,
    *,
    neutralize_formulas: bool = True,
    bom: bool = False,
    line_terminator: str = "\n",
) -> ExportResult:
    """Write ``frame`` to CSV without its index.

    Text cells that a spreadsheet would read as a formula are prefixed with an
    apostrophe unless ``neutralize_formulas=False`` (SEC-010; see the module
    docstring). Numeric values are never changed.

    Args:
        bom: Write a UTF-8 byte-order mark (``utf-8-sig``). Excel needs it to
            open UTF-8 text such as Arabic correctly; most other tools ignore
            it. False by default.
        line_terminator: ``"\n"`` (default, on every platform) or ``"\r\n"``.
            Anything else is a ``ValidationError``.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("export_csv requires a DataFrame.")
    target = Path(path)
    limitations = write_neutralized_csv(
        frame,
        target,
        neutralize_formulas=neutralize_formulas,
        bom=bom,
        line_terminator=line_terminator,
    )
    return ExportResult(
        kind="csv_export",
        status="ok",
        path=str(target),
        assumptions=(
            "CSV encodes the current frame values only.",
            f"Encoding {'utf-8-sig (with BOM)' if bom else 'utf-8 (no BOM)'}; "
            f"line terminator {line_terminator!r}.",
        ),
        limitations=limitations,
    )


def export_excel(
    frame: pd.DataFrame,
    path: str | Path,
    *,
    neutralize_formulas: bool = True,
    right_to_left: bool = False,
) -> ExportResult:
    """Write ``frame`` to .xlsx without its index.

    Every text cell is stored as a string cell, never a formula, unless
    ``neutralize_formulas=False`` (SEC-010). Values are written verbatim.
    ``right_to_left=True`` sets the sheet's right-to-left view (column A on the
    right), as an Arabic workbook expects (ADK-15); cell values are unchanged.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("export_excel requires a DataFrame.")
    if not isinstance(right_to_left, bool):
        raise ValidationError(f"right_to_left must be True or False, got {right_to_left!r}.")
    try:
        import openpyxl  # noqa: F401
    except ImportError as error:
        raise MissingDependencyError(
            "Excel export requires optional dependency openpyxl "
            "(install aidatasetkit[excel])."
        ) from error
    target = Path(path)
    count = _count_risky(frame)
    sheet = "Sheet1"
    with pd.ExcelWriter(target, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name=sheet)
        worksheet = writer.sheets[sheet]
        if right_to_left:
            worksheet.sheet_view.rightToLeft = True
        if neutralize_formulas:
            for row in worksheet.iter_rows():
                for cell in row:
                    # A DataFrame holds values, never formulas: the only way a
                    # cell becomes 'f' here is openpyxl reading a str that starts
                    # with '='. Store it as the text it is.
                    if cell.data_type == "f":
                        cell.data_type = "s"
    limitations: tuple[str, ...] = (
        (_EXCEL_POLICY if neutralize_formulas else _POLICY_OFF).format(count=count),
    )
    return ExportResult(
        kind="excel_export",
        status="ok",
        path=str(target),
        assumptions=("Excel export uses openpyxl when installed.",),
        limitations=limitations,
    )


def write_markdown_report(
    path: str | Path,
    *,
    title: str,
    sections: Sequence[tuple[str, str]],
    chart_paths: Sequence[str] = (),
) -> ExportResult:
    """G8-13/G8-18: markdown report with optional chart path references."""
    target = Path(path)
    lines = [f"# {title}", ""]
    for heading, body in sections:
        lines.extend([f"## {heading}", "", body, ""])
    if chart_paths:
        lines.extend(["## Charts", ""])
        for chart_path in chart_paths:
            lines.append(f"![chart]({chart_path})")
            lines.append("")
            lines.append(f"Referenced chart path: `{chart_path}`")
            lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")
    return ExportResult(
        kind="markdown_report",
        status="ok",
        path=str(target),
        assumptions=("Charts are referenced by path; no SaaS frontend is generated.",),
        limitations=(),
    )


def export_pdf_report(
    path: str | Path,
    *,
    title: str,
    body_lines: Sequence[str],
) -> ExportResult:
    """G8-17: PDF via matplotlib PdfPages when viz extra is installed."""
    try:
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.figure import Figure
    except ImportError as error:
        raise MissingDependencyError(
            "PDF export requires optional dependency matplotlib "
            "(install aidatasetkit[viz])."
        ) from error

    target = Path(path)
    figure = Figure(figsize=(8.5, 11.0))
    axes = figure.add_subplot(111)
    axes.axis("off")
    text = title + "\n\n" + "\n".join(body_lines)
    axes.text(0.05, 0.95, text, va="top", ha="left", wrap=True, fontsize=10)
    with PdfPages(target) as pdf:
        pdf.savefig(figure)
    return ExportResult(
        kind="pdf_export",
        status="ok",
        path=str(target),
        assumptions=("PDF text pages are generated from provided lines only.",),
        limitations=("This is a simple text PDF, not a layout engine.",),
    )
