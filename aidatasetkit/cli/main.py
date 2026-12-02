"""``aidatasetkit audit`` -- the first thing a new user runs.

The command orchestrates existing public components and adds no analysis of its
own. It reads a file, calls the profiler, the quality inspector, the task
detector, the planner, and the evidence builder in that order, and writes what
they produced. Every judgement it reports was made by a layer below it.

Two behaviours are worth stating up front because they are unusual.

**It does not train a model.** A ``--model`` argument selects a *capability
context*, so the plan can record why a scaler is present or why the output is
dense. No estimator is ever constructed and no model is ever fitted. The
*preprocessor* is fitted, which is a different thing and the reason lineage can
report what a column actually became rather than only what was intended.

**A failed analysis still produces an artifact.** If preprocessing cannot be
planned -- an infinity in a column, duplicate labels, no usable features -- the
run does not end with a traceback and an empty directory. It writes the audit it
does have, with the verdict ``BLOCKED`` and the reason recorded, because "this
dataset could not be prepared, and here is exactly why" is the most useful thing
an audit tool can say on a bad day.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from aidatasetkit.core.exceptions import (
    AIDatasetKitError,
    AmbiguousModelAliasError,
    ConfigurationError,
    IncompatibleModelError,
)
from aidatasetkit.ingestion import (
    IngestionLimits,
    SUPPORTED_ENCODINGS,
    LoadOptions,
    UnsupportedFormatError,
    resolve_format,
)
from aidatasetkit.evidence import (
    AuditBuilder,
    Verdict,
    canonical_json,
    render_report,
    verdict_at_least,
)


_DEFAULT_INGESTION_LIMITS = IngestionLimits()

__all__ = ["main", "EXIT_CODES"]

_logger = logging.getLogger(__name__)

#: What the process returns, and what each value means to a CI job.
#:
#: ==== ==============================================================
#: Code Meaning
#: ==== ==============================================================
#: 0    The verdict is below the failure threshold.
#: 1    The command could not run: bad file, bad option, unreadable output path.
#: 2    The verdict met the threshold and is not ``BLOCKED``.
#: 3    The verdict is ``BLOCKED`` and that meets the threshold.
#: ==== ==============================================================
#:
#: 2 does not mean ``REVIEW_REQUIRED`` specifically. Under ``--fail-on warning``
#: a ``READY_WITH_WARNINGS`` verdict also returns 2, because the code answers
#: "did this meet the bar you set", not "which verdict was it" -- the verdict
#: itself is in ``audit.json`` and in the summary above it.
#:
#: 2 and 3 are *policy* outcomes, not errors: the tool worked and is reporting
#: what it found. Only 1 means the audit itself could not be produced.
EXIT_CODES: dict[str, int] = {"ok": 0, "usage": 1, "review": 2, "blocked": 3}

#: ``--fail-on`` values, mapped to the least serious verdict that trips them.
#: ``never`` is handled separately and deliberately absent here, so the mapping
#: contains only thresholds that mean something.
_FAIL_ON: dict[str, Verdict] = {
    "warning": Verdict.READY_WITH_WARNINGS,
    "review": Verdict.REVIEW_REQUIRED,
    "error": Verdict.BLOCKED,
}

#: Every accepted ``--fail-on`` value, including the one that never fails.
_FAIL_ON_CHOICES: tuple[str, ...] = ("never", "warning", "review", "error")

#: ``--delimiter`` spellings -> the character. A tab cannot be typed reliably on
#: a command line, so it has a name.
_DELIMITER_CHOICES: dict[str, str] = {",": ",", ";": ";", "|": "|", "tab": "\t"}


class _Parser(argparse.ArgumentParser):
    """An argument parser whose usage errors obey this command's exit codes.

    ``argparse`` exits 2 on a bad flag, and 2 is the code this tool documents as
    "the verdict met your threshold". A CI job seeing 2 could not tell a dataset
    that needs review from a typo in the command line, which makes the whole
    exit-code contract unusable for the job it exists for. Usage errors are
    exit 1, like every other thing the command could not do.
    """

    def error(self, message: str) -> None:  # type: ignore[override]
        self.print_usage(sys.stderr)
        print(f"error: {message}", file=sys.stderr)
        raise SystemExit(EXIT_CODES["usage"])


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser. Separate so tests can inspect the contract."""
    from aidatasetkit import __version__

    parser = _Parser(
        prog="aidatasetkit",
        description=(
            "The safety and audit layer for tabular machine learning. Inspect a "
            "dataset before you train on it: profile every column, check for "
            "leakage and quality problems, record what preprocessing would do "
            "and why, and write the evidence to disk."
        ),
        epilog=(
            "Exit codes: 0 the verdict is below your --fail-on threshold; "
            "1 the command could not run; 2 the verdict met the threshold and is "
            "not blocked; 3 the verdict is blocked. Nothing is ever trained."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"aidatasetkit {__version__}",
        help="Show the installed version and exit.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    audit = subparsers.add_parser(
        "audit",
        help="Inspect a CSV, TSV, JSON, JSONL, Parquet, Feather, Excel or SQLite file and write audit.json, lineage.json, and report.html.",
        description=(
            "Audit one CSV, TSV, JSON, JSONL, Parquet, Feather, Excel or SQLite file. Writes "
            "three artifacts: audit.json (the canonical machine-readable record), "
            "lineage.json (each input column and what it became), and report.html "
            "(the same evidence rendered for a person). Nothing is trained, and "
            "your data is never modified."
        ),
        epilog=(
            "Exit codes: 0 below the --fail-on threshold; 1 the command could not "
            "run; 2 the threshold was met and the verdict is not blocked; 3 the "
            "verdict is blocked. An artifact holds counts, ratios and digests "
            "rather than your data, but it does hold column names, class labels, "
            "numeric minima and maxima, and one-hot category names -- review one "
            "before sharing it outside your team."
        ),
    )
    audit.add_argument(
        "path",
        type=Path,
        help="Path to a .csv, .tsv, .json, .jsonl, .parquet, .feather, .xlsx, .xls, .sqlite or .sqlite3 file.",
    )
    audit.add_argument(
        "--target", default=None, help="Column holding the label, if there is one."
    )
    audit.add_argument(
        "--task",
        default=None,
        choices=["classification", "regression"],
        help=(
            "Task hint, and the way to say which family a shared model alias "
            "means. Detected from the target when omitted. Regression models "
            "and their preprocessing are verified; the readiness verdict is "
            "not, and a regression run says so."
        ),
    )
    audit.add_argument(
        "--model",
        default=None,
        help=(
            "Optional model context, by canonical name or alias. Used only to "
            "record which capabilities shaped the plan; nothing is trained. "
            "Most short aliases name a family and need --task to settle them."
        ),
    )
    audit.add_argument(
        "--output",
        type=Path,
        default=Path("./aidk-audit"),
        help=(
            "Directory for the artifacts. Created if missing. Each audit is "
            "published as a complete run under runs/<run_id>/ and CURRENT names "
            "the latest one; read CURRENT, not a file you found in a runs folder."
        ),
    )
    audit.add_argument(
        "--fail-on",
        default="review",
        choices=_FAIL_ON_CHOICES,
        help=(
            "Lowest verdict that should make this command exit non-zero. "
            "Defaults to 'review': a dataset with something awaiting a human "
            "decision stops the build, because a safety gate that waves those "
            "through is not a gate. Use 'error' to block only on errors, "
            "'warning' to be stricter, or 'never' to always exit 0."
        ),
    )
    audit.add_argument(
        "--contract",
        default=None,
        metavar="PATH",
        help=(
            "JSON schema contract to check the loaded table against. Violations "
            "are recorded in audit.json under schema_contract and participate in "
            "the verdict. The source table is never modified."
        ),
    )
    audit.add_argument(
        "--include-values",
        action="store_true",
        help=(
            "Turn OFF redaction everywhere: the most frequent value of each "
            "column, and any value quoted inside a quality finding, are written "
            "in plain text. Off by default, because those are real data."
        ),
    )
    audit.add_argument(
        "--encoding",
        default="utf-8",
        choices=list(SUPPORTED_ENCODINGS),
        help=(
            "Encoding the file was written in. Defaults to utf-8 (a UTF-8 "
            "byte-order mark is honoured). Never guessed: an undecodable file "
            "is refused, not read as something else."
        ),
    )
    audit.add_argument(
        "--delimiter",
        default=None,
        choices=sorted(_DELIMITER_CHOICES),
        help=(
            "Field delimiter: ',', ';', '|' or 'tab'. Detected when omitted; a "
            "file that splits consistently under more than one is refused and "
            "needs this flag."
        ),
    )
    audit.add_argument(
        "--sheet",
        default=None,
        help=(
            "Worksheet to read from an .xlsx or .xls workbook. Required when the "
            "workbook has more than one sheet; refused for every other format."
        ),
    )
    audit.add_argument(
        "--table",
        default=None,
        help=(
            "Ordinary table to read from a .sqlite or .sqlite3 database. "
            "Required when the database has more than one; refused for every "
            "other format. Views, virtual tables and sqlite_* tables are not "
            "accepted."
        ),
    )
    audit.add_argument(
        "--chunked-profile",
        action="store_true",
        help=(
            "Also profile a CSV or TSV file in chunks and record that scan in "
            "the artifact. Off by default. The verdict still comes from the "
            "full-table audit. Refused for every other format."
        ),
    )
    audit.add_argument(
        "--chunk-rows",
        type=_positive_integer,
        default=None,
        help=(
            "Rows held at once during --chunked-profile. Requires that flag. "
            "The default scan uses 10000."
        ),
    )
    for option, destination, help_text, default in (
        ("--max-input-bytes", "max_source_bytes", "Maximum source file bytes.", _DEFAULT_INGESTION_LIMITS.max_source_bytes),
        ("--max-rows", "max_rows", "Maximum data rows.", _DEFAULT_INGESTION_LIMITS.max_rows),
        ("--max-columns", "max_columns", "Maximum columns.", _DEFAULT_INGESTION_LIMITS.max_columns),
        ("--max-cells", "max_cells", "Maximum total data cells.", _DEFAULT_INGESTION_LIMITS.max_cells),
        ("--max-field-length", "max_field_length", "Maximum CSV/TSV field characters.", _DEFAULT_INGESTION_LIMITS.max_field_length),
    ):
        audit.add_argument(option, dest=destination, type=_positive_integer, default=default, help=help_text)

    transform = subparsers.add_parser(
        "transform",
        help="Apply a declared JSON transform recipe to a table (no eval/exec).",
        description=(
            "Load one CSV/TSV table and apply a JSON recipe of declared "
            "transform operations. Writes the output table and a privacy-safe "
            "lineage JSON. Arbitrary expressions and callables are refused."
        ),
    )
    transform.add_argument("path", type=Path, help="Input CSV or TSV path.")
    transform.add_argument(
        "--recipe",
        type=Path,
        required=True,
        help="JSON file: {\"operations\": [{\"operation_id\": ..., \"parameters\": {...}}, ...]}",
    )
    transform.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output CSV path for the transformed table.",
    )
    transform.add_argument(
        "--lineage-out",
        type=Path,
        default=None,
        help="Optional path for transform lineage JSON (defaults beside --output).",
    )
    transform.add_argument(
        "--debug",
        action="store_true",
        help="Show a traceback on unexpected failures.",
    )
    audit.add_argument(
        "--debug", action="store_true", help="Show the full traceback on failure."
    )
    return parser


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code.

    Ordinary user mistakes -- a missing file, an unknown target, an unknown model
    -- are reported as one clear line and exit 1. A traceback is shown only with
    ``--debug``, because a stack trace tells a user nothing they can act on about
    their own data.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "transform":
            return _transform(args)
        return _audit(args)
    except AIDatasetKitError as error:
        return _fail(f"{type(error).__name__}: {error}", args)
    except FileNotFoundError as error:
        return _fail(f"File not found: {error.filename}", args)
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        return _fail("Interrupted.", args)
    except Exception as error:  # noqa: BLE001 - the CLI is the last line of defence
        # G10-16: unexpected failures surface as InternalError without claiming
        # success. Full detail remains available via --debug (re-raise path).
        from aidatasetkit.core.exceptions import InternalError

        _logger.exception("Unhandled internal error in CLI")
        wrapped = InternalError()
        if getattr(args, "debug", False):
            raise wrapped from error
        return _fail(f"{type(wrapped).__name__}: {wrapped}", args)


def _fail(message: str, args: argparse.Namespace) -> int:
    if getattr(args, "debug", False):
        raise
    print(f"error: {message}", file=sys.stderr)
    return EXIT_CODES["usage"]


def _audit(args: argparse.Namespace) -> int:
    """Run one audit. Every analytical step here belongs to a public component.

    The file checks come first, deliberately, and before any heavy import. Telling
    somebody their path is wrong should not cost the six seconds it takes to load
    pandas and scikit-learn.
    """
    path: Path = args.path
    if not path.exists():
        print(f"error: no such file: {path}", file=sys.stderr)
        return EXIT_CODES["usage"]
    try:
        resolve_format(path)
    except UnsupportedFormatError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_CODES["usage"]

    if args.output.exists() and not args.output.is_dir():
        print(
            f"error: --output must be a directory, and {args.output} is a file.",
            file=sys.stderr,
        )
        return EXIT_CODES["usage"]
    if args.chunk_rows is not None and not args.chunked_profile:
        print("error: --chunk-rows requires --chunked-profile.", file=sys.stderr)
        return EXIT_CODES["usage"]

    # The one reading authority. Every refusal -- an ambiguous or inconsistent
    # delimiter, broken quoting, an undecodable byte, a header with no rows,
    # duplicate headers -- is an IngestionError, which main() reports as one
    # line and exit 1 before anything is published.
    options = LoadOptions(
        encoding=args.encoding,
        delimiter=None if args.delimiter is None else _DELIMITER_CHOICES[args.delimiter],
    )
    limits = IngestionLimits(
        max_source_bytes=args.max_source_bytes,
        max_rows=args.max_rows,
        max_columns=args.max_columns,
        max_cells=args.max_cells,
        max_field_length=args.max_field_length,
    )
    if args.chunked_profile:
        if getattr(args, "contract", None):
            print(
                "error: --contract cannot be combined with --chunked-profile.",
                file=sys.stderr,
            )
            return EXIT_CODES["usage"]
        return _audit_chunked(args, path, options, limits)

    from aidatasetkit.core import KitConfig
    from aidatasetkit.contracts import check_schema_contract, load_schema_contract
    from aidatasetkit.ingestion import load_table
    from aidatasetkit.models import ModelFactory
    from aidatasetkit.preprocessing import PreprocessingPlanner, PreprocessorBuilder
    from aidatasetkit.profiling import DataProfiler, DataQualityInspector, TaskDetector

    loaded = load_table(
        path,
        sheet=args.sheet,
        table=args.table,
        options=options,
        limits=limits,
    )
    frame = loaded.frame

    contract_report = None
    if getattr(args, "contract", None):
        contract = load_schema_contract(args.contract)
        contract_report = check_schema_contract(frame, contract)

    if args.target is not None and args.target not in frame.columns:
        print(
            f"error: target {args.target!r} is not a column in {path.name}. "
            f"Columns are: {', '.join(map(str, frame.columns[:12]))}"
            + (" ..." if frame.shape[1] > 12 else ""),
            file=sys.stderr,
        )
        return EXIT_CODES["usage"]

    plan = None
    lineage = None
    warnings: list[str] = []
    blocked_reason: str | None = None

    registration = None
    if args.model is not None:
        if args.target is None:
            # The model context only shapes a preprocessing plan, and a plan
            # needs a target. Recording the model while silently planning
            # nothing would put a model in the artifact that influenced nothing.
            print(
                "error: --model needs --target. A model context only shapes the "
                "preprocessing plan, and a plan needs to know the label column.",
                file=sys.stderr,
            )
            return EXIT_CODES["usage"]
        try:
            registration = ModelFactory.registration(args.model, task=args.task)
        except AmbiguousModelAliasError as error:
            # The registry's message is written for the Python API and says to
            # "Pass task=", a keyword no command line accepts. The candidates it
            # names are the useful part, so they are kept and the instruction is
            # translated into the flag this program actually has.
            print(
                f"error: {error} Here that means --task classification or "
                "--task regression.",
                file=sys.stderr,
            )
            return EXIT_CODES["usage"]
        registration.require_available()

    # --- established facts, each from the layer that owns it ---------------
    # One configuration, used by every layer and recorded in the artifact. Every
    # finding below depends on these thresholds, so the audit has to carry them.
    kit_config = KitConfig()
    profile = DataProfiler(kit_config).profile(frame)
    quality = DataQualityInspector(kit_config).inspect(
        frame, profile=profile, target=args.target
    )
    target_profile = None
    if args.target is not None:
        try:
            target_profile = TaskDetector(kit_config).detect(
                frame[args.target], hint=args.task, target_name=args.target
            )
        except AIDatasetKitError as error:
            # A target nobody can type is exactly the case an audit should
            # explain rather than abort on. The profiling evidence is already in
            # hand, and it is more useful with the reason attached than not at
            # all.
            blocked_reason = f"the target could not be typed: {error}"
            warnings.append(blocked_reason)
            _logger.info("task detection failed", exc_info=True)

    if target_profile is not None and target_profile.task_type.value == "regression":
        # Accepted rather than refused: the profiling and quality evidence is
        # just as useful for a regression target.
        #
        # The warning is narrower than it was. Until S6 nothing regression-shaped
        # had been verified at all, so it said so. S6 held nine regressors to the
        # same executed capability contracts the classifiers pass, and drove them
        # through the same S4 path, so continuing to claim otherwise would be the
        # same failure in reverse -- telling a reader something is unproven when
        # it has been proven. What remains genuinely unverified is named instead.
        warnings.append(
            "This run was audited as a regression task. The profiling, quality, "
            "preprocessing and model-capability evidence applies: regression "
            "models are held to the same verified capability contracts as "
            "classifiers. What has not been verified is the readiness verdict "
            "itself -- its thresholds, and the leakage checks behind it, were "
            "built and measured against classification targets."
        )

    if registration is not None and target_profile is not None:
        # The model was resolved before the target was typed -- it has to be,
        # because --task may be absent and the registry needs *something* to
        # narrow a shared alias. So the compatibility check that
        # ModelFactory.create(name, target=...) performs has to be repeated here,
        # against what the detector actually concluded.
        #
        # Without it an audit will happily record a regressor beside a
        # classification target, with warnings == [] -- an artifact asserting a
        # contradiction, which is worse than one that refuses to be written. The
        # plan is skipped rather than the run aborted, because the profiling and
        # quality evidence is still true and still worth having.
        try:
            registration.capabilities.validate_for(target_profile)
        except IncompatibleModelError as error:
            blocked_reason = (
                f"the model does not match the detected target: {error}"
            )
            warnings.append(blocked_reason)
            _logger.info("model/target task mismatch", exc_info=True)

    if registration is not None and args.target is not None and blocked_reason is None:
        try:
            plan = PreprocessingPlanner().plan(
                frame,
                profile,
                registration.capabilities.preprocessing_profile(),
                quality=quality,
                target=args.target,
            )
        except AIDatasetKitError as error:
            # The artifact is more useful now, not less: it can say exactly why
            # this dataset cannot be prepared.
            blocked_reason = f"preprocessing could not be planned: {error}"
            warnings.append(blocked_reason)
            _logger.info("preprocessing planning failed", exc_info=True)

    if plan is not None:
        # Fitting the *preprocessor* is what turns intended lineage into observed
        # lineage: without it the artifact can say a column would be one-hot
        # encoded but not what it became. No estimator is built and no model is
        # trained -- that is S7's work and it is not done here.
        try:
            features = frame.drop(columns=[args.target])
            preprocessor = PreprocessorBuilder().build(plan, features)
            preprocessor.fit(features)
            lineage = preprocessor.lineage()
        except AIDatasetKitError as error:
            blocked_reason = f"preprocessing could not be fitted: {error}"
            warnings.append(blocked_reason)
            _logger.info("preprocessor fitting failed", exc_info=True)

    artifact = AuditBuilder(
        redact_values=not args.include_values, dataset_name=path.name
    ).build(
        frame,
        profile=profile,
        quality=quality,
        target=target_profile,
        plan=plan,
        lineage=lineage,
        model=registration,
        kit_config=kit_config,
        ingestion=loaded.metadata,
        source_selector=loaded.selector,
        # Deliberately excludes --fail-on: it decides this process's exit code
        # and changes nothing about what was found. Two audits that differ only
        # in that flag are the same audit, and the config fingerprint has to say
        # so.
        # source_file is deliberately absent for the same reason --fail-on is:
        # a file name changes nothing about what was found.
        settings={"task_hint": args.task},
        warnings=warnings,
        blocked_reason=blocked_reason,
        schema_contract=contract_report,
    )

    written = _write(artifact, args.output)
    _print_summary(artifact, written, args.output)
    return _exit_code(artifact.verdict, args.fail_on)


def _audit_chunked(
    args: argparse.Namespace,
    path: Path,
    options: LoadOptions,
    limits: IngestionLimits,
) -> int:
    """Publish a profile-only artifact. The table is never loaded as one frame."""
    if args.sheet is not None:
        print(
            "error: --sheet cannot be combined with --chunked-profile.",
            file=sys.stderr,
        )
        return EXIT_CODES["usage"]
    if args.table is not None:
        print(
            "error: --table cannot be combined with --chunked-profile.",
            file=sys.stderr,
        )
        return EXIT_CODES["usage"]
    if args.target is not None or args.model is not None:
        print(
            "error: --chunked-profile does not run target or model analysis.",
            file=sys.stderr,
        )
        return EXIT_CODES["usage"]

    from aidatasetkit.profiling.chunked import profile_delimited_chunks

    chunked_kwargs: dict[str, Any] = {}
    if args.chunk_rows is not None:
        chunked_kwargs["chunk_rows"] = args.chunk_rows
    profile = profile_delimited_chunks(
        path, options=options, limits=limits, **chunked_kwargs
    )
    artifact = AuditBuilder(
        redact_values=not args.include_values, dataset_name=path.name
    ).build_chunked(profile, dataset_name=path.name)
    written = _write(artifact, args.output)
    _print_summary(artifact, written, args.output)
    return _exit_code(artifact.verdict, args.fail_on)


def _write(artifact: Any, output: Path) -> dict[str, Path]:
    """Publish the three artifacts as one run, or leave the previous run current.

    Everything is rendered into memory before anything reaches disk, because
    rendering is where a failure is plausible -- a label that breaks an
    assumption, a value that will not serialise. Then the set is published by
    :func:`~aidatasetkit.evidence.publish_run`: written into a staging directory
    of its own, checked against a manifest, moved to ``runs/<run_id>``, and made
    current by replacing ``CURRENT`` in one step. A failure at any point leaves
    whatever was current before exactly as it was, and two audits into the same
    directory each publish a complete run; the later one is current.

    Earlier versions wrote the three files straight into ``output``. Those are
    never updated or removed here -- they belong to the user -- and the summary
    says so when it finds them, so nobody mistakes them for this run.
    """
    from aidatasetkit.evidence import publish_run

    payload = artifact.to_dict()
    rendered = {
        "audit.json": canonical_json(payload),
        "lineage.json": canonical_json(artifact.lineage_dict()),
        "report.html": render_report(payload),
    }
    run = publish_run(output, rendered, created_at=artifact.created_at)
    return {name: run.path(name) for name in rendered}


#: The files earlier versions wrote directly into ``--output``.
_LEGACY_ROOT_FILES = ("audit.json", "lineage.json", "report.html")


#: How many items the summary shows before saying how many it left out. A screen
#: of five is readable; twenty is a wall nobody reads.
_SHOWN = 5


def _print_summary(artifact: Any, written: dict[str, Path], output: Path) -> None:
    """One screen, and honest about what it left off it.

    Every list here is truncated, and every truncation says so. A summary that
    showed five of twenty issues without a word would be read as "there are
    five" -- the same silent narrowing this library refuses to do to data.
    """
    counts = artifact.findings_by_severity
    dataset = artifact.dataset
    print("AIDatasetKit audit")
    print()
    print(f"Dataset:  {dataset.name or 'dataset'}")
    print(f"          {dataset.row_count:,} rows x {dataset.column_count:,} columns")
    print(f"          fingerprint {dataset.fingerprint[:16]}")
    print()
    for warning in artifact.warnings[:_SHOWN]:
        print(f"Note:     {warning}")
    if artifact.warnings:
        print()
    print(f"Verdict:  {artifact.verdict.value.replace('_', ' ').upper()}")
    for reason in artifact.verdict_reasons[:_SHOWN]:
        print(f"          {reason}")
    _print_remainder(len(artifact.verdict_reasons), _SHOWN)
    print()
    print(
        f"Findings: {counts['error']} error, {counts['warning']} warning, "
        f"{counts['info']} info"
    )

    # Most serious first, so a truncated list can never hide the finding that
    # decided the verdict.
    rank = {"error": 0, "warning": 1, "info": 2}
    highlights = sorted(
        (f for f in artifact.findings if f.severity.value in {"error", "warning"}),
        key=lambda f: (rank.get(f.severity.value, 9), f.code),
    )
    if highlights:
        print()
        print("Key issues:")
        for finding in highlights[:_SHOWN]:
            where = f"{finding.column.name}: " if finding.column else ""
            print(f"  - {where}{finding.message}")
        _print_remainder(len(highlights), _SHOWN, indent="  ")
    if artifact.review_items:
        print()
        shown = ", ".join(artifact.review_items[:_SHOWN])
        remaining = len(artifact.review_items) - _SHOWN
        more = f", and {remaining} more" if remaining > 0 else ""
        print(f"Needs review: {shown}{more}")
    print()
    print("Artifacts (now current in " + str(output / "CURRENT") + "):")
    for path in written.values():
        print(f"  {path}")
    legacy = [name for name in _LEGACY_ROOT_FILES if (output / name).is_file()]
    if legacy:
        print()
        print(
            f"Note:     {', '.join(legacy)} directly in {output} came from an older "
            "version and were not updated. The current run is the one CURRENT "
            "names."
        )
    print()


def _print_remainder(total: int, shown: int, indent: str = "          ") -> None:
    """Say how many items were left out, or nothing when none were."""
    remaining = total - shown
    if remaining > 0:
        print(f"{indent}... and {remaining} more, in audit.json")


def _exit_code(verdict: Verdict, fail_on: str) -> int:
    """Map a verdict to a process exit code under the chosen policy."""
    if fail_on == "never":
        return EXIT_CODES["ok"]
    threshold = _FAIL_ON[fail_on]
    if not verdict_at_least(verdict, threshold):
        return EXIT_CODES["ok"]
    if verdict is Verdict.BLOCKED:
        return EXIT_CODES["blocked"]
    if verdict is Verdict.REVIEW_REQUIRED:
        return EXIT_CODES["review"]
    return EXIT_CODES["review"]


def _transform(args: argparse.Namespace) -> int:
    """Apply a declared transform recipe. No expressions, no callables."""
    import json

    from aidatasetkit.evidence.serialization import canonical_json
    from aidatasetkit.ingestion import load_table
    from aidatasetkit.transform import TransformOperation, TransformPipeline

    path = args.path
    if not path.is_file():
        raise FileNotFoundError(path)
    recipe_path = args.recipe
    if not recipe_path.is_file():
        raise FileNotFoundError(recipe_path)
    payload = json.loads(recipe_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "operations" not in payload:
        raise ConfigurationError("transform recipe must be an object with 'operations'.")
    raw_ops = payload["operations"]
    if not isinstance(raw_ops, list) or not raw_ops:
        raise ConfigurationError("operations must be a non-empty list.")
    operations: list[TransformOperation] = []
    for index, item in enumerate(raw_ops):
        if not isinstance(item, dict):
            raise ConfigurationError(f"operations[{index}] must be an object.")
        op_id = item.get("operation_id")
        params = item.get("parameters")
        if not isinstance(op_id, str) or not op_id:
            raise ConfigurationError(f"operations[{index}].operation_id is required.")
        if not isinstance(params, dict):
            raise ConfigurationError(f"operations[{index}].parameters must be an object.")
        if op_id == "join_tables":
            raise ConfigurationError(
                "join_tables requires two inputs; use the Python API apply_join."
            )
        operations.append(TransformOperation(operation_id=op_id, parameters=params))

    frame = load_table(path)
    result = TransformPipeline().run(frame, operations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.frame.to_csv(args.output, index=False)
    lineage_path = args.lineage_out or args.output.with_suffix(".lineage.json")
    lineage_path.write_text(canonical_json(result.to_dict()) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    print(f"wrote {lineage_path}")
    return EXIT_CODES["ok"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
