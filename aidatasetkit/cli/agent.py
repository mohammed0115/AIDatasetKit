"""CLI commands for agents and the Gen II engines (G2-ORC-03): JSON in, JSON out.

Every engine command builds a small :class:`~aidatasetkit.orchestration.Plan`
from its arguments and runs it through :func:`~aidatasetkit.orchestration.execute`,
so the plan rules and approvals apply exactly as they do in Python. The plan is
deterministic: ``--print-plan`` prints it without running anything, ``aidatasetkit
plan approve`` turns it into an approval file, and the same command with
``--approval FILE`` then runs it. A gated step (tuning, the final holdout,
model files, deep learning) never runs without an approval file.

Output is JSON on stdout (and in ``--output`` when given). Exit codes:
0 the plan is valid / every step completed; 1 the command could not run or a
step failed; 2 the plan breaks a rule; 3 a gated step has no approval, or a
leakage pre-check blocked training.

What it does not do: analyse anything itself. Tables are read by
:func:`aidatasetkit.ingestion.load_table` with the default limits; every
number comes from an engine.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from aidatasetkit.core.exceptions import (
    ApprovalError,
    ConfigurationError,
    PlanValidationError,
)

__all__ = ["AGENT_COMMANDS", "add_agent_commands", "run_agent_command"]

EXIT_OK, EXIT_ERROR, EXIT_INVALID, EXIT_BLOCKED = 0, 1, 2, 3

#: Engine commands -> help text.
_ENGINE_HELP: dict[str, str] = {
    "cross-validate": "Leakage pre-check, then cross-validate one model on a table.",
    "tune": "Leakage pre-check, then tune one model by cross-validation (gated).",
    "explain": "Fit on TRAIN, explain on held-out EVAL rows (permutation, native or SHAP).",
    "drift": "Compare CURRENT rows with REFERENCE rows; recommendations only.",
    "forecast": "Fit ETS/ARIMA on a time-ordered table and forecast with baselines.",
    "backtest": "Rolling-origin backtest of ETS/ARIMA against the naive baselines.",
    "save": "Leakage pre-check, fit, save the model in the workspace (gated).",
    "load": "Verify and load a saved model from the workspace (gated).",
    "predict": "Load a saved model (gated) and predict for ROWS in batches.",
}

AGENT_COMMANDS: tuple[str, ...] = ("capabilities", "plan", *_ENGINE_HELP)


def _json_argument(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"not valid JSON: {error.msg}") from error


def _binding(text: str) -> tuple[str, Path]:
    role, sep, path = text.partition("=")
    if not sep or not role or not path:
        raise argparse.ArgumentTypeError("expected ROLE=PATH")
    return role, Path(path)


def _add_output_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, default=None,
                        help="Also write the JSON result to this file.")
    parser.add_argument("--debug", action="store_true",
                        help="Show the full traceback on failure.")


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--approval", type=Path, action="append", default=[],
                        help="Approval JSON from 'aidatasetkit plan approve' (repeatable).")
    parser.add_argument("--workspace", type=Path, default=None,
                        help="Directory that model paths are relative to.")
    parser.add_argument("--print-plan", action="store_true",
                        help="Print the plan JSON and exit without running it.")
    parser.add_argument("--params", type=_json_argument, default=None,
                        help="JSON object of extra arguments for the main step.")
    _add_output_options(parser)


def _add_capabilities_command(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "capabilities", help="List the capabilities (JSON) or export them as tool schemas.")
    parser.add_argument("--all", action="store_true",
                        help="Include capabilities whose optional extra is not installed.")
    parser.add_argument(
        "--format", default="json",
        choices=("json", "json_schema", "function_parameters", "input_schema", "plan_schema"),
        help="json: full records; json_schema / function_parameters / input_schema: tool "
             "definitions; plan_schema: the JSON Schema of a plan document.")
    _add_output_options(parser)


def _add_plan_command(subparsers: Any) -> None:
    parser = subparsers.add_parser("plan", help="Validate, approve or execute a plan JSON file.")
    actions = parser.add_subparsers(dest="plan_action", required=True,
                                    parser_class=type(parser))
    validate = actions.add_parser("validate", help="Check a plan; run nothing.")
    validate.add_argument("plan", type=Path)
    _add_output_options(validate)
    approve = actions.add_parser("approve", help="Approve the gated steps of a valid plan.")
    approve.add_argument("plan", type=Path)
    approve.add_argument("--approver", required=True, help="Who approves.")
    approve.add_argument("--step", action="append", default=None,
                         help="Approve only this step (repeatable); default: every gated step.")
    approve.add_argument("--note", default="", help="Free text kept in the approval.")
    _add_output_options(approve)
    execute = actions.add_parser("execute", help="Run a plan with tables bound to its roles.")
    execute.add_argument("plan", type=Path)
    execute.add_argument("--data", type=_binding, action="append", default=[],
                         metavar="ROLE=PATH", help="Bind a table file to a role (repeatable).")
    _add_run_options(execute)


def _add_engine_command(subparsers: Any, name: str) -> None:
    parser = subparsers.add_parser(name, help=_ENGINE_HELP[name], description=_ENGINE_HELP[name])
    positionals = {
        "explain": ("train", "evaluation"), "drift": ("reference", "current"),
        "load": ("model_path",), "predict": ("model_path", "rows"),
    }.get(name, ("data",))
    for positional in positionals:
        parser.add_argument(positional, type=str if positional == "model_path" else Path)
    if name in ("cross-validate", "tune", "explain", "save"):
        parser.add_argument("--target", required=True, help="The label column.")
        parser.add_argument("--model", required=True, help="A registered model name.")
        parser.add_argument("--positive-label", default=None,
                            help="The positive class of a binary target.")
    if name in ("cross-validate", "tune"):
        parser.add_argument("--time-column", default=None,
                            help="Rows are ordered in time by this column (forward folds).")
    if name == "explain":
        parser.add_argument("--method", default="permutation",
                            choices=("permutation", "native", "shap"))
    if name in ("forecast", "backtest"):
        parser.add_argument("--value-column", required=True)
        parser.add_argument("--time-column", required=True)
        parser.add_argument("--model", type=_json_argument, default={"kind": "ets"},
                            help='Forecast model JSON, e.g. {"kind": "ets", "trend": "add"}.')
        parser.add_argument("--horizon", type=int, default=1 if name == "backtest" else 6)
        parser.add_argument("--frequency", default=None,
                            choices=("day", "week", "month", "quarter", "year"),
                            help="Read text time labels as calendar periods of this size.")
    if name == "save":
        parser.add_argument("--name", required=True,
                            help="Directory name of the saved model inside --workspace.")
    if name == "predict":
        parser.add_argument("--id-column", default=None)
        parser.add_argument("--predictions-out", type=Path, default=None,
                            help="Write the predictions (and ids) to this CSV file.")
    _add_run_options(parser)


def add_agent_commands(subparsers: Any) -> None:
    """Register every agent and engine command on the top-level subparsers."""
    _add_capabilities_command(subparsers)
    _add_plan_command(subparsers)
    for name in _ENGINE_HELP:
        _add_engine_command(subparsers, name)


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #


def _emit(payload: Any, args: argparse.Namespace) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    if getattr(args, "output", None) is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")


def _read_json(path: Path, what: str) -> Any:
    if not path.is_file():
        raise FileNotFoundError(2, "No such file", str(path))
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"{what} {path.name} is not valid UTF-8 JSON: {error}") from error


def _load(path: Path) -> Any:
    from aidatasetkit.ingestion import load_table

    if not path.is_file():
        raise FileNotFoundError(2, "No such file", str(path))
    return load_table(path).frame


def _capabilities(args: argparse.Namespace) -> int:
    from aidatasetkit.capabilities import describe_capabilities, export_tools
    from aidatasetkit.orchestration import plan_json_schema

    if args.format == "json":
        payload: Any = describe_capabilities(available_only=not args.all)
    elif args.format == "plan_schema":
        payload = plan_json_schema()
    else:
        payload = export_tools(args.format, available_only=not args.all)
    _emit(payload, args)
    return EXIT_OK


def _plan(args: argparse.Namespace) -> int:
    from aidatasetkit.orchestration import approve, validate_plan

    document = _read_json(args.plan, "plan")
    if args.plan_action == "validate":
        report = validate_plan(document)
        _emit(report.to_dict(), args)
        return EXIT_OK if report.valid else EXIT_INVALID
    if args.plan_action == "approve":
        approval = approve(document, args.approver, args.step, note=args.note)
        _emit(approval.to_dict(), args)
        return EXIT_OK
    data = {role: path for role, path in args.data}
    return _run(document, data, args)


def _run(plan: Any, files: Mapping[str, Path], args: argparse.Namespace) -> int:
    from aidatasetkit.orchestration import Plan, execute

    document = plan.to_dict() if isinstance(plan, Plan) else plan
    if args.print_plan:
        _emit(document, args)
        return EXIT_OK
    approvals = [_read_json(path, "approval") for path in args.approval]
    if args.workspace is not None:
        args.workspace.mkdir(parents=True, exist_ok=True)
    tables = {role: _load(path) for role, path in files.items()}
    report = execute(document, approvals, tables, workspace=args.workspace)
    target = getattr(args, "predictions_out", None)
    if target is not None and report.status == "completed":
        from aidatasetkit.visualization.exports import write_neutralized_csv

        target.parent.mkdir(parents=True, exist_ok=True)
        write_neutralized_csv(report.result("main").to_frame(), target)
    _emit(report.to_dict(), args)
    if report.status == "completed":
        return EXIT_OK
    return EXIT_BLOCKED if report.status == "blocked" else EXIT_ERROR


def _learning_params(args: argparse.Namespace, frame_key: str = "frame") -> dict[str, Any]:
    params: dict[str, Any] = {frame_key: {"$data": "data"}, "target": args.target,
                              "model": args.model}
    if args.positive_label is not None:
        params["positive_label"] = args.positive_label
    return params


def _leak() -> dict[str, Any]:
    return {"id": "leakage", "capability": "profiling.check_leakage",
            "params": {"frame": {"$data": "data"}}}


def _with_target(step: dict[str, Any], target: str) -> dict[str, Any]:
    step["params"]["target"] = target
    return step


def _search_plan(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Path]]:
    capability = "validation.cross_validate" if args.command == "cross-validate" \
        else "optimization.tune"
    params = {**_learning_params(args), **(args.params or {})}
    if args.time_column:
        params.setdefault("time_column", args.time_column)
        params.setdefault("strategy", "time_series")
    datasets = {"data": {"kind": "table", "time_column": args.time_column}}
    steps = [_with_target(_leak(), args.target),
             {"id": "main", "capability": capability, "params": params}]
    return _document(args.command, datasets, steps), {"data": args.data}


_EXPLAIN_METHODS = {"permutation": "explain.permutation_importance",
                    "native": "explain.native_importance", "shap": "explain.shap_values"}


def _explain_plan(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Path]]:
    extra = args.params or {}
    capability = _EXPLAIN_METHODS[args.method]
    params: dict[str, Any] = {"result": {"$step": "fit"}}
    if args.method != "native":
        params["frame"] = {"$data": "evaluation"}
    if args.method == "permutation":
        params["target"] = args.target
    steps = [_with_target(_leak(), args.target),
             {"id": "fit", "capability": "training.fit_model", "params": _learning_params(args)},
             {"id": "main", "capability": capability, "params": {**params, **extra}}]
    datasets = {"data": {"kind": "table"}, "evaluation": {"kind": "table"}}
    return _document("explain", datasets, steps), {"data": args.train,
                                                   "evaluation": args.evaluation}


def _monitoring_plan(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Path]]:
    params = {"reference": {"$data": "reference"}, "current": {"$data": "current"},
              **(args.params or {})}
    datasets = {"reference": {"kind": "reference"}, "current": {"kind": "current"}}
    steps = [{"id": "main", "capability": "monitoring.detect_drift", "params": params}]
    return _document("drift", datasets, steps), {"reference": args.reference,
                                                 "current": args.current}


def _forecast_plan(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Path]]:
    capability = "forecasting.fit_forecast" if args.command == "forecast" \
        else "forecasting.rolling_backtest"
    params = {"frame": {"$data": "data"}, "value_column": args.value_column,
              "time_column": args.time_column, "model": args.model, "horizon": args.horizon}
    if args.frequency:
        params["frequency"] = args.frequency
    params.update(args.params or {})
    datasets = {"data": {"kind": "table", "time_column": args.time_column}}
    steps = [{"id": "main", "capability": capability, "params": params}]
    return _document(args.command, datasets, steps), {"data": args.data}


def _lifecycle_plan(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Path]]:
    extra = args.params or {}
    if args.command == "save":
        steps = [_with_target(_leak(), args.target),
                 {"id": "fit", "capability": "training.fit_model", "params": _learning_params(args)},
                 {"id": "main", "capability": "lifecycle.save_model",
                  "params": {"model": {"$step": "fit"}, "path": args.name, **extra}}]
        return _document("save", {"data": {"kind": "table"}}, steps), {"data": args.data}
    load_params: dict[str, Any] = {"path": args.model_path}
    if args.command == "load":
        load_params.update(extra)
    load = {"id": "load", "capability": "lifecycle.load_model", "params": load_params}
    if args.command == "load":
        return _document("load", {}, [load]), {}
    predict = {"model": {"$step": "load"}, "rows": {"$data": "rows"}, **extra}
    if args.id_column:
        predict["id_column"] = args.id_column
    steps = [load, {"id": "main", "capability": "lifecycle.predict_batch", "params": predict}]
    return _document("predict", {"rows": {"kind": "table"}}, steps), {"rows": args.rows}


def _document(name: str, datasets: dict[str, Any], steps: list[dict[str, Any]]) -> dict[str, Any]:
    from aidatasetkit.orchestration import PLAN_SCHEMA

    return {"schema": PLAN_SCHEMA, "name": f"cli-{name}", "description": "",
            "datasets": datasets, "steps": steps}


_BUILDERS: dict[str, Callable[[argparse.Namespace], tuple[dict[str, Any], dict[str, Path]]]] = {
    "cross-validate": _search_plan, "tune": _search_plan, "explain": _explain_plan,
    "drift": _monitoring_plan, "forecast": _forecast_plan, "backtest": _forecast_plan,
    "save": _lifecycle_plan, "load": _lifecycle_plan, "predict": _lifecycle_plan,
}


def run_agent_command(args: argparse.Namespace) -> int | None:
    """Run an agent or engine command; ``None`` when ``args`` is another command.

    A refused plan and a missing approval are results, not crashes: they are
    printed as JSON (``{"error", "message", "issues"}``) with exit 2 or 3.
    """
    if args.command not in AGENT_COMMANDS:
        return None
    try:
        if args.command == "capabilities":
            return _capabilities(args)
        if args.command == "plan":
            return _plan(args)
        document, files = _BUILDERS[args.command](args)
        return _run(document, files, args)
    except PlanValidationError as error:
        _emit({"error": type(error).__name__, "message": str(error),
               "issues": list(error.issues)}, args)
        return EXIT_INVALID
    except ApprovalError as error:
        _emit({"error": type(error).__name__, "message": str(error), "issues": []}, args)
        return EXIT_BLOCKED
