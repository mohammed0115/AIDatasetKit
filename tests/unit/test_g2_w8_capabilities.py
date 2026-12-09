"""G2-CAP-01 / G2-ORC-03: the capability registry, its schemas and tool exports.

* every public function of every Gen II engine has exactly one entry, built
  from the code (signature, annotations, docstring);
* every input schema uses only the checked JSON Schema subset, and every
  example validates against it;
* ``available()`` drops a capability whose extra is absent (simulated through
  ``find_spec``), and listing capabilities imports no optional backend;
* the three tool-export shapes carry the same schemas under tool-safe names.
"""

from __future__ import annotations

import csv
import inspect
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import aidatasetkit
from aidatasetkit import capabilities as caps
from aidatasetkit.capabilities import availability, catalog, introspect, schema_subset
from aidatasetkit.core.exceptions import PlanError

ROOT = Path(aidatasetkit.__file__).parent.parent
MATRIX = ROOT / "docs" / "gen2" / "SCIENTIFIC_CAPABILITY_MATRIX.csv"


def _public_functions() -> dict[int, str]:
    """``{id(function): "engine.name"}``; a function re-exported twice counts once."""
    found: dict[int, str] = {}
    for engine, module in catalog.ENGINE_MODULES.items():
        for name in module.__all__:
            value = getattr(module, name)
            if inspect.isfunction(value):
                found.setdefault(id(value), f"{engine}.{name}")
    return found


def test_every_public_engine_function_has_exactly_one_capability() -> None:
    calls = [id(c.call) for c in caps.list_capabilities()]
    assert len(calls) == len(set(calls))
    public = _public_functions()
    missing = sorted(public[key] for key in set(public) - set(calls))
    assert not missing, f"public engine functions without a capability entry: {missing}"
    assert set(calls) <= set(public)


def test_a_missing_entry_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    import aidatasetkit.governance as governance

    def brand_new(frame: object) -> None:
        """A new public function nobody declared."""

    monkeypatch.setattr(governance, "brand_new", brand_new, raising=False)
    monkeypatch.setattr(governance, "__all__", [*governance.__all__, "brand_new"])
    calls = {id(c.call) for c in caps.list_capabilities()}
    assert id(brand_new) in set(_public_functions()) - calls


def test_ids_engines_and_summaries_come_from_the_code() -> None:
    for capability in caps.list_capabilities():
        assert re.fullmatch(r"[a-z_]+\.[a-z_]+", capability.id)
        assert capability.id.split(".")[1] == capability.function.rsplit(".", 1)[1]
        assert capability.summary == introspect.summary_line(capability.call)
        signature = inspect.signature(capability.call)
        declared = {spec.name for spec in capability.params} | set(capability.hidden)
        assert declared == set(signature.parameters), capability.id
        for spec in capability.params:
            parameter = signature.parameters[spec.name]
            assert spec.required == (parameter.default is inspect.Parameter.empty)


def test_a_required_argument_without_json_form_stops_the_build() -> None:
    def needs_object(model: object, *, settings: "SomethingOpaque") -> None:  # noqa: F821
        """Needs an object."""

    specs, problems = introspect.param_specs(needs_object, kinds={}, hidden={})
    assert any("'settings'" in problem for problem in problems)
    decl = catalog._Decl("x.needs_object", needs_object, "value:any")
    with pytest.raises(catalog.CapabilityDeclarationError, match="settings"):
        catalog._build(decl)


def test_a_hidden_argument_must_have_a_default() -> None:
    def required(frame: int) -> None:
        """Required."""

    _, problems = introspect.param_specs(required, kinds={}, hidden={"frame": "why"})
    assert problems == ["'frame' is hidden but has no default"]


@pytest.mark.parametrize("capability", caps.list_capabilities(), ids=lambda c: c.id)
def test_schemas_use_the_checked_subset_and_examples_validate(capability) -> None:  # noqa: ANN001
    assert schema_subset.check_schema(capability.input_schema) == []
    if capability.plannable:
        assert caps.validate_arguments(capability.id, capability.example) == []
    payload = json.loads(json.dumps(capability.to_dict(available=True), allow_nan=False))
    assert payload["schema"] == "aidatasetkit.capability/1"
    assert payload["certification"] == "NOT_CERTIFIED"
    assert payload["gated"] == bool(payload["gate_reason"])
    assert payload["output_schema"]


def test_gates_follow_the_policy() -> None:
    gated = {c.id for c in caps.list_capabilities() if c.gated}
    assert gated == {
        "optimization.tune", "optimization.nested_cross_validate",
        "optimization.select_then_evaluate", "lifecycle.save_model", "lifecycle.load_model",
        "lifecycle.read_manifest",
    }
    trust = caps.get_capability("lifecycle.load_model")
    assert "trusted" in trust.hidden and trust.param("trusted") is None


def test_matrix_ids_exist_and_are_not_certified() -> None:
    with MATRIX.open(encoding="utf-8", newline="") as handle:
        rows = {row["capability_id"]: row for row in csv.DictReader(handle)}
    for capability in caps.list_capabilities():
        assert capability.matrix_ids, capability.id
        for matrix_id in capability.matrix_ids:
            assert matrix_id in rows, (capability.id, matrix_id)
            assert rows[matrix_id]["certification"] == "NOT_CERTIFIED"


def test_extras_match_pyproject() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = project["project"]["optional-dependencies"]
    for extra, packages in caps.EXTRA_PACKAGES.items():
        assert extra in extras
        declared = " ".join(extras[extra]).lower()
        assert all(package in declared for package in packages), extra
    used = {c.extra for c in caps.list_capabilities()} | {
        extra for c in caps.list_capabilities() for v in c.param_extras.values()
        for extra in v.values()}
    assert used - {None} <= set(caps.EXTRA_PACKAGES)


def test_a_capability_disappears_from_available_when_its_extra_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(availability, "_found", lambda name: True)
    everything = {c.id for c in caps.available()}
    assert "explain.shap_values" in everything
    monkeypatch.setattr(availability, "_found", lambda name: name != "shap")
    now = {c.id for c in caps.available()}
    assert everything - now == {"explain.shap_values"}
    listed = caps.describe_capabilities()
    shap = next(c for c in listed["capabilities"] if c["id"] == "explain.shap_values")
    assert shap["available"] is False and listed["extras"]["explain"] is False
    assert "explain.shap_values" not in {c["id"] for c in
                                         caps.describe_capabilities(available_only=True)
                                         ["capabilities"]}


def test_availability_is_asked_of_find_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    def find_spec(name: str) -> None:
        asked.append(name)
        return None

    monkeypatch.setattr(availability.importlib.util, "find_spec", find_spec)
    assert caps.installed_extras() == {extra: False for extra in caps.EXTRA_PACKAGES}
    assert set(asked) == {p for packages in caps.EXTRA_PACKAGES.values() for p in packages}
    assert caps.extra_installed(None) is True and caps.extra_installed("nope") is False


def test_listing_capabilities_imports_no_optional_backend() -> None:
    script = (
        "import sys, aidatasetkit.capabilities as c;"
        "c.describe_capabilities(); c.export_tools('input_schema', available_only=False);"
        "print(sorted(m for m in ('torch', 'shap', 'optuna', 'skops', 'statsmodels')"
        " if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True).stdout.strip()
    assert out == "[]"


def test_unknown_ids_are_refused_with_suggestions() -> None:
    with pytest.raises(PlanError, match="Did you mean"):
        caps.get_capability("validation.cross_validat")


@pytest.mark.parametrize("fmt", caps.TOOL_FORMATS)
def test_tool_exports_carry_the_same_schemas(fmt: str) -> None:
    exported = caps.export_tools(fmt, available_only=False)
    plannable = {c.id: c for c in caps.list_capabilities() if c.plannable}
    if fmt == "json_schema":
        assert set(exported) == set(plannable)
        for cid, schema in exported.items():
            assert schema["$schema"] == schema_subset.DIALECT
            assert schema_subset.check_schema(schema) == []
        return
    assert len(exported) == len(plannable)
    for tool in exported:
        body = tool["function"] if fmt == "function_parameters" else tool
        schema = body["parameters"] if fmt == "function_parameters" else body["input_schema"]
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", body["name"])
        cid = caps.capability_id_for_tool(body["name"])
        assert schema == plannable[cid].input_schema
        assert body["description"].startswith(plannable[cid].summary)
    json.dumps(exported, allow_nan=False)


def test_unknown_tool_format_is_refused() -> None:
    with pytest.raises(PlanError, match="Unknown tool format"):
        caps.export_tools("yaml")


# --------------------------------------------------------------------------- #
# Annotation mapping and docstrings
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        ("int", {"type": "integer"}),
        ("int | None", {"type": ["integer", "null"]}),
        ("str | Callable[..., float] | None", {"type": ["string", "null"]}),
        ("tuple[float, float]", {"type": "array", "items": {"type": "number"},
                                 "minItems": 2, "maxItems": 2}),
        ("Mapping[str, float] | None",
         {"anyOf": [{"type": "object", "additionalProperties": {"type": "number"}},
                    {"type": "null"}]}),
        ("Iterable[str] | None", {"anyOf": [{"type": "array", "items": {"type": "string"}},
                                            {"type": "null"}]}),
        ("Any", {}),
        ("KitConfig", None),
        ("KitConfig | None", {"type": "null"}),
    ],
)
def test_annotations_map_to_json_schema(annotation: str, expected) -> None:  # noqa: ANN001
    assert introspect.annotation_schema(annotation, {}) == expected


def test_enumerations_are_read_from_the_function_module() -> None:
    from aidatasetkit.validation import Strategy

    schema = introspect.annotation_schema("Strategy | str", {"Strategy": Strategy})
    assert schema == {"type": "string", "enum": [s.value for s in Strategy]}


def test_docstring_entries_naming_several_arguments_are_split() -> None:
    def documented(a: int, b: int, c: int, d: int) -> None:
        """One line.

        Args:
            a: First.
                More of the first.
            b, c,
                d: Shared text.

        Returns:
            Nothing.
        """

    assert introspect.docstring_args(documented) == {
        "a": "First. More of the first.", "b": "Shared text.", "c": "Shared text.",
        "d": "Shared text."}


# --------------------------------------------------------------------------- #
# The JSON Schema subset checker
# --------------------------------------------------------------------------- #


def test_the_checker_refuses_unsupported_keywords() -> None:
    assert schema_subset.check_schema({"type": "object", "$ref": "#/x"}) == [
        "$: unsupported keyword '$ref'"]
    assert schema_subset.check_schema({"type": "decimal"})
    assert schema_subset.check_schema({"pattern": "("})
    assert schema_subset.check_schema({"anyOf": []})


@pytest.mark.parametrize(
    ("schema", "good", "bad"),
    [
        ({"type": "integer", "minimum": 1}, 3, 0),
        ({"type": "integer"}, 2.0, True),
        ({"type": "number", "exclusiveMinimum": 0}, 0.5, 0),
        ({"type": "string", "pattern": "^a+$", "maxLength": 3}, "aa", "aaaa"),
        ({"enum": ["x", None]}, None, "y"),
        ({"const": "ets"}, "ets", "arima"),
        ({"type": "array", "items": {"type": "string"}, "minItems": 1}, ["a"], []),
        ({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"],
          "additionalProperties": False}, {"a": 1}, {"a": 1, "b": 2}),
        ({"type": "object", "additionalProperties": {"type": "array"}, "minProperties": 1},
         {"C": [1]}, {}),
        ({"anyOf": [{"type": "number"}, {"type": "null"}]}, None, "x"),
        ({"type": "number"}, 1.5, float("nan")),
    ],
)
def test_the_checker_validates_instances(schema, good, bad) -> None:  # noqa: ANN001
    assert schema_subset.check_schema(schema) == []
    assert schema_subset.validate_instance(schema, good) == []
    assert schema_subset.validate_instance(schema, bad)


def test_plan_schema_is_in_the_subset() -> None:
    from aidatasetkit.orchestration import plan_json_schema

    assert schema_subset.check_schema(plan_json_schema()) == []


def test_root_exports_resolve_lazily() -> None:
    import aidatasetkit.orchestration as orchestration

    for name in ("Plan", "PlanStep", "Approval", "RunReport", "approve", "build_plan",
                 "execute", "validate_plan"):
        assert getattr(aidatasetkit, name) is getattr(orchestration, name)
        assert name in aidatasetkit.__all__
    assert aidatasetkit.list_capabilities is caps.list_capabilities
    assert aidatasetkit.Capability is caps.Capability
