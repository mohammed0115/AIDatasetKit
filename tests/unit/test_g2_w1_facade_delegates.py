"""Gen II facade methods are thin delegates and nothing more (GEN2_ARCHITECTURE §10).

Each new method's body must be: a docstring, one ``from aidatasetkit.<engine>
import <name>``, and ``return <name>(...)`` forwarding every parameter under
its own name. Any other statement -- a branch, a default computed here, a
state read -- is logic in the facade and fails this test.

One exception, by decision (D-141, Gate 8 W12): a column declared on the
session with ``available_after_outcome`` must be left out of every fit, so
the fitting delegates forward that one keyword as
``self._declared(available_after_outcome, <frame>)``. It is the only session
read allowed, and it is spelled exactly; nothing else may be computed here.
"""

from __future__ import annotations

import ast
import inspect
import textwrap

import pytest

from aidatasetkit.facade import AIDataFacade

#: Delegates that forward the session's post-outcome declaration (D-141).
SESSION_DECLARATION = {
    "cross_validate": "frame",
    "tune": "frame",
    "nested_cross_validate": "frame",
    "select_then_evaluate": "dev_frame",
    "permutation_importance": "result",
}


def _is_session_declaration(method: str, keyword: ast.keyword) -> bool:
    """``available_after_outcome=self._declared(available_after_outcome, <frame>)``."""
    if method not in SESSION_DECLARATION or keyword.arg != "available_after_outcome":
        return False
    frame = SESSION_DECLARATION[method]
    expected = f"self._declared(available_after_outcome, {frame})"
    return ast.unparse(keyword.value) == expected


#: facade method -> engine module it must delegate to.
GEN2_DELEGATES = {
    "cross_validate": "aidatasetkit.validation",
    "recommend_validation": "aidatasetkit.validation",
    # Gen II W2 (optimisation engine).
    "tune": "aidatasetkit.optimization",
    "nested_cross_validate": "aidatasetkit.optimization",
    "select_then_evaluate": "aidatasetkit.optimization",
    # Gen II W3 (explainability and diagnostics).
    "permutation_importance": "aidatasetkit.explain",
    "partial_dependence": "aidatasetkit.explain",
    "native_importance": "aidatasetkit.explain",
    "shap_values": "aidatasetkit.explain",
    "explanation_stability": "aidatasetkit.explain",
    "calibration_report": "aidatasetkit.diagnostics",
    "calibrate_probabilities": "aidatasetkit.diagnostics",
    "select_threshold": "aidatasetkit.diagnostics",
    "apply_threshold": "aidatasetkit.diagnostics",
    "evaluate_subgroups": "aidatasetkit.diagnostics",
    # Gen II W4 (model lifecycle).
    "save_model": "aidatasetkit.lifecycle",
    "load_model": "aidatasetkit.lifecycle",
    "predict_batch": "aidatasetkit.lifecycle",
    "model_card": "aidatasetkit.lifecycle",
    # Gen II W5 (monitoring and governance).
    "detect_drift": "aidatasetkit.monitoring",
    "prediction_drift": "aidatasetkit.monitoring",
    "check_performance": "aidatasetkit.monitoring",
    "fairness_report": "aidatasetkit.governance",
    "data_card": "aidatasetkit.governance",
    # Gen II W6 (forecasting).
    "fit_forecast": "aidatasetkit.forecasting",
    "rolling_backtest": "aidatasetkit.forecasting",
}


def _body(method: str) -> list[ast.stmt]:
    source = textwrap.dedent(inspect.getsource(getattr(AIDataFacade, method)))
    function = ast.parse(source).body[0]
    assert isinstance(function, ast.FunctionDef)
    return function.body


@pytest.mark.parametrize("method", sorted(GEN2_DELEGATES))
def test_the_method_only_imports_and_forwards(method: str) -> None:
    body = _body(method)
    assert len(body) == 3, ast.dump(ast.Module(body=body, type_ignores=[]))
    docstring, imported, returned = body
    assert isinstance(docstring, ast.Expr) and isinstance(docstring.value, ast.Constant)
    assert isinstance(imported, ast.ImportFrom)
    assert imported.module == GEN2_DELEGATES[method]
    assert [alias.name for alias in imported.names] == [method]
    assert isinstance(returned, ast.Return) and isinstance(returned.value, ast.Call)
    call = returned.value
    assert isinstance(call.func, ast.Name) and call.func.id == method

    parameters = [
        p for p in inspect.signature(getattr(AIDataFacade, method)).parameters.values()
        if p.name != "self"
    ]
    positional = [p.name for p in parameters if p.kind is p.POSITIONAL_OR_KEYWORD]
    keyword = [p.name for p in parameters if p.kind is p.KEYWORD_ONLY]
    assert [a.id for a in call.args if isinstance(a, ast.Name)] == positional
    assert len(call.args) == len(positional)
    forwarded = {
        k.arg: k.value.id for k in call.keywords if isinstance(k.value, ast.Name)
    }
    forwarded.update(
        {k.arg: k.arg for k in call.keywords if _is_session_declaration(method, k) and k.arg}
    )
    assert forwarded == {name: name for name in keyword}
    assert len(call.keywords) == len(keyword)


@pytest.mark.parametrize("method", sorted(GEN2_DELEGATES))
def test_the_method_reads_no_session_state(method: str) -> None:
    source = textwrap.dedent(inspect.getsource(getattr(AIDataFacade, method)))
    attributes = [
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name) and node.value.id == "self"
    ]
    allowed = ["_declared"] if method in SESSION_DECLARATION else []
    assert [a.attr for a in attributes] == allowed
