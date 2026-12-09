"""Static offline / unsafe-deserialization contract helpers (G10-18/28/29).

:func:`scan_package_for_forbidden_patterns` is a **regression tripwire**, not a
proof. It parses every module with :mod:`ast` and flags:

* imports of deserialisation, network, LLM-client and unsafe-XML modules
  (:data:`FORBIDDEN_IMPORT_MODULES`), whichever name they are bound to;
* calls that deserialise, evaluate code or run a shell
  (:data:`FORBIDDEN_CALL_NAMES`), resolved through ``import ... as`` and
  ``from ... import ... as`` aliases, so ``from pickle import loads as L; L(b)``
  and ``pd.read_pickle`` are both seen;
* ``numpy.load(..., allow_pickle=<anything but False>)`` and any call with a
  ``shell=<anything but False>`` keyword;
* ``torch.load`` unless it is spelled with the literal ``weights_only=True``
  (PyTorch's restricted unpickler: tensors and plain containers only). The deep
  package reads its own training checkpoints that way (Gen II W7, D-105);
  ``torch.load`` without it, or with any other value, is still flagged;
* ``getattr(builtins, ...)`` / ``getattr(__builtins__, ...)`` and
  ``importlib.import_module`` / ``__import__`` whose name is a forbidden module,
  including names built from string constants (``"pick" + "le"``).

What it cannot see (SEC-014 residual): code built at run time from data
(``import_module(name_from_config)``), attribute access through objects whose
type it does not know (``obj.load(...)``), and anything outside the scanned
tree. A clean scan therefore means "none of the listed patterns is spelled in
the source", nothing stronger.
"""

from __future__ import annotations

import ast
from pathlib import Path

__all__ = [
    "FORBIDDEN_IMPORT_MODULES",
    "FORBIDDEN_CALL_NAMES",
    "scan_package_for_forbidden_patterns",
    "assert_offline_and_safe_deserialization",
]

#: Modules whose import is refused anywhere in the package. A submodule of one
#: of these (``urllib.request``, ``xml.dom.minidom``) matches its listed parent
#: only where the parent itself is listed (``xml`` is not: ``xml.etree`` is fine).
FORBIDDEN_IMPORT_MODULES: frozenset[str] = frozenset(
    {
        # deserialisation of arbitrary objects
        "pickle",
        "cPickle",
        "_pickle",
        "shelve",
        "marshal",
        "dill",
        "cloudpickle",
        "joblib",
        # network
        "urllib",
        "urllib3",
        "requests",
        "httpx",
        "aiohttp",
        "socket",
        "httplib",
        "http.client",
        "ftplib",
        "smtplib",
        "telnetlib",
        "xmlrpc",
        # LLM / telemetry clients
        "openai",
        "anthropic",
        "google.generativeai",
        # XML parsers that expand entities by default
        "xml.dom.minidom",
        "xml.dom.pulldom",
        "xml.dom.expatbuilder",
        "xml.sax",
    }
)

#: Fully qualified callables that deserialise, evaluate code, or run a shell.
FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "builtins.eval",
        "builtins.exec",
        "builtins.compile",
        "builtins.__import__",
        "pickle.load",
        "pickle.loads",
        "pickle.Unpickler",
        "_pickle.load",
        "_pickle.loads",
        "marshal.load",
        "marshal.loads",
        "shelve.open",
        "dill.load",
        "dill.loads",
        "cloudpickle.load",
        "cloudpickle.loads",
        "joblib.load",
        "torch.load",
        "yaml.load",
        "yaml.unsafe_load",
        "yaml.full_load",
        "yaml.load_all",
        "yaml.unsafe_load_all",
        "yaml.full_load_all",
        "pandas.read_pickle",
        "os.system",
        "os.popen",
    }
)

#: Attribute names flagged on any receiver: no safe use exists in this package.
_FORBIDDEN_ATTRIBUTE_CALLS = frozenset({"read_pickle"})

#: ``os.exec*`` / ``os.spawn*`` replace or spawn processes from a command.
_FORBIDDEN_OS_PREFIXES = ("os.exec", "os.spawn")

_BUILTINS_NAMES = frozenset({"builtins", "__builtins__"})


def scan_package_for_forbidden_patterns(package_root: Path) -> list[str]:
    """Return human-readable violations found under ``package_root``."""
    violations: list[str] = []
    for path in sorted(package_root.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as error:
            violations.append(f"{path}: syntax error ({error})")
            continue
        violations.extend(_scan_tree(tree, path.as_posix()))
    return violations


def assert_offline_and_safe_deserialization(package_root: Path) -> None:
    """Raise ``AssertionError`` when forbidden patterns are present."""
    hits = scan_package_for_forbidden_patterns(package_root)
    if hits:
        joined = "\n".join(hits[:20])
        raise AssertionError(
            "Library offline/deserialization contract violated:\n" + joined
        )


def _scan_tree(tree: ast.AST, relative: str) -> list[str]:
    aliases = _import_aliases(tree)
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _forbidden_module(alias.name):
                    found.append(f"{relative}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if _forbidden_module(module):
                found.append(f"{relative}: from {module} import ...")
            else:
                for alias in node.names:
                    if module and _forbidden_module(f"{module}.{alias.name}"):
                        found.append(f"{relative}: from {module} import {alias.name}")
        elif isinstance(node, ast.Call):
            reason = _call_violation(node, aliases)
            if reason:
                found.append(f"{relative}: {reason}")
    return found


def _forbidden_module(name: str) -> bool:
    parts = name.split(".")
    return any(".".join(parts[:i]) in FORBIDDEN_IMPORT_MODULES for i in range(1, len(parts) + 1))


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    """Local name -> fully qualified name, for every import in the module."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    root = alias.name.split(".")[0]
                    aliases[root] = root
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def _call_violation(node: ast.Call, aliases: dict[str, str]) -> str | None:
    name = _resolve(_call_name(node.func), aliases)
    if name == "torch.load" and _weights_only(node):
        return None
    if name in FORBIDDEN_CALL_NAMES:
        return f"call {name}()"
    if name.startswith(_FORBIDDEN_OS_PREFIXES):
        return f"call {name}()"
    if isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_ATTRIBUTE_CALLS:
        return f"call {name or node.func.attr}()"
    for keyword in node.keywords:
        if keyword.arg == "shell" and not _is_false(keyword.value):
            return f"call {name or '<call>'}(shell=...)"
        if (
            keyword.arg == "allow_pickle"
            and name in {"numpy.load", "np.load"}
            and not _is_false(keyword.value)
        ):
            return f"call {name}(allow_pickle=...)"
    if name in {"getattr", "builtins.getattr"} and node.args:
        target = _resolve(_call_name(node.args[0]), aliases)
        if target in _BUILTINS_NAMES:
            return "call getattr(builtins, ...)"
    if name in {"importlib.import_module", "__import__"} and node.args:
        module = _constant_string(node.args[0])
        if module is not None and _forbidden_module(module):
            return f"call {name}({module!r})"
    return None


def _resolve(name: str, aliases: dict[str, str]) -> str:
    """Replace the first component of a dotted name by what it was imported as."""
    if not name:
        return name
    head, _, rest = name.partition(".")
    resolved = aliases.get(head, head)
    if resolved == "pd" or resolved == "np":  # unimported conventional aliases
        resolved = {"pd": "pandas", "np": "numpy"}[resolved]
    return f"{resolved}.{rest}" if rest else resolved


def _constant_string(node: ast.AST) -> str | None:
    """The value of a string constant, or of a ``+`` of string constants."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _constant_string(node.left), _constant_string(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _weights_only(node: ast.Call) -> bool:
    """Whether a call passes the literal keyword ``weights_only=True``."""
    return any(
        keyword.arg == "weights_only"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is True
        for keyword in node.keywords
    )


def _is_false(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value in (False, None, 0)


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""
