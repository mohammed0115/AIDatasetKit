"""R3-C: the offline / deserialisation tripwire sees aliased and dynamic forms (SEC-014).

Oracle: sixteen fixture modules, each spelling one forbidden pattern (the
independent audit's t11 set), and the real package, which must scan clean.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aidatasetkit.security import scan_package_for_forbidden_patterns

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "aidatasetkit"

FIXTURES = {
    "read_pickle": 'import pandas as pd\npd.read_pickle("x")\n',
    "np_load": 'import numpy as np\nnp.load("x", allow_pickle=True)\n',
    "getattr_eval": 'import builtins\ngetattr(builtins,"ev"+"al")("1")\n',
    "importlib_pickle": 'import importlib\nimportlib.import_module("pick"+"le")\n',
    "compile": 'compile("1","f","eval")\n',
    "shell_true": 'import subprocess\nsubprocess.run("ls", shell=True)\n',
    "minidom": "import xml.dom.minidom\n",
    "joblib": 'import joblib\njoblib.load("m")\n',
    "torch_load": 'import torch\ntorch.load("m")\n',
    "torch_load_not_weights_only": 'import torch\ntorch.load("m", weights_only=False)\n',
    "torch_load_weights_only_variable": 'import torch\ntorch.load("m", weights_only=flag)\n',
    "marshal": 'import marshal\nmarshal.loads(b"")\n',
    "dill": "import dill\n",
    "os_system": 'import os\nos.system("ls")\n',
    "from_pickle_alias": 'from pickle import loads as L\nL(b"")\n',
    "builtins_exec": 'import builtins\nbuiltins.exec("1")\n',
    "yaml_load": 'import yaml\nyaml.load("a")\n',
    "eval_plain": 'eval("1")\n',
}

CLEAN = {
    "re_compile": 'import re\nre.compile("a")\n',
    "np_load_default": 'import numpy as np\nnp.load("x")\nnp.load("x", allow_pickle=False)\n',
    "subprocess_list": 'import subprocess\nsubprocess.run(["ls"], shell=False)\n',
    "import_module_dynamic": "from importlib import import_module\nimport_module(name)\n",
    "etree": "import xml.etree.ElementTree as ET\n",
    "yaml_safe": 'import yaml\nyaml.safe_load("a")\n',
    # Gen II W7: PyTorch's restricted unpickler, spelled literally.
    "torch_load_weights_only": 'import torch\ntorch.load("m", weights_only=True)\n',
}


def _flagged(tmp_path: Path, sources: dict[str, str]) -> set[str]:
    for name, source in sources.items():
        (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
    hits = scan_package_for_forbidden_patterns(tmp_path)
    # "<path>: <reason>"; split on ": " so a Windows drive ("C:\\...") survives.
    return {Path(hit.split(": ", 1)[0]).stem for hit in hits}


def test_every_audit_fixture_is_flagged(tmp_path: Path) -> None:
    flagged = _flagged(tmp_path, FIXTURES)
    assert flagged == set(FIXTURES), sorted(set(FIXTURES) - flagged)


@pytest.mark.parametrize("name", sorted(CLEAN))
def test_safe_spellings_are_not_flagged(tmp_path: Path, name: str) -> None:
    assert _flagged(tmp_path, {name: CLEAN[name]}) == set()


def test_the_package_still_scans_clean() -> None:
    assert scan_package_for_forbidden_patterns(PACKAGE_ROOT) == []
