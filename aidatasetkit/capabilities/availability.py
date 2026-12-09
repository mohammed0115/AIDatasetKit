"""Which optional extras are installed right now, without importing them (G2-CAP-01).

Each Gen II extra installs one backend package (``pyproject.toml``,
D-093). Whether it is installed is asked of :func:`importlib.util.find_spec`,
which locates a package without executing it, so listing capabilities never
loads Optuna, SHAP, skops, statsmodels or PyTorch.

Answers are not cached: a package installed while a session runs is seen on
the next call (the same reasoning as the model registry's re-probe).
"""

from __future__ import annotations

import importlib.util

__all__ = ["EXTRA_PACKAGES", "extra_installed", "installed_extras"]

#: Extra name -> import names of the packages it installs (all must be found).
EXTRA_PACKAGES: dict[str, tuple[str, ...]] = {
    "optimization": ("optuna",),
    "explain": ("shap",),
    "persistence": ("skops",),
    "forecasting": ("statsmodels",),
    "deep": ("torch",),
}


def _found(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def extra_installed(extra: str | None) -> bool:
    """Whether every package of ``extra`` can be imported (``None`` is always true)."""
    if extra is None:
        return True
    packages = EXTRA_PACKAGES.get(extra)
    if packages is None:
        return False
    return all(_found(package) for package in packages)


def installed_extras() -> dict[str, bool]:
    """``{extra: installed}`` for every extra in :data:`EXTRA_PACKAGES`."""
    return {extra: extra_installed(extra) for extra in sorted(EXTRA_PACKAGES)}
