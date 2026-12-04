"""``python -m aidatasetkit.cli``: the same entry point as the console script."""

from __future__ import annotations

import sys

from aidatasetkit.cli import main

if __name__ == "__main__":  # pragma: no cover - exercised through a subprocess
    sys.exit(main())
