"""Pytest path configuration for platos-core tests.

Adds the package ``src/`` directory and the ``experiments/`` directory to
``sys.path`` so ``pytest`` runs cleanly from the repository root without manual
``PYTHONPATH`` overrides.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
_EXP_DIR = str(_REPO_ROOT / "experiments")

for _path in (_SRC_DIR, _EXP_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)
