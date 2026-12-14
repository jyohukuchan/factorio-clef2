from __future__ import annotations

import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve()
for _parent in _HERE.parents:
    if (_parent / "factorio_clef2" / "__init__.py").is_file():
        if str(_parent) not in sys.path:
            sys.path.insert(0, str(_parent))
        break


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.name.startswith("test_e2e_"):
        from factorio_clef2.env import resolve_factorio_bin

        factorio_bin = resolve_factorio_bin()
        if not factorio_bin.is_file():
            pytest.skip(
                f"Factorio headless binary not found at {factorio_bin}; "
                "set FACTORIO_BIN or install `factorio` on PATH to run E2E tests."
            )
