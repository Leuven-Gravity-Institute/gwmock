"""The list of files that must pass pyright's strict mode, in ``pyproject.toml``."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_each_entry_of_the_strict_list_is_a_file():
    """Pyright ignores an entry that matches nothing, so a renamed file would leave strict mode unnoticed."""
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    strict = settings["tool"]["pyright"]["strict"]

    assert strict
    assert [entry for entry in strict if not (ROOT / entry).is_file()] == []
