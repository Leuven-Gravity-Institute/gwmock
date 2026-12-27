"""import-linter sees each module of gwmock, and nothing under src takes its place."""

from __future__ import annotations

import os
from pathlib import Path

SRC = Path(__file__).parents[1] / "src"


def _unseen(src: Path) -> list[str]:
    """Return what keeps modules from import-linter: folders without ``__init__.py``, and anything beside gwmock.

    import-linter skips a folder without ``__init__.py`` and all below it, though Python imports from there. The
    commit hook puts ``src`` first on the import path, so a module beside gwmock could replace import-linter itself.
    """
    beside = [path.name for path in src.iterdir() if path.name != "gwmock"]
    folders = [
        Path(folder)
        for folder, _, _ in os.walk(src / "gwmock", followlinks=True)
        if "__pycache__" not in Path(folder).parts
    ]
    hidden = [
        folder.relative_to(src).as_posix()
        for folder in folders
        if any(folder.rglob("*.py")) and not (folder / "__init__.py").is_file()
    ]
    return sorted(beside + hidden)


def test_import_linter_sees_each_module_of_the_package():
    """Each folder of gwmock with Python files has an ``__init__.py``, and src holds nothing else."""
    assert _unseen(SRC) == []


def test_what_import_linter_would_miss_is_found(tmp_path):
    """A folder without ``__init__.py`` is found, also one that only holds packages, and so is a module beside gwmock."""
    for name in (
        "gwmock/__init__.py",
        "gwmock/seen/__init__.py",
        "gwmock/part/module.py",
        "gwmock/seen/nested/module.py",
        "gwmock/outer/inner/__init__.py",
        "gwmock/data_files/table.txt",
        "importlinter/__init__.py",
        "sitecustomize.py",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()

    assert _unseen(tmp_path) == [
        "gwmock/outer",
        "gwmock/part",
        "gwmock/seen/nested",
        "importlinter",
        "sitecustomize.py",
    ]
