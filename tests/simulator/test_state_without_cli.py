"""A simulator's state can be saved and loaded by a program that never imports the command line."""

from __future__ import annotations

import subprocess
import sys

PROGRAM = """
import sys
from pathlib import Path

import numpy as np
from astropy.units import Quantity

from gwmock.simulator import Simulator
from gwmock.simulator.state import StateAttribute


class Example(Simulator):
    start_time = StateAttribute()
    tail = StateAttribute()

    def simulate(self):
        return None

    def _save_data(self, data, file_name, **kwargs):
        pass


file = Path(sys.argv[1])
saved, loaded = Example(), Example()
saved.start_time, saved.tail = Quantity(100.0, "s"), np.array([[1.5, 2.5]])
saved.save_state(file)
loaded.load_state(file)
assert loaded.start_time == Quantity(100.0, "s")
assert np.array_equal(loaded.tail, saved.tail)
assert not [name for name in sys.modules if name.startswith("gwmock.cli")]
"""


def test_a_quantity_and_an_array_in_the_state_survive(tmp_path):
    """In a process of its own: another test may have imported ``gwmock.cli``, which registers the types too."""
    result = subprocess.run(  # noqa: S603 -- this interpreter, a fixed program
        [sys.executable, "-c", PROGRAM, str(tmp_path / "state.yaml")], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
