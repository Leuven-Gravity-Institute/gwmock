"""Interrupt a real ``gwmock simulate`` once its first batch is in the checkpoint."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

#: The command line, with an interrupt right after the first checkpoint is written. The process sends it to
#: itself: an interrupt from outside can arrive after a short run has finished and removed its checkpoint.
_SIMULATE_AND_INTERRUPT = """
import os, signal
from gwmock.cli.main import app
from gwmock.cli.utils.checkpoint import CheckpointManager

save_checkpoint = CheckpointManager.save_checkpoint

def save_and_interrupt(self, *args, **kwargs):
    save_checkpoint(self, *args, **kwargs)
    os.kill(os.getpid(), signal.SIGINT)

CheckpointManager.save_checkpoint = save_and_interrupt
app()
"""


def interrupt_after_the_first_batch(directory: Path, config: str) -> Path:
    """Run ``gwmock simulate`` in a directory and interrupt it with batches left to do.

    Args:
        directory: Working directory of the run, which holds the configuration file.
        config: Name of the configuration file. It has to plan more than one batch.

    Returns:
        The checkpoint that the run leaves behind, with the first batch as the only completed one.
    """
    run = subprocess.run(  # noqa: S603 - this interpreter, a fixed script
        [sys.executable, "-c", _SIMULATE_AND_INTERRUPT, "simulate", config],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    output = run.stdout + run.stderr
    assert run.returncode == 1, f"the interrupted run ended with {run.returncode}, not 1:\n{output}"
    checkpoint = directory / ".gwmock_checkpoints" / "simulation.checkpoint.json"
    assert checkpoint.is_file(), f"the interrupted run left no checkpoint:\n{output}"
    completed = json.loads(checkpoint.read_text())["completed_batch_indices"]
    assert completed == [0], f"the interrupted run completed the batches {completed}, not only the first"
    return checkpoint
