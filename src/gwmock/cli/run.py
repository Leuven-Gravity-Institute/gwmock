# ruff: noqa PLC0415

"""Run a whole data challenge from one configuration: sample, generate, merge and seal."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer


def run_command(
    config: Annotated[Path, typer.Argument(help="Configuration file with 'networks'.", exists=True, dir_okay=False)],
    local: Annotated[
        bool, typer.Option("--local", help="Run every stage here, one after another, also when there is a 'batch'.")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Write the jobs and show their order without running or submitting any.")
    ] = False,
    task: Annotated[
        str | None,
        typer.Option(
            "--task",
            metavar="NAME",
            help="Run one task here, as a submitted job does: 'sample', 'generate:STREAM[:K/N]', "
            "'merge:NETWORK[:K/N]' or 'seal'.",
        ),
    ] = None,
    submitted: Annotated[bool, typer.Option("--submitted", hidden=True)] = False,
) -> None:
    """Run a whole data challenge from one configuration file.

    The stages are: draw the events of every source, generate every stream, merge the streams of each network,
    and, when the file has a 'seal' section, seal the merged strain for a blind release. With a 'batch' section
    they are submitted to Slurm or HTCondor as jobs that wait for one another; without one they run here.

    Give the same command again to go on after a failure: only what has not finished is run.

    Args:
        config: The configuration file.
        local: Run the stages on this machine whatever the 'batch' section says.
        dry_run: Write and show the jobs only.
        task: The one task to run.
        submitted: Whether a submitted job runs the task, as the written scripts say.
    """
    from gwmock.cli.pipeline import Pipeline, PipelineError

    if task is not None and (local or dry_run):
        raise typer.BadParameter("--task runs one task here; it does not go with --local or --dry-run.")
    try:
        pipeline = Pipeline(config)
        if task is not None:
            (pipeline.run_task if submitted else pipeline.run_by_hand)(task)
        elif dry_run:
            pipeline.show(local=local)
        elif local or pipeline.scheduler is None:
            pipeline.run_here()
        else:
            pipeline.submit()
    except (PipelineError, ValueError, OSError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
