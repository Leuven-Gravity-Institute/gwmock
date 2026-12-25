# ruff: noqa PLC0415

"""
Command-line tool for creating and submitting batch jobs (Slurm, HTCondor) for gwmock simulations.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, get_args

import typer

if TYPE_CHECKING:
    from gwmock.cli.utils.config import BatchConfig, Config

SchedulerType = Literal["slurm", "htcondor"]

#: Schedulers this command can generate submit files for (derived from
#: ``SchedulerType`` so there is a single source of truth).
VALID_SCHEDULERS: tuple[str, ...] = get_args(SchedulerType)

#: Command used to submit a generated file to each scheduler.
_SUBMIT_COMMANDS: dict[str, str] = {"slurm": "sbatch", "htcondor": "condor_submit"}

# pylint: disable=no-member


def _default_resources(scheduler: str) -> dict[str, object]:
    """Return the default resource request block for a scheduler.

    The keys are scheduler-native so they can be emitted verbatim: Slurm uses
    ``sbatch`` long options, HTCondor uses ``request_*`` submit commands.
    """
    if scheduler == "htcondor":
        return {"request_cpus": 1, "request_memory": "16GB", "request_disk": "4GB"}
    return {"nodes": 1, "ntasks-per-node": 1, "cpus-per-task": 1, "mem": "16GB"}


def _simulate_command(config_path: Path, stream: str | None, parts: int | None, part_index: str) -> str:
    """The command a job runs; *part_index* is the shell expression for the array task's part."""
    command = f"gwmock simulate {shlex.quote(str(config_path.resolve()))}"
    if stream is not None:
        command += f" --stream {shlex.quote(stream)}"
    if parts is not None:
        command += f' --part "{part_index}/{parts}"'
    return command


def _slurm_submit_content(
    *,
    job_name: str,
    out_dir: Path,
    err_dir: Path,
    resources: dict,
    submit_options: dict | None,
    extra_lines: list[str] | None,
    config_path: Path,
    stream: str | None = None,
    parts: int | None = None,
    max_running: int | None = None,
) -> str:
    """Build the contents of a Slurm ``sbatch`` submit script, a job array when there are parts."""
    log_name = job_name if parts is None else f"{job_name}-%a"
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        # Slurm splits these lines at spaces as a shell would, unless they are quoted.
        f"#SBATCH --output={shlex.quote(f'{out_dir}/{log_name}.output')}",
        f"#SBATCH --error={shlex.quote(f'{err_dir}/{log_name}.error')}",
        # An array given in the `batch` section replaces this one, to limit how many tasks run at once, say.
        *(
            []
            if parts is None or "array" in {**resources, **(submit_options or {})}
            else [f"#SBATCH --array=1-{parts}{f'%{max_running}' if max_running else ''}"]
        ),
        "",
    ]
    for key, val in resources.items():
        lines.append(f"#SBATCH --{key}={val}")
    if submit_options:
        for key, val in submit_options.items():
            lines.append(f"#SBATCH --{key}={val}")
    lines.append("")
    if extra_lines:
        lines.extend(extra_lines)
        lines.append("")
    lines.append(_simulate_command(config_path, stream, parts, "${SLURM_ARRAY_TASK_ID}"))
    return "\n".join(lines) + "\n"


def _htcondor_wrapper_content(
    *, extra_lines: list[str] | None, config_path: Path, stream: str | None = None, parts: int | None = None
) -> str:
    """Build the executable wrapper HTCondor runs on the execute node.

    HTCondor submit files cannot carry shell setup, so environment preparation
    (module loads, ``conda activate``) and the simulation command live in this
    wrapper, mirroring where ``extra_lines`` sit in the Slurm script. With parts, its argument is
    the process number, which HTCondor counts from 0.
    """
    lines = ["#!/bin/bash"]
    if parts is not None:
        lines.append("part=$(($1 + 1))")  # before the extra lines, which may change the arguments
    if extra_lines:
        lines.extend(extra_lines)
    lines.append(_simulate_command(config_path, stream, parts, "${part}"))
    return "\n".join(lines) + "\n"


def _htcondor_submit_content(
    *,
    job_name: str,
    wrapper_path: Path,
    out_dir: Path,
    err_dir: Path,
    log_dir: Path,
    resources: dict,
    submit_options: dict | None,
    parts: int | None = None,
    max_running: int | None = None,
) -> str:
    """Build the contents of an HTCondor submit description file, one process per part when there are parts."""
    log_name = job_name if parts is None else f"{job_name}-$(Process)"
    # Paths are not quoted: HTCondor takes the rest of the line as the value, spaces included, and would take
    # quotes as part of the path.
    lines = [
        "universe = vanilla",
        f"executable = {wrapper_path}",
        *([] if parts is None else ["arguments = $(Process)"]),
        f"output = {out_dir}/{log_name}.output",
        f"error = {err_dir}/{log_name}.error",
        f"log = {log_dir}/{job_name}.log",
    ]
    for key, val in resources.items():
        lines.append(f"{key} = {val}")
    if submit_options:
        for key, val in submit_options.items():
            lines.append(f"{key} = {val}")
    if parts is not None and max_running is not None:
        lines.append(f"max_materialize = {max_running}")  # as many as are in the queue at once, waiting or running
    lines.append("queue" if parts is None else f"queue {parts}")
    return "\n".join(lines) + "\n"


def _batch_command_impl(
    config: Path | None,
    get: Path | None,
    scheduler: SchedulerType,
    job_name: str,
    account: str | None,
    cluster: str | None,
    time: str | None,
    extra_lines: list[str] | None,
    submit: bool,
    output: Path,
    overwrite: bool,
) -> None:
    """Internal implementation of the batch command."""

    import logging

    from gwmock.cli.utils.config import (
        get_examples_dir,
        load_config,
        save_config,
    )

    def copy_and_update_config_file(
        src_path: Path,
        dst_path: Path,
        scheduler: SchedulerType,
        job_name: str,
        account: str | None,
        cluster: str | None,
        time: str | None,
        extra_lines: list[str] | None,
        overwrite: bool,
    ) -> None:
        """Copy a configuration file from src_path to dst_path,
        adding the batch section with default resources and chosen scheduler.

        Args:
            src_path: Source file path.
            dst_path: Destination file path.
            scheduler: Name of the scheduler (`slurm` or `htcondor`).
            job_name: Name of the job.
            account: Cluster account to charge.
            cluster: Cluster or partition to run on.
            time: Wall time limit for the job (e.g. "04:00:00" or "2-12:30:00").
            extra_lines: One or more custom shell lines to insert into the submit script before the simulation command.
            overwrite: Whether to overwrite existing files.
        """
        from gwmock.cli.utils.config import Config  # pylint: disable=import-outside-toplevel

        # Load the configuration file
        config = load_config(src_path)

        # Convert to dict
        config_dict = config.model_dump(by_alias=True, exclude_none=True)

        # Add/override the batch section with default resources and chosen scheduler.
        # Resource keys are scheduler-native (sbatch options vs HTCondor request_* commands).
        batch_section = {
            "scheduler": scheduler,
            "job-name": job_name,
            "resources": _default_resources(scheduler),
        }

        submit_options = {}
        if account:
            submit_options["account"] = account
        if cluster:
            submit_options["cluster"] = cluster
        if time:
            submit_options["time"] = time

        if submit_options:
            batch_section["submit"] = submit_options

        if extra_lines:
            batch_section["extra_lines"] = extra_lines

        config_dict["batch"] = batch_section
        updated_config = Config(**config_dict)

        # Create parent directories if they don't exist
        dst_path.resolve().parent.mkdir(parents=True, exist_ok=True)

        # Save the configuration file to the destination
        try:
            save_config(file_name=dst_path, config=updated_config, overwrite=overwrite, backup=False)
        except FileExistsError as e:
            raise FileExistsError(f"File already exists: {dst_path}. Use --overwrite to overwrite.") from e

    logger = logging.getLogger("gwmock")

    examples_dir = get_examples_dir()

    # Get option
    if get is not None:
        src_path = examples_dir / get / "config.yaml"
        if not src_path.exists():
            logger.error("Example configuration '%s' does not exist in examples directory.", get)
            raise typer.Exit(1)
        if output.is_dir():
            dst_path = output / "config.yaml"
        else:
            dst_path = output
        copy_and_update_config_file(
            src_path=src_path,
            dst_path=dst_path,
            scheduler=scheduler,
            job_name=job_name,
            account=account,
            cluster=cluster,
            time=time,
            extra_lines=extra_lines,
            overwrite=overwrite,
        )
        logger.info("Copied and prepared batch-ready config from example '%s' to %s", get, dst_path)
        logger.info("Scheduler set to: %s", scheduler)
        return

    # Regular case: use provided config.yaml to generate submit file.
    # batch_command guarantees config is provided when --get is not used.
    assert config is not None  # noqa: S101
    if not config.exists():
        logger.error("Configuration file not found: %s", config)
        raise typer.Exit(1)

    import yaml

    from gwmock.cli.utils.streams import load_streams, refuse_running_limits_without_effect

    streams = load_streams(config)
    configs: dict[str | None, Config] = {None: load_config(config)} if streams is None else dict(streams)
    without_batch = [stream for stream, stream_config in configs.items() if not stream_config.batch]
    if without_batch:
        logger.error("Configuration file is missing a 'batch' section required for batch submission.")
        if streams is None:
            logger.error("Use 'gwmock batch --get <example>' to create a batch-ready config first.")
        else:
            logger.error(
                "Add one at the top level, for every stream, or to the stream(s) %s.",
                ", ".join(map(str, without_batch)),
            )
        raise typer.Exit(1)

    refuse_running_limits_without_effect(yaml.safe_load(config.read_text(encoding="utf-8")), configs)
    jobs = [_plan_job(config, stream, stream_config) for stream, stream_config in configs.items()]
    # Every file is checked before any is written, so a refusal leaves no half-written set behind.
    planned: dict[Path, _Job] = {}
    for job in jobs:
        for file in (*job.files, *job.logs):
            path = file.resolve()  # a file already there may be a link to another
            other = planned.get(path)
            if other is job:
                raise ValueError(f"The job {job.name} would write two of its files to {path}. Remove the link {file}.")
            if other is not None:
                raise ValueError(
                    f"Streams {other.stream} and {job.stream} would both write {file}: the names of their jobs, the "
                    "job-name with the stream's name and an array task's number added, give the same file. Change the "
                    "job-name of one of them."
                )
            planned[path] = job
        for file in job.files:
            if file.exists() and not overwrite:
                kind = "Submit file" if file == job.submit_file else "Wrapper script"
                raise FileExistsError(f"{kind} already exists: {file}. Use --overwrite to overwrite.")
    for job in jobs:
        job.write()
        logger.info("Generated %s submit file: %s", job.scheduler.upper(), job.submit_file)
        logger.info("\tscheduler: %s", job.scheduler)
        logger.info("\tjob-name: %s", job.name)
        for key, val in {**(job.batch.submit or {}), **job.batch.resources}.items():
            logger.info("\t%s: %s", key, val)
        for line in job.batch.extra_lines or []:
            logger.info("\textra-line: %s", line)
        if job.parts is not None:
            logger.info(
                "\t%d array tasks, one per part. Once all are done, add them up with: gwmock merge --parts %s",
                job.parts,
                job.metadata_directory,
            )

    if not submit:
        logger.info("Job prepared. Use --submit to send it to the cluster.")
        return
    for index, job in enumerate(jobs):
        try:
            _submit(job)
        except typer.Exit:
            if index:
                logger.error("Already submitted: %s.", ", ".join(done.name for done in jobs[:index]))
            if jobs[index + 1 :]:
                logger.error("Not submitted: %s.", ", ".join(str(left.submit_file) for left in jobs[index + 1 :]))
            raise


@dataclass(frozen=True)
class _Job:
    """One submission: a whole configuration, one stream of it, or the array of one stream's parts."""

    name: str
    scheduler: str
    batch: BatchConfig
    config_path: Path
    job_dir: Path
    metadata_directory: Path
    stream: str | None
    parts: int | None

    @property
    def max_running(self) -> int | None:
        return None if self.batch.chunks is None else self.batch.chunks.max_running

    @property
    def submit_file(self) -> Path:
        return self.job_dir / "submit" / f"{self.name}.{'submit' if self.scheduler == 'slurm' else 'sub'}"

    @property
    def wrapper_file(self) -> Path | None:
        """The executable HTCondor runs: its submit file cannot carry shell setup or the command."""
        return self.job_dir / "submit" / f"{self.name}.sh" if self.scheduler == "htcondor" else None

    @property
    def files(self) -> list[Path]:
        return [file for file in (self.submit_file, self.wrapper_file) if file is not None]

    @property
    def logs(self) -> list[Path]:
        """Every file the scheduler writes for the job: what each array task prints, its errors, and HTCondor's log."""
        if self.parts is None:
            names = [self.name]
        else:
            first = 1 if self.scheduler == "slurm" else 0  # HTCondor counts processes from 0
            names = [f"{self.name}-{task}" for task in range(first, first + self.parts)]
        logs = [self.job_dir / kind / f"{name}.{kind}" for name in names for kind in ("output", "error")]
        if self.scheduler == "htcondor":
            logs.append(self.job_dir / "log" / f"{self.name}.log")
        return logs

    def write(self) -> None:
        """Write the job's files, creating the directories its logs go to."""
        out_dir, err_dir, log_dir = (self.job_dir / name for name in ("output", "error", "log"))
        for directory in (out_dir, err_dir, self.submit_file.parent):
            directory.mkdir(parents=True, exist_ok=True)
        if self.wrapper_file is None:
            self.submit_file.write_text(
                _slurm_submit_content(
                    job_name=self.name,
                    out_dir=out_dir,
                    err_dir=err_dir,
                    resources=self.batch.resources,
                    submit_options=self.batch.submit,
                    extra_lines=self.batch.extra_lines,
                    config_path=self.config_path,
                    stream=self.stream,
                    parts=self.parts,
                    max_running=self.max_running,
                )
            )
            return
        log_dir.mkdir(parents=True, exist_ok=True)
        self.wrapper_file.write_text(
            _htcondor_wrapper_content(
                extra_lines=self.batch.extra_lines,
                config_path=self.config_path,
                stream=self.stream,
                parts=self.parts,
            )
        )
        self.wrapper_file.chmod(0o755)
        self.submit_file.write_text(
            _htcondor_submit_content(
                job_name=self.name,
                wrapper_path=self.wrapper_file,
                out_dir=out_dir,
                err_dir=err_dir,
                log_dir=log_dir,
                resources=self.batch.resources,
                submit_options=self.batch.submit,
                parts=self.parts,
                max_running=self.max_running,
            )
        )


def _plan_job(config_path: Path, stream: str | None, config: Config) -> _Job:
    """Work out the job of one configuration, or of one stream of a multi-stream one.

    ``batch.chunks`` splits a signal stream into that many parts, unless its ``parallel`` is false. A stream
    that generates noise, or a stochastic background, always runs as one job, whatever a shared ``batch``
    section says: neither has events to share out.
    """
    import logging

    from gwmock.cli.utils.config import PopulationPart
    from gwmock.cli.utils.parts import config_for_part

    logger = logging.getLogger("gwmock")
    batch = config.batch
    assert batch is not None  # noqa: S101 - the caller refuses a configuration without one
    if batch.scheduler not in VALID_SCHEDULERS:
        logger.error(
            "Invalid or missing scheduler in 'batch.scheduler'. Must be one of: %s.", ", ".join(VALID_SCHEDULERS)
        )
        raise typer.Exit(1)
    if "/" in batch.job_name:
        raise ValueError(
            f"batch.job-name is {batch.job_name!r}: it names the job's files, so it cannot hold a path. Set "
            "globals.working-directory to choose where they are written."
        )
    name = batch.job_name if stream is None else f"{batch.job_name}-{stream}"
    chunks = batch.chunks
    parts = chunks.n_chunks if chunks is not None and chunks.enabled and chunks.parallel else None
    orchestration = config.orchestration
    if parts is not None and (orchestration.noise is not None or orchestration.population is None):
        logger.warning(
            "%s is written as one job: only a stream of signals from a population of events can be split.", name
        )
        parts = None
    if parts is not None:
        config_for_part(config, PopulationPart(index=1, count=parts))  # refuses what cannot be split, before queueing
    elif chunks is not None and chunks.enabled:
        # An array is for the split. Kept, each of its tasks would run the whole stream.
        batch = batch.model_copy(
            update={
                section: {key: val for key, val in (getattr(batch, section) or {}).items() if key != "array"}
                for section in ("resources", "submit")
            }
        )
    # Absolute, so that the generated files stay valid whatever directory they are submitted from.
    working_directory = Path(config.globals.working_directory).resolve()
    return _Job(
        name=name,
        scheduler=batch.scheduler,
        batch=batch,
        config_path=config_path,
        job_dir=working_directory / batch.scheduler,
        metadata_directory=working_directory / (config.globals.metadata_directory or "metadata"),
        stream=stream,
        parts=parts,
    )


def _submit(job: _Job) -> None:
    """Hand one job to its scheduler, stopping the command when the scheduler refuses it."""
    import logging
    import subprocess  # pylint: disable=import-outside-toplevel    # nosec B404 # B404: subprocess import is required for job submission

    logger = logging.getLogger("gwmock")
    submit_program = _SUBMIT_COMMANDS[job.scheduler]
    try:
        result = subprocess.run(  # pylint: disable=line-too-long # nosec B603 B607     # B603/B607: sbatch/condor_submit are trusted system commands     # submit_file path is generated and controlled by this tool — no injection risk
            [submit_program, str(job.submit_file)],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        logger.error("Submission command '%s' timed out after 60s for %s.", submit_program, job.name)
        raise typer.Exit(1) from None
    except OSError as error:  # not installed on this machine, say
        logger.error("Submission command '%s' could not be run for %s: %s", submit_program, job.name, error)
        raise typer.Exit(1) from None
    if result.returncode != 0:
        logger.error("Failed to submit job %s.", job.name)
        logger.error(result.stderr.strip())
        raise typer.Exit(1)
    logger.info("Job %s submitted successfully.", job.name)
    logger.info(result.stdout.strip())


def batch_command(
    config: Annotated[
        Path | None,
        typer.Argument(
            help="Path to the simulation configuration file (config.yaml). Required when not using --get.",
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    get: Annotated[
        Path | None,
        typer.Option("--get", help="Label of the example config to copy and make batch-ready"),
    ] = None,
    scheduler: Annotated[
        SchedulerType,
        typer.Option("--scheduler", "-s", help="Batch system ('slurm' or 'htcondor')"),
    ] = "slurm",
    job_name: Annotated[
        str,
        typer.Option("--job-name", "-j", help="Job name to set in batch section (only used with --get)"),
    ] = "gwmock_job",
    account: Annotated[
        str | None,
        typer.Option("--account", help="Cluster account (only with --get)"),
    ] = None,
    cluster: Annotated[
        str | None,
        typer.Option("--cluster", help="Cluster partition (only with --get)"),
    ] = None,
    time: Annotated[
        str | None,
        typer.Option("--time", "-t", help="Wall time limit, e.g. 12:00:00 (only with --get)"),
    ] = None,
    extra_lines: Annotated[
        list[str] | None,
        typer.Option(
            "--extra-line",
            help="Add custom lines to submit script before simulation command (e.g. environment setup)."
            "Can be used multiple times. (only with --get)",
        ),
    ] = None,
    submit: Annotated[
        bool,
        typer.Option(
            "--submit",
            help="Submit the job immediately after creating the submit file.",
        ),
    ] = False,
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output file or directory for generated/copied config files (default: current directory)",
        ),
    ] = Path("config.yaml"),
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Overwrite existing files")] = False,
) -> None:
    """
    Prepare and optionally submit gwmock simulations as Slurm or HTCondor batch jobs.

    Two mutually exclusive modes:

    1. Create a batch-ready config from an example:

        gwmock batch --get default_config \\
         --job-name my_simulation \\
         --account my_account_name \\
         --time 08:00:00 \\
         --extra-line "module load Python/3.12" \\
         --extra-line "conda activate gwmock" \\
         --output my_config.yaml

       This copies examples/<label>/config.yaml and adds a complete `batch` section including:

         - batch.scheduler: slurm
         - batch.job-name: <your name>
         - batch.resources: default values
         - batch.submit: account, cluster, time (if provided)
         - batch.extra_lines: custom lines (if provided)

    2. Generate and optionally submit a Slurm or HTCondor job from an existing config:

       gwmock batch config.yaml
       gwmock batch config.yaml --submit

       A multi-stream configuration gets one job per stream. A signal stream whose `batch` section
       enables `chunks` gets a job array with one task per part (`gwmock simulate --part`).

       The config must contain a valid `batch` section with at least:

         - batch.scheduler: slurm | htcondor
         - batch.job-name: <name>
         - globals.working-directory

       Optional fields:

         - batch.resources: resource requests. Keys are scheduler-native:
           sbatch options (nodes, mem, ...) for slurm; request_cpus/request_memory/... for htcondor.
         - batch.submit: extra scheduler-native options (slurm: sbatch --options; htcondor: submit commands).
         - batch.extra_lines: custom shell lines (environment setup, modules, etc.).
           For htcondor these go into the executable wrapper the job runs.

       For htcondor a submit description (.sub) plus an executable wrapper (.sh) are written,
       and submission uses `condor_submit`; for slurm an sbatch script (.submit) is written and
       submitted with `sbatch`.

    Args:
        config: Path to the input config.yaml (ignored when --get is used).
        get: Label of example config to copy (triggers config creation mode).
        scheduler: Name of the scheduler (`slurm` or `htcondor`). Only allowed with --get.
        job_name: Name of the job. Only allowed with --get.
        account: Cluster account to charge (passed via --account to sbatch and stored in batch.submit).
            Only allowed with --get.
        cluster: Cluster or partition to run on (passed via --cluster to sbatch and stored in batch.submit).
            Only allowed with --get.
        time: Wall time limit for the job (e.g. "04:00:00" or "2-12:30:00").
            Passed via --time to sbatch and stored in batch.submit. Only allowed with --get.
        extra_lines: One or more custom shell lines to insert into the submit script before the simulation command
            (e.g. module loads, conda activate). Specified via --extra-line (can be repeated).
            Stored in batch.extra_lines. Only allowed with --get.
        submit: If True, submit the job via sbatch after creating the submit file.
        output: Destination path for the new config file. Only allowed with --get.
        overwrite: Overwrite existing files if they exist.
    """

    if get is not None:
        if config is not None:
            typer.echo("Error: Cannot provide a config file when using --get.", err=True)
            raise typer.Exit(1)

    if get is None:
        if config is None:
            typer.echo("Error: You must either provide a config file or use --get.", err=True)
            raise typer.Exit(1)
        if any(
            [
                scheduler != "slurm",
                job_name != "gwmock_job",
                output != Path("config.yaml"),
                account is not None,
                cluster is not None,
                time is not None,
                extra_lines is not None,
            ]
        ):
            typer.echo(
                "Error: --scheduler, --job-name, --output, --account, --cluster, --time, --extra-line can only be used with --get.",  # pylint: disable=line-too-long
                err=True,
            )
            raise typer.Exit(1)

    _batch_command_impl(
        config=config,
        get=get,
        scheduler=scheduler,
        job_name=job_name,
        account=account,
        cluster=cluster,
        time=time,
        extra_lines=extra_lines,
        submit=submit,
        output=output,
        overwrite=overwrite,
    )
