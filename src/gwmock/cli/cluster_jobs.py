"""The jobs of a pipeline as a scheduler takes them: their scripts, their submission, and whether they have ended."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess  # nosec B404
import sys
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer

from gwmock.cli.utils.config import BatchConfig

_SCHEDULERS = ("slurm", "htcondor")
_SUBMIT_TIMEOUT = 300
#: How a job's settings name its Slurm cluster, where one login serves several.
_CLUSTER_KEYS = ("cluster", "clusters")
#: What HTCondor's log says when DAGMan, which watches over the jobs, has ended or was removed.
_DAGMAN_ENDED = re.compile(r"^(005|009) \(", re.MULTILINE)


class PipelineError(RuntimeError):
    """A pipeline that cannot go on as asked."""


@dataclass(frozen=True)
class Job:
    """One stage's work on one stream or network: a single task, or *count* that can run at the same time.

    Attributes:
        name: Its name, unique within the pipeline.
        stage: The stage it belongs to.
        subject: The stream or network, or None for a stage with one job.
        count: The number of tasks it is split into, or None for one that is not split.
        needs: The jobs that must have finished before it starts.
        batch: The settings it is submitted with, or None for a file without a ``batch`` section.
    """

    name: str
    stage: str
    subject: str | None = None
    count: int | None = None
    needs: tuple[str, ...] = ()
    batch: BatchConfig | None = None

    @property
    def indices(self) -> list[int]:
        """The tasks, from 1; a job that is not split has one."""
        return list(range(1, (self.count or 1) + 1))

    def task(self, index: int | str) -> str:
        """The name of one task, as ``--task`` takes it."""
        parts = [self.stage, *([] if self.subject is None else [self.subject])]
        return ":".join([*parts, *([] if self.count is None else [f"{index}/{self.count}"])])


def _write(path: Path, content: Any) -> None:
    """Write JSON so that a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)


def _running_limit(job: Job) -> int | None:
    """How many parts of *job* may run at once, or None for any number."""
    chunks = None if job.count is None or job.batch is None else job.batch.chunks
    return None if chunks is None else chunks.max_running


class ClusterJobs(ABC):
    """The part of a pipeline that hands its jobs to Slurm or HTCondor.

    Attributes:
        config: The configuration that the jobs run.
        directory: Where the pipeline keeps its files.
        jobs: The jobs by name, each after the ones it needs.
        scheduler: The scheduler that all jobs name, or None where they run here.
    """

    config: Path
    directory: Path
    jobs: dict[str, Job]
    scheduler: str | None

    @abstractmethod
    def left(self, job: Job) -> list[int]:
        """The tasks of *job* that have not finished."""

    @property
    def _submission_file(self) -> Path:
        return self.directory / "submission.json"

    def _scheduler(self) -> str | None:
        """The scheduler every job names, or None without a ``batch`` section."""
        named = {job.name: None if job.batch is None else job.batch.scheduler for job in self.jobs.values()}
        found = set(named.values())
        if found == {None}:
            return None
        if None in found:
            without = ", ".join(name for name, scheduler in named.items() if scheduler is None)
            raise ValueError(f"Give 'batch' at the top level: these jobs have no such section: {without}.")
        if len(found) > 1 or not found <= set(_SCHEDULERS):
            raise ValueError(
                f"'scheduler' under 'batch' must be one of {', '.join(_SCHEDULERS)}, the same for all jobs."
            )
        return found.pop()

    def _command(self, *arguments: str, timeout: int = _SUBMIT_TIMEOUT) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(  # noqa: S603  # nosec B603 - fixed scheduler commands on files written here
                arguments, capture_output=True, text=True, check=False, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            raise PipelineError(f"'{arguments[0]}' did not answer within {timeout} s.") from None
        except OSError as error:
            raise PipelineError(f"'{arguments[0]}' could not be run: {error}") from error

    def _check_scheduler(self) -> None:
        """Ask the scheduler whether it takes jobs from this user, before anything is written."""
        if self.scheduler == "slurm":
            self._slurm_jobs(self._slurm_cluster())
            return
        if shutil.which("condor_ping") is None:
            return
        result = self._command("condor_ping", "-type", "SCHEDD", "WRITE")
        if result.returncode:
            raise PipelineError(
                "HTCondor does not accept jobs from you now; a login ticket that has expired is a common cause. "
                f"Nothing was submitted. condor_ping says:\n{(result.stdout + result.stderr).strip()}"
            )

    def _slurm_cluster(self) -> str:
        """The cluster the jobs name, where one login serves several; empty for the default one."""
        named = set()
        for job in self.jobs.values():
            assert job.batch is not None  # noqa: S101 - a file without 'batch' runs here
            options = {**job.batch.resources, **(job.batch.submit or {})}
            named.add(next((str(options[key]) for key in _CLUSTER_KEYS if options.get(key)), ""))
        if len(named) > 1 or any("," in name or name == "all" for name in named):
            raise PipelineError(
                "The jobs must all name one Slurm cluster, because a job cannot wait for one on another cluster. "
                f"They name: {', '.join(sorted(name or '(none)' for name in named))}."
            )
        # Without an option, sbatch takes the cluster from these.
        return named.pop() or os.environ.get("SBATCH_CLUSTERS") or os.environ.get("SLURM_CLUSTERS") or ""

    def _slurm_jobs(self, cluster: str) -> dict[str, str]:
        """The jobs of this user on *cluster* that Slurm has not finished with, and the script of each."""
        result = self._command("squeue", "--me", "--noheader", "--format=%F %o", *_on(cluster))
        if result.returncode:
            raise PipelineError(f"Slurm does not say which jobs are running: {result.stderr.strip()}")
        jobs = (line.strip().partition(" ") for line in result.stdout.splitlines())
        return {job: script.strip() for job, _, script in jobs}

    def _refuse_running_jobs(self) -> None:
        """Refuse to go on while jobs submitted before can still write."""
        if not self._submission_file.exists():
            return
        submission = json.loads(self._submission_file.read_text(encoding="utf-8"))
        if submission["scheduler"] == "slurm":
            # A job is known by its script where Slurm took it but sbatch was stopped before it gave the number.
            scripts = submission.get("directory")
            running = sorted(
                job
                for job, script in self._slurm_jobs(submission["cluster"]).items()
                if job in submission["jobs"] or (scripts and Path(script).parent == Path(scripts))
            )
            if running:
                raise PipelineError(
                    f"Jobs submitted before have not ended: {', '.join(running)}. Wait for them, or cancel them with "
                    f"'{' '.join(['scancel', *_on(submission['cluster']), *running])}'."
                )
        else:
            log = Path(submission["log"])
            if not (log.exists() and _DAGMAN_ENDED.search(log.read_text(encoding="utf-8", errors="replace"))):
                cancel = f"with 'condor_rm {submission['jobs'][0]}'" if submission["jobs"] else "(see condor_q)"
                raise PipelineError(
                    f"Jobs submitted before have not ended. Wait for them, or cancel them {cancel}. If HTCondor does "
                    f"not have them, delete {self._submission_file}."
                )

    def _write_scripts(self, directory: Path) -> dict[str, Path]:
        """Write what is submitted for every job that is left, and HTCondor's graph of them."""
        if self.scheduler == "slurm":
            self._slurm_cluster()  # refuses jobs that could not wait for one another
        else:
            # A graph separates its words by spaces and has no quotes for a path; '$' starts a variable.
            unusable = [str(path) for path in (Path.cwd(), directory) if re.search(r"[\s\"'$]", str(path))]
            if unusable:
                raise PipelineError(
                    f"HTCondor's files cannot name '{unusable[0]}'. Work in a directory without spaces, quotes or '$' "
                    "in its path."
                )
        scripts = {}
        for kind in ("output", "error", "log"):
            (directory / kind).mkdir(parents=True, exist_ok=True)
        for job in self.jobs.values():
            left = self.left(job)
            if left:
                write = self._write_slurm if self.scheduler == "slurm" else self._write_condor
                scripts[job.name] = write(directory, job, left)
        if self.scheduler == "htcondor":
            (directory / "pipeline.dag").write_text("\n".join(self._dag(scripts)) + "\n", encoding="utf-8")
        return scripts

    def _script(self, job: Job, index: str) -> list[str]:
        """The lines that run a task, whose number is the shell expression *index*."""
        assert job.batch is not None  # noqa: S101 - a file without 'batch' runs here
        beside = Path(sys.executable).with_name("gwmock")
        program = shlex.quote(str(beside)) if beside.exists() else "gwmock"
        set_up = list(job.batch.extra_lines or [])
        if set_up and beside.exists():
            # The one running now, unless the user's lines bring another; one that the node had before them is neither.
            set_up = [
                'gwmock_before="$(command -v gwmock || true)"',
                *set_up,
                'gwmock_now="$(command -v gwmock || true)"',
                f'if [ -z "$gwmock_now" ] || [ "$gwmock_now" = "$gwmock_before" ]; then gwmock_now={program}; fi',
            ]
            program = '"$gwmock_now"'
        task = f'"{job.task(index)}"' if job.count is not None else shlex.quote(job.task(1))
        return [
            f"cd {shlex.quote(str(Path.cwd()))} || exit 1",
            *set_up,
            f"exec {program} run {shlex.quote(str(self.config))} --task {task} --submitted",
        ]

    def _job_name(self, job: Job) -> str:
        assert job.batch is not None  # noqa: S101
        return f"{job.batch.job_name}-{job.name}"

    def _write_slurm(self, directory: Path, job: Job, left: list[int]) -> Path:
        assert job.batch is not None  # noqa: S101
        options = {**job.batch.resources, **(job.batch.submit or {})}
        limit = re.search(r"%(\d+)$", str(options.pop("array", "")))
        running = _running_limit(job) or (limit and limit[1])
        log = "%x+%a" if job.count is not None else "%x"  # no name holds a '+', so no two jobs share a log
        lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name={self._job_name(job)}",
            f"#SBATCH --output={shlex.quote(f'{directory}/output/{log}.output')}",
            f"#SBATCH --error={shlex.quote(f'{directory}/error/{log}.error')}",
            *([f"#SBATCH --array={_ranges(left)}{f'%{running}' if running else ''}"] if job.count is not None else []),
            *(f"#SBATCH --{key}={value}" for key, value in options.items()),
            "",
            *self._script(job, "${SLURM_ARRAY_TASK_ID}"),
        ]
        script = directory / f"{job.name}.submit"
        script.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return script

    def _write_condor(self, directory: Path, job: Job, left: list[int]) -> Path:
        del left  # the graph has one node for each task, which gives its number as $(part)
        assert job.batch is not None  # noqa: S101
        wrapper = directory / f"{job.name}.sh"
        # Before the user's own lines, which may change the arguments.
        wrapper.write_text("\n".join(["#!/bin/bash", 'part="$1"', *self._script(job, "${part}")]) + "\n")
        wrapper.chmod(0o755)
        log = f"{self._job_name(job)}+$(part)" if job.count is not None else self._job_name(job)
        settings = {**job.batch.resources, **(job.batch.submit or {})}
        lines = [
            "universe = vanilla",
            f"executable = {wrapper}",
            "arguments = $(part)",
            f"initialdir = {Path.cwd()}",
            f"output = {directory}/output/{log}.output",
            f"error = {directory}/error/{log}.error",
            f"log = {directory}/log/{self._job_name(job)}.log",
            *(f"{key} = {value}" for key, value in settings.items()),
            "queue",
        ]
        script = directory / f"{job.name}.sub"
        script.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return script

    def _dag(self, scripts: Mapping[str, Path]) -> Iterator[str]:
        """The lines of HTCondor's graph. One node for each task: a node's failure ends the rest of its cluster."""

        numbers = {name: number for number, name in enumerate(self.jobs, start=1)}

        def nodes(job: Job) -> list[str]:
            # HTCondor takes no '.' in a node's name. The job's number keeps names apart that then look alike.
            name = f"job{numbers[job.name]}-{job.name.replace('.', '_')}"
            return [f"{name}-{index}" for index in self.left(job)] if job.count is not None else [name]

        for name, script in scripts.items():
            job = self.jobs[name]
            for node, index in zip(nodes(job), self.left(job), strict=True):
                yield f"JOB {node} {script}"
                yield f'VARS {node} part="{index}"'
                if limit := _running_limit(job):
                    yield f"CATEGORY {node} job{numbers[name]}"
            if limit := _running_limit(job):
                yield f"MAXJOBS job{numbers[name]} {limit}"
        for name in scripts:
            needed = [node for need in self.jobs[name].needs if need in scripts for node in nodes(self.jobs[need])]
            if needed:
                yield f"PARENT {' '.join(needed)} CHILD {' '.join(nodes(self.jobs[name]))}"

    def _submit_slurm(self, scripts: Mapping[str, Path], directory: Path) -> None:
        """Submit the jobs in order; when one is refused, cancel those submitted before it.

        The directory of the scripts is noted down first and each job as soon as Slurm has it, so that the next command
        finds them whatever happens here.
        """
        submitted: dict[str, str] = {}
        cluster = self._slurm_cluster()

        def note() -> None:
            jobs = list(submitted.values())
            _write(
                self._submission_file,
                {"scheduler": "slurm", "jobs": jobs, "cluster": cluster, "directory": str(directory)},
            )

        note()
        for name, script in scripts.items():
            needed = [submitted[need] for need in self.jobs[name].needs if need in submitted]
            # A job whose dependency failed would otherwise wait in the queue for ever.
            waits = [f"--dependency=afterok:{':'.join(needed)}", "--kill-on-invalid-dep=yes"] if needed else []
            try:
                result = self._command("sbatch", "--parsable", *waits, str(script))
                if result.returncode:
                    raise PipelineError(f"Slurm refused {script}: {result.stderr.strip()}")
            except PipelineError as error:
                if not submitted:
                    raise
                command = ["scancel", *_on(cluster), *submitted.values()]
                try:
                    cancelled = self._command(*command)
                    problem = cancelled.stderr.strip() or "it failed" if cancelled.returncode else ""
                except PipelineError as failure:
                    problem = str(failure)
                outcome = (
                    f"The jobs submitted before it could not be cancelled: {problem}. Cancel them with "
                    f"'{' '.join(command)}'."
                    if problem
                    else "The jobs submitted before it were cancelled."
                )
                raise PipelineError(f"{error}\n{outcome}") from error
            # The cluster follows where it is not the default one, which the environment can choose as well.
            submitted[name], _, reported = result.stdout.strip().partition(";")
            cluster = reported or cluster
            note()
            typer.echo(f"{name}: job {submitted[name]}")

    def _submit_condor(self, directory: Path) -> None:
        """Submit the graph, which HTCondor's DAGMan then works through."""
        graph = directory / "pipeline.dag"
        submission: dict[str, Any] = {"scheduler": "htcondor", "jobs": [], "log": f"{graph}.dagman.log"}
        # Before HTCondor has it, so that the next command knows of it if this one is stopped.
        _write(self._submission_file, submission)
        result = self._command("condor_submit_dag", str(graph))
        found = re.search(r"submitted to cluster (\d+)", result.stdout)
        if result.returncode or found is None:
            if result.returncode:
                self._submission_file.unlink()
            raise PipelineError(f"HTCondor refused {graph}: {(result.stdout + result.stderr).strip()}")
        typer.echo(f"DAGMan job {found.group(1)}")
        _write(self._submission_file, {**submission, "jobs": [found.group(1)]})


def _on(cluster: str) -> list[str]:
    """The option that sends a Slurm command to *cluster*."""
    return [f"--clusters={cluster}"] if cluster else []


def _ranges(indices: Sequence[int]) -> str:
    """Indices as an array takes them: ``1-3,7``."""
    runs: list[list[int]] = []
    for index in indices:
        if runs and index == runs[-1][1] + 1:
            runs[-1][1] = index
        else:
            runs.append([index, index])
    return ",".join(str(low) if low == high else f"{low}-{high}" for low, high in runs)
