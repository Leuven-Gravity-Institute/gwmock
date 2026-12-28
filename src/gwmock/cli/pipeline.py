# ruff: noqa PLC0415

"""The stages of a data challenge, as tasks that run here or as cluster jobs that wait for one another.

Everything the pipeline keeps is in ``pipeline`` under the working directory: the event list of each source, a marker
for every finished task, and the scripts and logs of each submission. A task leaves its marker last, so running the
command again finds what is left to do from the markers alone. A task that may write over its own files when it was
stopped, and over no others, says in ``begun`` that it has started, and turns that into its marker at the end.
"""

from __future__ import annotations

import contextlib
import filecmp
import glob
import hashlib
import itertools
import json
import logging
import os
import re
import shlex
import shutil
import subprocess  # nosec B404
import sys
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import typer
import yaml

from gwmock.cli.utils.config import BatchConfig, PopulationPart
from gwmock.cli.utils.networks import NETWORKS_KEY, NOISE, SOURCES_KEY, seal_paths
from gwmock.cli.utils.streams import (
    load_network_strain,
    load_streams_and_components,
    merge_globals,
    refuse_repeated_names,
    refuse_running_limits_without_effect,
    segment_starts,
)
from gwmock.utils.errors import DeterministicRefusalError

if TYPE_CHECKING:
    from gwmock.cli.utils.config import Config, NoiseAdapterConfig

logger = logging.getLogger("gwmock")

DIRECTORY = "pipeline"
SAMPLE, GENERATE, MERGE, SEAL = "sample", "generate", "merge", "seal"
#: The stages whose jobs take settings of their own from ``batch.stages``; a stream's come from its source or network.
_STAGES_WITH_SETTINGS = (SAMPLE, MERGE, SEAL)
_STAGES_KEY = "stages"
_SCHEDULERS = ("slurm", "htcondor")
_SUBMIT_TIMEOUT = 300
#: How the parts divide a stream. Work begun without this note, or with another, divided the events.
_SPLIT = "time"
#: The arguments that name the tables of the Earth and the Sun for the delays, with those used unless others are given.
_EPHEMERIS_TABLES = {"earth_ephemeris": "earth00-40-DE405.dat.gz", "sun_ephemeris": "sun00-40-DE405.dat.gz"}
#: How a job's settings name its Slurm cluster, where one login serves several.
_CLUSTER_KEYS = ("cluster", "clusters")
#: What HTCondor's log says when DAGMan, which watches over the jobs, has ended or was removed.
_DAGMAN_ENDED = re.compile(r"^(005|009) \(", re.MULTILINE)


#: The checksum file while the seal writes it, left if the seal is killed then.
_UNFINISHED_SUMS = re.compile(r"\.SHA256SUMS\..*\.tmp")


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


def _without_batch(raw: Mapping[str, Any]) -> dict[str, Any]:
    """The configuration without what only says how its jobs run."""
    kept = {key: value for key, value in raw.items() if key != "batch"}
    for group in (SOURCES_KEY, NETWORKS_KEY):
        if isinstance(kept.get(group), Mapping):
            kept[group] = {
                name: {key: value for key, value in section.items() if key != "batch"}
                if isinstance(section, Mapping)
                else section
                for name, section in kept[group].items()
            }
    return kept


def _write(path: Path, content: Any) -> None:
    """Write JSON so that a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    temporary.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)


def _number_of_parts(batch: BatchConfig | None, what: str) -> int | None:
    """How many parts the settings of *what* ask for, or None for one job.

    Raises:
        ValueError: If they ask for a split that would not happen.
    """
    chunks = None if batch is None else batch.chunks
    if chunks is not None:
        if chunks.model_extra:
            raise ValueError(
                f"'chunks' of {what} does not take {', '.join(sorted(chunks.model_extra))}; it takes enabled, "
                "n-chunks, max-running and parallel."
            )
        given = chunks.model_fields_set
        if chunks.enabled and "n_chunks" not in given:
            raise ValueError(f"'chunks' of {what} is enabled without a number of parts. Add 'n-chunks'.")
        if "n_chunks" in given and "enabled" not in given:
            raise ValueError(
                f"'chunks' of {what} has 'n-chunks' but not 'enabled'. Add 'enabled: true' to split it, or "
                "'enabled: false' to keep the number for later."
            )
        chunks.refuse_limit_without_effect(what)
    return chunks.n_chunks if chunks is not None and chunks.enabled and chunks.parallel else None


def _running_limit(job: Job) -> int | None:
    """How many parts of *job* may run at once, or None for any number."""
    chunks = None if job.count is None or job.batch is None else job.batch.chunks
    return None if chunks is None else chunks.max_running


class Pipeline:
    """The jobs of one configuration and what has been done of them."""

    def __init__(self, config: Path) -> None:
        """Read a configuration and work out its jobs.

        Raises:
            ValueError: If the file is invalid, or its stages cannot be run as it says.
        """
        from gwmock.cli.merge_networks import check_channel_names

        self.config = config.resolve()
        self.streams, self.strains = load_network_strain(self.config)
        loaded = load_streams_and_components(self.config)
        assert loaded is not None  # noqa: S101 - load_network_strain has refused a file without streams
        self.components = loaded[1]
        self._raw = yaml.safe_load(self.config.read_text(encoding="utf-8"))
        first = next(iter(self.streams.values()))
        #: As the file spells it, which is how the merged files are named; it may go through a symbolic link.
        self._given_directory = Path(first.globals.working_directory or ".")
        self.working_directory = self._given_directory.resolve()
        self.directory = self.working_directory / DIRECTORY
        self.seal = seal_paths(self._raw)
        self.digest = hashlib.sha256(
            json.dumps(_without_batch(self._raw), sort_keys=True, default=str).encode()
        ).hexdigest()
        for network, strain in self.strains.items():
            check_channel_names(network, strain, self.streams)
            for stream in strain.streams:
                refuse_repeated_names(self.streams[stream])
            refuse_repeated_names(self.streams[strain.streams[0]], strain.file_name)
        #: What the running task has cleared the way for: it may write these again after an error.
        self._claimed: set[str] = set()
        self.jobs = {job.name: job for job in self._plan()}
        self.scheduler = self._scheduler()

    # ----- the plan

    def _stage_batch(self, stage: str) -> BatchConfig | None:
        """The shared ``batch`` section with ``batch.stages.<stage>`` merged over it, for a job that is no stream's."""
        shared = self._raw.get("batch")
        if shared is None:
            return None
        stages = shared.get(_STAGES_KEY) or {}
        if not isinstance(stages, Mapping) or not all(isinstance(value, Mapping) for value in stages.values()):
            raise ValueError(f"'{_STAGES_KEY}' under 'batch' must be a mapping of stages to their settings.")
        unknown = sorted(set(map(str, stages)) - set(_STAGES_WITH_SETTINGS))
        if unknown:
            raise ValueError(
                f"'{_STAGES_KEY}' under 'batch' does not take {', '.join(unknown)}; it takes "
                f"{', '.join(_STAGES_WITH_SETTINGS)}. The settings of a stream go under its source or network."
            )
        # The shared split is for the streams of the sources; a merge is split only when its own settings say so.
        base = {key: value for key, value in shared.items() if key not in (_STAGES_KEY, "chunks")}
        return BatchConfig.model_validate(merge_globals(base, stages.get(stage) or {}))

    def _refuse_chunks_without_effect(self) -> None:
        """Refuse 'chunks' where nothing is split. Those at the top level are for the sources, so they may stay."""
        stages = (self._raw.get("batch") or {}).get(_STAGES_KEY) or {}
        networks = self._raw.get(NETWORKS_KEY) or {}
        sections = {f"the stage '{stage}'": stages.get(stage) for stage in (SAMPLE, SEAL)} if stages else {}
        sections |= {
            f"the noise and glitches of network '{name}'": section.get("batch") for name, section in networks.items()
        }
        for what, section in sections.items():
            if isinstance(section, Mapping) and section.get("chunks"):
                raise ValueError(
                    f"'chunks' is set for {what}, which cannot be split. Only the stream of a source and the merge can."
                )

    def _plan(self) -> Iterator[Job]:
        from gwmock.cli.utils.parts import config_for_part

        self._refuse_chunks_without_effect()
        refuse_running_limits_without_effect(self._raw, self.streams)
        yield Job(SAMPLE, SAMPLE, batch=self._stage_batch(SAMPLE))
        for stream, config in self.streams.items():
            orchestration = config.orchestration
            splits = orchestration.noise is None and orchestration.population is not None
            count = _number_of_parts(config.batch, f"stream '{stream}'") if splits else None
            if count is not None:
                count = min(count, len(segment_starts(config)))
                config_for_part(config, PopulationPart(index=1, count=count))  # refuses what cannot be split
            yield Job(f"{GENERATE}-{stream}", GENERATE, stream, count, (SAMPLE,), config.batch)
        merge = self._stage_batch(MERGE)
        for network, strain in self.strains.items():
            count = _number_of_parts(merge, "the merge")
            if count is not None:
                count = min(count, len(segment_starts(self.streams[strain.streams[0]])))
            needs = tuple(f"{GENERATE}-{stream}" for stream in strain.streams)
            yield Job(f"{MERGE}-{network}", MERGE, network, count, needs, merge)
        if self.seal is not None:
            needs = tuple(f"{MERGE}-{network}" for network in self.strains)
            yield Job(SEAL, SEAL, needs=needs, batch=self._stage_batch(SEAL))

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

    # ----- what has been done

    def _marker(self, task: str) -> Path:
        # One file name for each task, also on Windows, which takes no ':': the name of a stream or network has no '='.
        return self.directory / "done" / f"{task.replace(':', '=').replace('/', '-of-')}.json"

    def left(self, job: Job) -> list[int]:
        """The tasks of a job that have not finished, or that ran before something they need was started again."""
        # Sampling again gives the same events, or every later task refuses them.
        if any(self.left(self.jobs[name]) for name in job.needs if name != SAMPLE):
            return list(job.indices)
        return [index for index in job.indices if not self._marker(job.task(index)).exists()]

    def _forget_what_needs(self, job: Job) -> None:
        """Take back the markers of all jobs that need *job*, whose results are about to change."""
        for other in self.jobs.values():
            if job.name in other.needs and job.stage != SAMPLE:
                # Also those of another number of parts, which would count again once that number is set again.
                whole = self._marker(other.stage if other.subject is None else f"{other.stage}:{other.subject}")
                for marker in list(whole.parent.glob("*.json")):
                    if marker == whole or marker.name.startswith(f"{whole.stem}="):
                        # The note of what a merge has written stays: it writes over that.
                        begun = self.directory / "begun" / marker.name
                        begun.parent.mkdir(parents=True, exist_ok=True)
                        with contextlib.suppress(FileNotFoundError):
                            marker.replace(begun)
                if other.stage == SEAL:
                    self._begun(SEAL).unlink(missing_ok=True)  # what it has written is of the earlier data
                self._forget_what_needs(other)

    def _begun(self, task: str) -> Path:
        """Says that what a task finds of its own files was left by an earlier attempt, which was stopped."""
        return self.directory / "begun" / self._marker(task).name

    def _finish(self, task: str) -> None:
        """Mark a task as finished, in one step, so that it is never both begun and finished."""
        marker, begun = self._marker(task), self._begun(task)
        if begun.exists():
            # The digests tell these files from any put in their place, however alike in size and time.
            marker.parent.mkdir(parents=True, exist_ok=True)
            files = [self.directory / name for name in self._files_in(begun)]
            files += [state for file in files for state in _state_files(file)]
            _write(begun, {"task": task, "files": {self._name(file): _digest(file) for file in files}})
            begun.replace(marker)
        elif not marker.exists():
            _write(marker, {"task": task})

    def _sums_of_a_stopped_seal(self, release: Path, archive: Path) -> dict[str, str] | None:
        """What the checksum file of a seal that did not finish lists, or None if there is none from this seal."""
        from gwmock.cli.seal import DEFAULT_SUMS_NAME, SealError, read_sums

        begun, sums = self._begun(SEAL), release / DEFAULT_SUMS_NAME
        if not (begun.exists() and sums.is_file()):
            return None
        try:
            listed = read_sums(sums)
        except (SealError, UnicodeDecodeError):
            return None
        return listed if set(listed) == {*self._merged_files(), archive.name} else None

    def _is_sealed(self, release: Path, archive: Path) -> bool:
        """Whether a seal that was stopped had put its archive in place, so that only its marker is missing."""
        from gwmock.cli.seal import file_sha256

        listed = self._sums_of_a_stopped_seal(release, archive)
        return listed is not None and archive.is_file() and file_sha256(archive) == listed[archive.name]

    def _is_reserved(self, release: Path, archive: Path) -> bool:
        """Whether a seal was stopped once it had taken the archive's name with an empty file, before it filled it."""
        return archive.is_file() and not archive.stat().st_size and bool(self._sums_of_a_stopped_seal(release, archive))

    @property
    def _state_file(self) -> Path:
        return self.directory / "state.json"

    @property
    def _submission_file(self) -> Path:
        return self.directory / "submission.json"

    def _state(self) -> dict[str, Any] | None:
        """What the work was started from, or None while nothing has finished or been submitted."""
        if not self._submission_file.exists() and not any(self.directory.glob("done/*.json")):
            return None
        return json.loads(self._state_file.read_text(encoding="utf-8")) if self._state_file.exists() else None

    def _check_state(self) -> None:
        """Refuse a configuration that is not the one the finished work was made from."""
        state = self._state()
        if state is None:
            return
        if state["configuration_sha256"] != self.digest:
            raise PipelineError(
                f"{self.config} was changed since the pipeline in {self.directory} was started, in more than its "
                "'batch' settings, so what is left would not match what is done. Restore it, or use another "
                "'working-directory' under 'globals' for the new configuration."
            )
        for stream, count in state["parts"].items():
            job = self.jobs[f"{GENERATE}-{stream}"]
            if count and state.get("split") != _SPLIT and self.left(job) and self._has_begun(stream, job):
                raise PipelineError(
                    f"Stream '{stream}' was started by an earlier version of gwmock, which divided the events among the "
                    "parts. This version divides the time, and parts of both cannot be merged. Finish the stream with "
                    "the version it was started with, or use another 'working-directory' under 'globals'."
                )
            if job.count != count and self._has_begun(stream, replace(job, count=count)):
                raise PipelineError(
                    f"Stream '{stream}' was started in {count or 1} part(s) and the file now asks for {job.count or 1}. "
                    "Parts of different splits cannot be merged. Restore 'n-chunks', or remove the stream's frames and "
                    "records first."
                )

    def _has_begun(self, stream: str, job: Job) -> bool:
        directory = self._metadata_directory(self.streams[stream])
        return len(self.left(job)) < len(job.indices) or any(directory.rglob("*.metadata.json"))

    def _metadata_directory(self, config: Config) -> Path:
        return self.working_directory / (config.globals.metadata_directory or "metadata")

    def _start(self) -> None:
        """Take note of the configuration, before the first task of a run."""
        self._check_seal()
        self._check_merged()
        _write(self._state_file, self._new_state())

    def _new_state(self) -> dict[str, Any]:
        """What the work is started from now."""
        parts = {job.subject: job.count for job in self.jobs.values() if job.stage == GENERATE}
        return {"configuration_sha256": self.digest, "parts": parts, "split": _SPLIT}

    def _check_low_band(self, network: str) -> None:
        """Refuse noise that leaves an empty band below its cutoff unless the configuration says that it may."""
        noise = cast("NoiseAdapterConfig", self.streams[f"{network}-{NOISE}"].orchestration.noise)
        arguments = {key.replace("-", "_"): value for key, value in noise.arguments.items()}
        has_psd = any(arguments.get(key) for key in ("psd_file", "psd_schedule", "psd_files", "csd_files"))
        if noise.backend is not None or not has_psd or "fill_below_cutoff" in arguments:
            return
        if (cutoff := arguments.get("low_frequency_cutoff", 2.0)) == 0:
            return
        raise PipelineError(
            f"The noise of network '{network}' would be almost silent below {cutoff:g} Hz, its low_frequency_cutoff, "
            "where a filter shows the times of weak signals and glitches. For a sealed release set "
            f"'fill_below_cutoff: true' in networks.{network}.noise.arguments, which works with psd_file and "
            "psd_schedule, or set it to false to publish the data with that band empty."
        )

    def _check_seal(self) -> None:
        """Refuse now what the seal would refuse after days of computing."""
        from gwmock.cli.merge_networks import first_merged_names
        from gwmock.cli.seal import DEFAULT_SUMS_NAME, refuse_file_names, refuse_guessable_seeds

        if self.seal is None or not self.left(self.jobs[SEAL]):
            return
        for network, strain in self.strains.items():
            with_source = {stream for c in self.components if c.name.startswith("sources/") for stream in c.streams}
            if f"{network}-{NOISE}" not in strain.streams or with_source.isdisjoint(strain.streams):
                raise PipelineError(
                    f"Network '{network}' would be released as {' and '.join(strain.streams)} alone, which shows what "
                    "the data holds. A sealed release needs noise and a source in every network."
                )
            self._check_low_band(network)
            refuse_file_names(f"{network}/{name}" for name in first_merged_names(strain, self.streams))
        refuse_guessable_seeds([self.config])
        release, archive = self._release_paths()
        if DEFAULT_SUMS_NAME in self.strains:
            raise PipelineError(f"A network cannot be named {DEFAULT_SUMS_NAME!r}, the name of the checksum file.")
        for key, path in (("directory", release), ("archive", archive)):
            # The directory it will be made in, or the release directory itself where it is there already.
            nearest = path if path == release and path.exists() else next(p for p in path.parents if p.exists())
            if not nearest.is_dir() or not os.access(nearest, os.W_OK | os.X_OK):
                raise PipelineError(
                    f"The '{key}' under 'seal', {path}, cannot be written: {nearest} is not a directory you can write "
                    "to. Give another."
                )
        if archive.exists() and not self._is_reserved(release, archive) and not self._is_sealed(release, archive):
            raise PipelineError(f"{archive} exists already. Move it, or give another 'archive' under 'seal'.")
        if archive.is_relative_to(release):
            raise PipelineError(f"The archive {archive} must be outside the release directory {release}.")
        # It is published beside the data in the end.
        if archive.name in {DEFAULT_SUMS_NAME, *self.strains} or re.search(r"[\n\r\\]", archive.name):
            raise PipelineError(f"The archive cannot be named {archive.name!r}. Give another 'archive' under 'seal'.")
        for key, path in (("directory", release), ("archive", archive)):
            for own in self._own_paths():
                if path.is_relative_to(own) or own.is_relative_to(path):
                    raise PipelineError(
                        f"The '{key}' under 'seal', {path}, overlaps {own}, which the pipeline reads or writes itself. "
                        "Give another."
                    )
        if release.is_relative_to(archive):
            raise PipelineError(f"The release directory {release} cannot be inside the archive {archive}.")
        unexpected = self._unexpected_in_release(release)
        if self._begun(SEAL).exists():
            unexpected = [name for name in unexpected if not _UNFINISHED_SUMS.fullmatch(name)]
        if self._sums_of_a_stopped_seal(release, archive) is not None:
            unexpected = [name for name in unexpected if name != DEFAULT_SUMS_NAME]
        if unexpected:
            raise PipelineError(
                f"{release} holds what is not merged strain, such as {unexpected[0]}. Empty it, or give "
                "another 'directory' under 'seal'."
            )

    # ----- tasks

    def run_by_hand(self, task: str) -> None:
        """Run one task that no submitted job runs."""
        self._refuse_running_jobs()
        self.run_task(task)

    def run_task(self, task: str) -> None:
        """Run one task and leave its marker; one that has finished is not run again."""
        job, index = self._find(task)
        if self._state() is None:
            self._start()  # a task given by hand, such as 'sample' on a machine with a network connection
        self._check_state()
        if self._state() not in (None, self._new_state()):
            _write(self._state_file, self._new_state())  # the streams that differ have not begun, or have finished
        # Two processes with one task would write the same files.
        lock = self.directory / "locks" / self._marker(task).stem
        with _locked(lock, f"{task} is running already, here or in a job."):
            self._run_alone(task, job, index)

    def _run_alone(self, task: str, job: Job, index: int) -> None:
        marker = self._marker(task)
        if marker.exists():
            logger.info("%s has finished before.", task)
            return
        waiting = [name for name in job.needs if self.left(self.jobs[name])]
        if waiting:
            raise PipelineError(f"{task} needs {', '.join(waiting)}, which has not finished.")
        logger.info("Running %s", task)
        self._claimed.clear()
        self._forget_what_needs(job)
        part = None if job.count is None else f"{index}/{job.count}"
        report = None
        if job.stage == SAMPLE:
            self._sample()
        elif job.stage == GENERATE:
            self._generate(task, str(job.subject), part)
        elif job.stage == MERGE:
            self._merge(task, str(job.subject), part)
        else:
            report = self._seal()
        self._finish(task)
        if report is not None:
            typer.echo(report)  # only now: a seal without its marker is made again, with another checksum

    def _find(self, task: str) -> tuple[Job, int]:
        for job in self.jobs.values():
            head = job.task(0).rpartition(":")[0] if job.count is not None else job.task(1)
            if job.count is None and task == head:
                return job, 1
            if job.count is not None and task.startswith(f"{head}:"):
                for index in job.indices:
                    if job.task(index) == task:
                        return job, index
        raise PipelineError(
            f"There is no task '{task}'. The tasks are: "
            + ", ".join(job.task("K") for job in self.jobs.values())
            + ", with K from 1."
        )

    def _events_file(self, stream: str) -> Path | None:
        """The event list of the source a stream is generated from."""
        name = next((c.name for c in self.components if stream in c.streams and c.name.startswith("sources/")), None)
        return None if name is None else self.directory / "events" / f"{name.partition('/')[2]}.json"

    def _sampled_digest(self, stream: str) -> str | None:
        file = self._events_file(stream)
        return None if file is None else json.loads(file.read_text(encoding="utf-8"))["events_sha256"]

    def _sample(self) -> None:
        """Draw every source once and keep its events, and download what the other jobs would each download."""
        from gwmock_signal.projection.solar_system import resolve_table

        from gwmock.cli.adapter_orchestration import AdapterOrchestrator, _normalize_keys, digest_events, plain_value
        from gwmock.cli.utils.streams import segment_timing
        from gwmock.noise.adapter import fetch_glitch_data

        (self.directory / "events").mkdir(parents=True, exist_ok=True)  # the seal takes it, also without a source
        for component in self.components:
            config = self.streams[component.streams[0]]
            population = config.orchestration.population
            if population is not None:
                events = AdapterOrchestrator.draw_events(population, component.seed)
                file = self._events_file(component.streams[0])
                assert file is not None  # noqa: S101 - only sources have a population
                _write(
                    file,
                    {
                        "source": component.name.partition("/")[2],
                        "seed": component.seed,
                        "n_events": len(events),
                        "events_sha256": digest_events(events),
                        "events": [{key: plain_value(value) for key, value in event.items()} for event in events],
                    },
                )
                logger.info("%s: %d events", component.name, len(events))
            noise = config.orchestration.noise
            if noise is not None and noise.arguments.get("glitches"):
                fetch_glitch_data(noise.arguments["glitches"], float(segment_timing(config)["sampling_frequency"]))
                logger.info("%s: the glitch data is ready.", component.name)
            signal = config.orchestration.signal
            if signal is not None and signal.effects.to_projection_effects().solar_system:
                given = _normalize_keys(signal.arguments or {})
                for name, table in _EPHEMERIS_TABLES.items():
                    resolve_table(given.get(name) or table)
                logger.info("%s: the ephemeris tables are ready.", component.name)

    def _generate(self, task: str, stream: str, part: str | None) -> None:
        from gwmock.cli.adapter_orchestration import digest_events, using_events
        from gwmock.cli.simulate import _simulate_impl
        from gwmock.cli.simulate_utils import restore_indexes
        from gwmock.cli.utils.parts import config_for_part, parse_part

        file = self._events_file(stream)
        events = None
        if file is not None:
            sampled = json.loads(file.read_text(encoding="utf-8"))
            events = sampled["events"]
            if digest_events(events) != sampled["events_sha256"]:
                raise PipelineError(f"{file} was changed after the events of stream '{stream}' were sampled.")
        config = self.streams[stream] if part is None else config_for_part(self.streams[stream], parse_part(part))
        begun = self._begun(task)
        if not begun.exists():
            records = [path for path in self._metadata_directory(config).glob("[!.]*") if not path.is_dir()]
            if records:
                raise PipelineError(
                    f"{task} has not begun, but there are records of its stream already, such as {min(records)}. Move "
                    "them and their frames away."
                )
            _write(begun, {"task": task, "files": {}})
        else:
            noted = self._files_in(begun)
            restore_indexes(
                self._metadata_directory(config),
                is_own=lambda file: self._name(file) in noted and not file.is_symlink(),
            )

        usage = self.directory / "usage" / begun.name
        usage.parent.mkdir(exist_ok=True)

        def claim(files: Iterable[Path]) -> None:
            try:
                self._claim(task, files, [begun])
            except PipelineError as error:
                raise DeterministicRefusalError(str(error)) from None  # another attempt would find the same

        # The jobs may run on different processors, so all of them take the same list.
        with contextlib.nullcontext() if events is None else using_events(events):
            _simulate_impl(
                str(self.config),
                streams=[stream],
                part=part,
                overwrite=True,  # 'claim' leaves nothing in the way but what this very process has written
                before_writing=claim,
                configuration_sha256=self.digest,
                resource_file=usage,
                # While the checkpoint is there, or a task stopped after its last frame would start from the first.
                on_complete=partial(self._finish, task),
            )

    def _name(self, file: Path) -> str:
        """A file as the pipeline notes it, which stays true when the working directory is moved."""
        return Path(os.path.relpath(file.parent.resolve() / file.name, self.directory.resolve())).as_posix()

    @staticmethod
    def _files_in(note: Path) -> dict[str, str | None]:
        """The files a note names, each with its SHA-256 when its task finished, or None before that."""
        try:
            return json.loads(note.read_text(encoding="utf-8")).get("files", {})
        except FileNotFoundError:  # never there, or renamed just now by its own task
            return {}

    def _in_the_way(self, files: Iterable[Path], notes: Iterable[Path]) -> dict[Path, list[str | None]]:
        """Which of *files* are there, each with what the *notes* give as its SHA-256.

        Raises:
            PipelineError: If one is there that none of the *notes* names.
        """
        there = sorted(file for file in files if os.path.lexists(file))
        noted = [self._files_in(note) for note in notes] if there else []
        found = {}
        for file in there:
            own = [note[self._name(file)] for note in noted if self._name(file) in note]
            if not own:
                raise PipelineError(
                    f"{file} exists already, and this pipeline has not written it. Move it away, or give another "
                    "directory for the output."
                )
            found[file] = own
        return found

    def _claim(self, task: str, files: Iterable[Path], notes: Iterable[Path]) -> None:
        """Clear the way for the files a task is about to write, and note them for an attempt after this one.

        A file that a stopped task has left is moved aside, because nothing tells it from one that was put there since.
        """
        from gwmock.cli.simulate_utils import _set_aside
        from gwmock.cli.utils.metadata import STATE_FILE_INFIX

        files = [file for file in files if self._name(file) not in self._claimed]
        for file, own in self._in_the_way(files, notes).items():
            if (digest := _digest(file)) is not None and digest in own:
                file.unlink()  # not written over in place: a release can hold a hard link to it
            else:
                _set_aside(file)
        for file in files:
            if file.name.endswith(".metadata.json"):  # the arrays of its state lie beside it
                for state in list(file.parent.glob(f"{glob.escape(file.stem)}{STATE_FILE_INFIX}*.npy")):
                    _set_aside(state)
        if files:
            names = {self._name(file) for file in files}
            noted = self._files_in(self._begun(task))
            _write(self._begun(task), {"task": task, "files": {**noted, **dict.fromkeys(sorted(names))}})
            self._claimed |= names  # only now, or a batch tried again after this failed would write without a note

    def _merge_notes(self, network: str) -> list[Path]:
        """The notes of all merges of a network, begun or finished, however they were split."""
        whole = self._marker(f"{MERGE}:{network}")
        begun = self.directory / "begun"
        # One that finishes meanwhile moves from the first to the second, one taken back the other way.
        return [
            note
            for folder in (begun, whole.parent, begun)
            for note in (folder / whole.name, *folder.glob(f"{whole.stem}=*.json"))
        ]

    def _check_merged(self) -> None:
        """Refuse merged files of another run now, and not after days of computing."""
        from gwmock.cli.merge_networks import first_merged_names

        for network, strain in self.strains.items():
            directory = self._given_directory / strain.directory
            names = first_merged_names(strain, self.streams)
            self._in_the_way([directory / name for name in names], self._merge_notes(network))

    def _merge(self, task: str, network: str, part: str | None) -> None:
        from gwmock.cli.merge_networks import merge_networks

        events = {stream: self._sampled_digest(stream) for stream in self.strains[network].streams}
        merge_networks(
            self.config,
            networks=[network],
            part=part,
            overwrite=True,  # '_claim' leaves nothing in the way
            before_writing=lambda files: self._claim(task, files, self._merge_notes(network)),
            events={stream: digest for stream, digest in events.items() if digest is not None},
            options={
                "author": None,
                "email": None,
                "include_injection_parameters": False,
                "split_metadata": True,
                # A file to be released must not carry the record, which has the seeds.
                "embed_metadata": False if self.seal is not None else None,
            },
        )

    # ----- the seal

    def _release_paths(self) -> tuple[Path, Path]:
        assert self.seal is not None  # noqa: S101 - called for a file with a 'seal' section
        release, archive = ((self.working_directory / path).resolve() for path in self.seal)
        return release, archive

    def _metadata(self) -> list[Path]:
        """The directories with the records of all streams."""
        return sorted({self._metadata_directory(config).parent.parent for config in self.streams.values()})

    def _noted(self, stage: str, subject: str) -> dict[str, str | None]:
        """The files that the finished tasks of a stream or a network have noted, each with its SHA-256."""
        jobs = [job for job in self.jobs.values() if (job.stage, job.subject) == (stage, subject)]
        notes = [self._files_in(self._marker(job.task(index))) for job in jobs for index in job.indices]
        return {name: digest for note in notes for name, digest in note.items()}

    def _refuse_changed(self, file: Path, noted: Mapping[str, str | None], writer: str, *, digest: str = "") -> None:
        """Refuse a file that is not as its task has left it, so that none of another run is sealed."""
        if (digest or _digest(file)) != (noted.get(self._name(file)) or "none"):
            raise PipelineError(
                f"{file.parent.resolve() / file.name} is not the file that {writer} wrote. Put that back, or make the files of {writer} "
                "again."
            )

    def _stage_records(self, directory: Path) -> list[Path]:
        """Put the records of all streams in *directory*, and nothing else that may be beside them.

        Returns:
            The directories to withhold, laid out like those with the records of all streams.
        """
        from gwmock.cli.simulate_utils import INDEX_LOCK_SUFFIX, restore_indexes

        for stream, config in self.streams.items():
            given = self._metadata_directory(config)
            layout = Path(os.path.relpath(given, self.working_directory))
            if ".." in layout.parts:  # outside the working directory
                layout = given.relative_to(given.parent.parent.parent)
            noted = self._noted(GENERATE, stream)
            records = [self.directory / name for name in noted if name.endswith(".metadata.json")]
            if not records:
                raise PipelineError(f"There is no note of the records of stream '{stream}'. Generate it again.")
            for record in records:
                self._refuse_changed(record, noted, f"stream '{stream}'")
                target = directory / layout / os.path.relpath(record.parent.resolve(), given.resolve())
                for file in (record, *_state_files(record)):
                    self._refuse_changed(file, noted, f"stream '{stream}'")
                    _link(file, target / file.name)
        for records in {record.parent for record in directory.rglob("*.metadata.json")}:
            restore_indexes(records, is_own=lambda _: True)
            for lock in records.glob(f"*{INDEX_LOCK_SUFFIX}"):
                lock.unlink()
        return sorted(directory.iterdir())

    def _own_paths(self) -> list[Path]:
        """What the pipeline reads and writes, which what the seal writes must stay clear of."""
        outputs = [config.globals.output_directory or "output" for config in self.streams.values()]
        outputs += [strain.directory for strain in self.strains.values()]
        own = [self.config, self.directory, *self._metadata(), *(self.working_directory / path for path in outputs)]
        return [path.resolve() for path in own]

    def _merged_files(self) -> dict[str, Path]:
        """Each merged frame by its name in the release directory."""
        from gwmock.cli.merge_networks import merged_files

        return {
            f"{network}/{path.relative_to(self._given_directory / strain.directory).as_posix()}": path
            for network, strain in self.strains.items()
            for path in merged_files(network, strain, self.streams)
        }

    def _unexpected_in_release(self, release: Path) -> list[str]:
        """What is in the release directory that a seal that was stopped has not put there."""
        found = list(release.rglob("*"))
        if not found:
            return []
        merged = {} if self.left_before_seal() else self._merged_files()
        folders = {parent.as_posix() for name in merged for parent in Path(name).parents}
        return sorted(
            name
            for path in found
            if (name := path.relative_to(release).as_posix())
            not in (folders if path.is_dir() and not path.is_symlink() else merged)
        )

    def left_before_seal(self) -> bool:
        """Whether a stage before the seal has work left."""
        return any(self.left(job) for job in self.jobs.values() if job.stage != SEAL)

    def _seal(self) -> str:
        """Put the merged frames in the release directory and everything that explains them in the archive.

        Returns:
            What to tell the user once the seal is marked as finished.
        """
        from gwmock.cli.seal import file_sha256, read_sums, seal_release
        from gwmock.cli.simulate_utils import _set_aside

        self._check_seal()
        release, archive = self._release_paths()
        if self._is_reserved(release, archive):
            _set_aside(archive)
        withheld, staged = self.directory / "withheld", self.directory / "sealing" / archive.name
        for directory in (withheld, staged.parent):
            shutil.rmtree(directory, ignore_errors=True)
        if self._is_sealed(release, archive):
            listed = self._sums_of_a_stopped_seal(release, archive) or {}
            for name in self._merged_files():
                if not (release / name).is_file() or file_sha256(release / name) != listed[name]:
                    raise PipelineError(
                        f"{release / name} has changed since the seal that was stopped wrote its checksum. Move "
                        f"{release} and {archive} away to seal again."
                    )
            return f"Publish {release}. Keep {archive.name} back until the reveal."
        for file in release.glob(".*"):
            if _UNFINISHED_SUMS.fullmatch(file.name):
                file.unlink()
        records = self._stage_records(withheld / "records")
        aside = next(
            path
            for number in itertools.count(1)
            if not os.path.lexists(path := release.with_name(f"{release.name}.interrupted-{number}"))
        )
        merged = self._merged_files()
        noted = {network: self._noted(MERGE, network) for network in self.strains}
        for name, source in merged.items():
            network = name.partition("/")[0]
            self._refuse_changed(source.with_suffix(".metadata.yaml"), noted[network], f"the merge of '{network}'")
            if source.is_symlink() or not source.is_file():  # some versions of Python link to what a link leads to
                self._refuse_changed(source, noted[network], f"the merge of '{network}'")
        for name, source in merged.items():
            _clear_for(source, release / name, aside / name)
            _link(source, release / name)
            record = source.with_suffix(".metadata.yaml")
            _link(record, withheld / "strain-records" / Path(name).with_suffix(".metadata.yaml"))
        _write(self._begun(SEAL), {"task": SEAL})
        result = seal_release(
            release,
            [self.config, *records, withheld / "strain-records", self.directory / "events"],
            staged,
            overwrite=True,  # only the checksum file of a seal that was stopped: another was refused above
        )
        listed = read_sums(result.sums_file)  # rather than reading every frame once more
        try:
            for name, source in merged.items():
                network = name.partition("/")[0]
                self._refuse_changed(source, noted[network], f"the merge of '{network}'", digest=listed[name])
        except PipelineError:
            result.sums_file.unlink()
            raise
        _put_in_place(staged, archive)
        shutil.rmtree(withheld)
        shutil.rmtree(staged.parent, ignore_errors=True)
        return (
            f"Sealed {len(result.withheld_files)} withheld file(s) into {archive} (SHA-256 "
            f"{result.archive_sha256}).\nPublish {release}, which holds {len(result.public_files)} frames and "
            f"{result.sums_file.name}. Keep {archive.name} back until the reveal."
        )

    # ----- running

    def run_here(self) -> None:
        """Run what is left of every job, one task after another."""
        with self._alone():
            self._check_state()
            self._start()
            for job in self.jobs.values():
                for index in self.left(job):
                    task = job.task(index)
                    typer.echo(f"{task}...")
                    try:
                        self.run_task(task)
                    except typer.Exit as error:  # what a failed simulation raises, having logged why
                        raise PipelineError(
                            f"{task} failed. Give the same command again to go on from there."
                        ) from error
        typer.echo("Everything has finished.")

    @contextlib.contextmanager
    def _alone(self) -> Iterator[None]:
        """Keep two commands from working on one pipeline."""
        with _locked(self.directory / "lock", f"Another 'gwmock run' is working in {self.directory}."):
            self._refuse_running_jobs()
            # Only here: a task run by hand could remove the note of jobs that were submitted since it looked.
            self._submission_file.unlink(missing_ok=True)
            yield

    def show(self, *, local: bool) -> None:
        """Write the scripts of the jobs that are left, where nothing submits them, and list all jobs in order."""
        self._check_state()
        self._check_seal()
        self._check_merged()
        for job in self.jobs.values():
            left = len(self.left(job))
            tasks = f"{left} task{'s' if left != 1 else ''}" if left else "finished"
            done = f" ({len(job.indices) - left} of {len(job.indices)} finished)" if 0 < left < len(job.indices) else ""
            after = f", after {', '.join(job.needs)}" if job.needs else ""
            typer.echo(f"{job.name}: {tasks}{done}{after}")
        if local or self.scheduler is None:
            typer.echo("They would run here, one after another.")
            return
        directory = self.directory / "dry-run"
        shutil.rmtree(directory, ignore_errors=True)
        self._write_scripts(directory)
        typer.echo(f"The scripts are in {directory}. Nothing was submitted.")

    def submit(self) -> None:
        """Submit what is left, each job waiting for the ones it needs."""
        with self._alone():
            self._check_state()
            if not any(self.left(job) for job in self.jobs.values()):
                typer.echo("Everything has finished.")
                return
            self._check_scheduler()
            self._start()
            jobs_directory = self.directory / "jobs"
            number = 1 + max((int(path.name) for path in jobs_directory.glob("[0-9]*")), default=0)
            directory = jobs_directory / f"{number:04d}"
            scripts = self._write_scripts(directory)
            tasks = sum(len(self.left(job)) for job in self.jobs.values())
            if self.scheduler == "slurm":
                self._submit_slurm(scripts, directory)
            else:
                self._submit_condor(directory)
        typer.echo(f"Submitted {len(scripts)} job(s) with {tasks} task(s) in all. Their logs are in {directory}.")
        typer.echo("When they have ended, give the same command again: it submits whatever has not finished.")

    # ----- schedulers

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


@contextlib.contextmanager
def _locked(file: Path, message: str) -> Iterator[None]:
    """Hold the lock *file*, which is free again when its process ends, or refuse with *message*."""
    try:
        import fcntl
    except ImportError:  # Windows
        logger.warning("This system has no file locks, so nothing stops two commands from working at the same time.")
        yield
        return

    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError(message) from None
        except OSError as error:  # a file system without locks must not stop the jobs
            logger.warning("%s could not be locked: %s", file, error)
        yield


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


def _state_files(record: Path) -> list[Path]:
    """The files beside a stream's record that hold the arrays of its state."""
    if not record.name.endswith(".metadata.json") or _digest(record) is None:
        return []
    state = json.loads(record.read_text(encoding="utf-8")).get("pre_batch_state") or {}
    return [
        record.with_name(value["file"])
        for value in state.values()
        if isinstance(value, dict) and value.get("_external_file")
    ]


def _digest(file: Path) -> str | None:
    """The SHA-256 of a file, or None if there is no regular file: what a link leads to is not the pipeline's."""
    from gwmock.cli.seal import file_sha256

    return file_sha256(file) if file.is_file() and not file.is_symlink() else None


def _put_in_place(staged: Path, archive: Path) -> None:
    """Move the finished archive to where it is asked for, complete or not at all, and never over another file."""
    archive.parent.mkdir(parents=True, exist_ok=True)
    exists = f"{archive} exists already. Move it, or give another 'archive' under 'seal'."
    try:
        os.link(staged, archive)
    except FileExistsError:
        raise PipelineError(exists) from None
    except OSError:  # another file system, or one without links
        # mkstemp makes it readable by its owner alone, from before the first byte.
        descriptor, name = tempfile.mkstemp(prefix=f".{archive.name}.", suffix=".tmp", dir=archive.parent)
        try:
            with staged.open("rb") as source, os.fdopen(descriptor, "wb") as copy:
                shutil.copyfileobj(source, copy)
            try:
                os.link(name, archive)
            except FileExistsError:
                raise
            except OSError:  # no links at all: take the name first, which fails if it is taken
                os.close(os.open(archive, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
                os.replace(name, archive)
        except FileExistsError:
            raise PipelineError(exists) from None
        finally:
            Path(name).unlink(missing_ok=True)


def _clear_for(source: Path, target: Path, aside: Path) -> None:
    """Make way for *source* at *target* in the release directory, which a seal that was stopped may have filled.

    Anything there but the same bytes is moved to *aside*, out of what will be published.
    """
    if not os.path.lexists(target):
        return
    if target.is_file() and not target.is_symlink() and filecmp.cmp(source, target, shallow=False):
        target.unlink()
        return
    aside.parent.mkdir(parents=True, exist_ok=True)
    target.rename(aside)
    logger.warning("Moved %s, which is not the merged frame, to %s.", target, aside)


def _link(source: Path, target: Path) -> None:
    """Put *source* at *target* without using space twice where the file system allows it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
