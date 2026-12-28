"""The metadata record of a batch: its configuration, seeds, versions and output files."""

from __future__ import annotations

import copy
import json
import logging
import platform
import re
import shutil
import subprocess
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
from gwmock_noise import SimulationResult

from gwmock.cli.adapter_orchestration import AdapterOrchestrationResult, AdapterOrchestrator
from gwmock.cli.utils.config import OrchestrationConfig, SimulatorConfig, resolve_class_path
from gwmock.cli.utils.environment import capture_environment
from gwmock.cli.utils.hash import compute_content_hash, compute_file_hash
from gwmock.cli.utils.index_contents import (
    update_glitch_index,
    update_metadata_index,
    update_signal_index,
)
from gwmock.cli.utils.metadata import (
    PRIVATE_REFERENCE_KEY,
    embed_metadata_record,
    private_metadata_path,
    private_reference,
    save_metadata_record,
    split_metadata_record,
    write_private_metadata,
)
from gwmock.cli.utils.simulation_plan import (
    SimulationBatch,
    create_batch_metadata,
)
from gwmock.simulator.base import Simulator
from gwmock.utils.template import expand_template_variables

logger = logging.getLogger("gwmock")

# A full git commit SHA (SHA-1): the only revision form that immutably pins a
# downloaded dataset. Branches, tags, and None can all move upstream.
_COMMIT_SHA_RE = re.compile(r"[0-9a-f]{40}")


def _backend_path_from_object(obj: Any) -> str:
    """Return a stable ``module:qualname`` identifier for an object or class."""
    cls = obj if isinstance(obj, type) else type(obj)
    return f"{cls.__module__}:{cls.__qualname__}"


def _flatten_to_strings(value: Any) -> list[str]:
    """Flatten template-expanded values into a simple ordered list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, np.ndarray):
        return [str(item) for item in value.flatten().tolist()]
    if isinstance(value, (list, tuple)):
        flattened: list[str] = []
        for item in value:
            flattened.extend(_flatten_to_strings(item))
        return flattened
    return [str(value)]


def _to_path_string(path: Path, working_directory: str | None) -> str:
    """Prefer working-directory-relative paths for portable metadata."""
    if working_directory:
        base = Path(working_directory)
        try:
            return str(path.relative_to(base))
        except ValueError:
            return str(path)
    return str(path)


def _to_plain_number(value: Any) -> float | int | None:
    """Convert quantities and numpy scalars to native numbers."""
    if value is None:
        return None
    if hasattr(value, "value"):
        value = value.value
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return int(value) if float(value).is_integer() else float(value)
    return value


def _get_host_metadata() -> dict[str, Any]:
    """Collect the host fingerprint a metadata record carries, read on the machine writing it.

    ``cpu_model`` is what a bit-for-bit reproduction needs: two processor models of one architecture
    can differ in the last bit of some samples. ``hostname`` names the machine, so a split record keeps
    it in the private details file only (see :func:`~gwmock.cli.utils.metadata.shareable_host`).
    """
    from gwmock.cli.utils.environment import cpu_model, hostname  # noqa: PLC0415

    git_sha = _get_distribution_git_sha() or _get_source_tree_git_sha()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine() or "unknown",
        "cpu_model": cpu_model(),
        "hostname": hostname(),
        "git_sha": git_sha,
    }


def _get_distribution_git_sha() -> str | None:
    """Return the gwmock distribution VCS commit hash when explicitly available."""
    try:
        distribution = importlib_metadata.distribution("gwmock")
    except importlib_metadata.PackageNotFoundError:
        return None
    except Exception:
        return None

    for source in (distribution.read_text("direct_url.json"), distribution.metadata.get("Direct-URL")):
        git_sha = _extract_git_sha_from_direct_url(source)
        if git_sha is not None:
            return git_sha
    return None


def _get_source_tree_git_sha() -> str | None:
    """Return the working-tree git commit for a source checkout, else ``None``.

    Complements :func:`_get_distribution_git_sha`: editable/source installs carry no
    PEP 610 VCS metadata, so read the commit directly from the repository that
    contains this module. A ``-dirty`` suffix marks an uncommitted working tree, so a
    downstream lineage system can tell the output was not built from a clean commit.
    Returns ``None`` when git is unavailable or the source is not a repository (e.g. a
    released wheel unpacked into site-packages).
    """
    git_exe = shutil.which("git")
    if git_exe is None:
        return None
    repo_dir = str(Path(__file__).resolve().parent)
    try:
        head = subprocess.run(  # noqa: S603
            [git_exe, "-C", repo_dir, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if head.returncode != 0 or not head.stdout.strip():
            return None
        sha = head.stdout.strip()
        status = subprocess.run(  # noqa: S603
            [git_exe, "-C", repo_dir, "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if status.returncode == 0 and status.stdout.strip():
            sha = f"{sha}-dirty"
        return sha
    except (OSError, subprocess.SubprocessError):
        return None


def _extract_git_sha_from_direct_url(direct_url: str | None) -> str | None:
    """Parse a commit hash from PEP 610 Direct URL metadata content."""
    if not direct_url:
        return None
    try:
        payload = json.loads(direct_url)
    except (TypeError, json.JSONDecodeError):
        return None
    vcs_info = payload.get("vcs_info")
    if not isinstance(vcs_info, dict):
        return None
    commit_id = vcs_info.get("commit_id")
    if isinstance(commit_id, str):
        commit_id = commit_id.strip()
        return commit_id or None
    return None


def _build_config_payload(batch: SimulationBatch, simulator: Simulator) -> dict[str, Any]:
    """Build the resolved config snapshot stored in metadata."""
    base_payload = (
        copy.deepcopy(batch.config_payload)
        if batch.config_payload is not None
        else {
            "globals": batch.globals_config.model_dump(by_alias=True, exclude_none=True),
        }
    )

    if isinstance(batch.simulator_config, OrchestrationConfig):
        base_payload["orchestration"] = batch.simulator_config.model_dump(by_alias=True, exclude_none=True)
    else:
        simulators = base_payload.setdefault("simulators", {})
        simulators[batch.simulator_name] = batch.simulator_config.model_dump(by_alias=True, exclude_none=True)

    return cast(dict[str, Any], expand_template_variables(base_payload, simulator))


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> None:
    """Recursively merge ``override`` into ``base`` in place.

    Nested mappings merge key-by-key; every other value (including lists)
    replaces wholesale, so a resolved ``glitches`` list supersedes the input
    one rather than being concatenated with it.
    """
    for key, value in override.items():
        existing = base.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            _deep_merge(existing, value)
        else:
            base[key] = value


def _unresolved_external_inputs(fragment: dict[str, Any]) -> list[str]:
    """Return labels for resolved entries not pinned to an immutable version.

    A glitch entry that carries a ``revision`` key names a dataset-backed model.
    It is only reproducible when that revision is a full commit SHA: ``None``
    means resolution failed (e.g. an offline Hub with no cache), and a symbolic
    ref such as a branch or tag (``"main"``) still moves upstream. Both are
    reported as unresolved so the run is marked non-replayable.

    A glitch entry whose ``psd_file`` or ``population_file`` is still an ``http(s)`` URL is
    unresolved too: a replay fetches the URL again, and nothing records the bytes the run read. A
    population entry keeps its URL, because its pinned digest covers the URL as written.
    """
    from gwmock.noise.adapter import _REMOTE_GLITCH_FILE_KEYS, _is_remote_url  # noqa: PLC0415

    unresolved: list[str] = []
    noise_arguments = fragment.get("noise", {}).get("arguments", {})
    for entry in noise_arguments.get("glitches", []) or []:
        if not isinstance(entry, dict):
            continue
        if ("revision" in entry and not _is_pinned_revision(entry["revision"])) or any(
            _is_remote_url(entry.get(key)) for key in _REMOTE_GLITCH_FILE_KEYS
        ):
            unresolved.append(f"glitch:{entry.get('kind', 'unknown')}")
    return unresolved


def _is_pinned_revision(revision: Any) -> bool:
    """Return whether a dataset revision is an immutable full commit SHA.

    A 40-character hex string is a git commit SHA and cannot move; anything else
    — ``None`` or a symbolic ref like a branch or tag — can point at different
    content later, so it does not pin the run.
    """
    return isinstance(revision, str) and _COMMIT_SHA_RE.fullmatch(revision) is not None


def _build_resolved_config(
    simulator: Simulator,
    input_payload: dict[str, Any],
) -> tuple[dict[str, Any] | None, bool]:
    """Build the fully-resolved, replayable config for this batch.

    Overlays each adapter's runtime-resolved values (e.g. a pinned dataset
    revision) onto the template-expanded input config. Returns
    ``(resolved_payload, replayable)`` — ``resolved_payload`` is ``None`` when
    nothing needed resolving (a purely parametric run), and ``replayable`` is
    ``False`` when a declared external-mutable input could not be pinned.
    """
    resolved_config_fn = getattr(simulator, "resolved_config", None)
    if not callable(resolved_config_fn):
        return None, True
    fragment = cast(dict[str, Any], resolved_config_fn())
    if not fragment:
        return None, True

    orchestration = input_payload.get("orchestration")
    if not isinstance(orchestration, dict):
        return None, True

    unresolved = _unresolved_external_inputs(fragment)
    if unresolved:
        logger.warning(
            "Could not pin external-mutable input(s) %s to an immutable version; "
            "this run's metadata is marked non-replayable and is not bit-reproducible.",
            ", ".join(unresolved),
        )

    resolved_payload = copy.deepcopy(input_payload)
    _deep_merge(resolved_payload["orchestration"], fragment)
    return resolved_payload, not unresolved


def _resolve_seed(simulator: Simulator, batch: SimulationBatch) -> int | None:
    """Resolve the top-level seed recorded for this batch."""
    if isinstance(simulator, AdapterOrchestrator):
        seed = simulator.noise_arguments.get("seed")
        return int(seed) if seed is not None else None

    seed = getattr(simulator, "seed", None)
    if seed is not None:
        return int(seed)

    global_seed = batch.globals_config.simulator_arguments.get("seed")
    if global_seed is not None:
        return int(global_seed)

    local_seed = getattr(batch.simulator_config, "arguments", {}).get("seed")
    return int(local_seed) if local_seed is not None else None


def _resolve_segment_seeds(simulator: Simulator, batch: SimulationBatch, seed: int | None) -> list[int]:
    """Resolve per-segment seeds for this batch."""
    if seed is None:
        return []
    if isinstance(simulator, AdapterOrchestrator):
        return simulator.segment_seeds()
    return [seed + batch.batch_index]


def _build_population_section(simulator: Simulator, batch: SimulationBatch) -> dict[str, Any] | None:
    """Build the population section for the metadata schema."""
    simulator_metadata = simulator.metadata
    if isinstance(simulator, AdapterOrchestrator):
        population_config = cast(OrchestrationConfig, batch.simulator_config).population
        if population_config is None:
            return None
        return {
            "backend": population_config.backend,
            "source_type": simulator_metadata["orchestration"]["source_type"],
            "n_events": len(simulator._population_events),
            "events_sha256": simulator.events_digest,
            "parameter_names": list(simulator._population_events[0].keys()) if simulator._population_events else [],
            "metadata": simulator_metadata["orchestration"]["population"]["metadata"],
            "part": simulator.part_record(),
        }

    signal_metadata = simulator_metadata.get("signal", {}).get("arguments", {})
    source_type = signal_metadata.get("source_type")
    return {
        "backend": resolve_class_path(cast(SimulatorConfig, batch.simulator_config).class_, batch.simulator_name),
        "source_type": source_type,
        "n_events": None,
        "parameter_names": [],
        "metadata": {},
    }


def _build_signal_section(simulator: Simulator, batch: SimulationBatch) -> dict[str, Any] | None:
    """Build the signal section for the metadata schema."""
    simulator_metadata = simulator.metadata
    if isinstance(simulator, AdapterOrchestrator):
        if cast(OrchestrationConfig, batch.simulator_config).signal is None or simulator.signal_adapter is None:
            return None
        return {
            "backend": _backend_path_from_object(simulator.signal_adapter._backend),
            "waveform_model": simulator.waveform_model,
            "detector_network": list(simulator.detectors),
            # Source parameters of the signals that merge in this batch's frame(s),
            # in injection order (empty for stationary/SGWB segments). This makes each
            # frame self-describing and backs the signal->frame lookup.
            "injections": list(simulator_metadata["orchestration"]["signal"].get("injections", [])),
            # What the run's gaps did to the injected signals: events that fell wholly inside one
            # and are in no frame, and content a gap swallowed from a signal that crosses it. Both
            # empty for a contiguous run.
            "gap_excluded_injections": list(
                simulator_metadata["orchestration"]["signal"].get("gap_excluded_injections", [])
            ),
            "gap_discarded_injections": list(
                simulator_metadata["orchestration"]["signal"].get("gap_discarded_injections", [])
            ),
            "metadata": simulator_metadata["orchestration"]["signal"],
        }

    signal_metadata = simulator_metadata.get("signal", {}).get("arguments", {})
    detectors = signal_metadata.get("detectors", getattr(simulator, "detectors", []))
    return {
        "backend": resolve_class_path(cast(SimulatorConfig, batch.simulator_config).class_, batch.simulator_name),
        "waveform_model": signal_metadata.get("waveform_model"),
        "detector_network": [str(detector) for detector in detectors],
        "metadata": simulator_metadata,
    }


def _build_noise_section(simulator: Simulator, batch: SimulationBatch) -> dict[str, Any] | None:
    """Build the noise section for the metadata schema."""
    simulator_metadata = simulator.metadata
    if isinstance(simulator, AdapterOrchestrator):
        if cast(OrchestrationConfig, batch.simulator_config).noise is None or simulator.noise_adapter is None:
            return None
        psd_value = simulator.noise_arguments.get("psd_file")
        if psd_value is None and simulator.noise_arguments.get("psd_files"):
            psd_value = "multiple"
        return {
            "backend": _backend_path_from_object(simulator.noise_adapter.backend),
            "psd": None if psd_value is None else str(psd_value),
            # Every glitch this batch's noise output(s) carry, in time order -- the counterpart
            # of `signal.injections`, and what backs the glitch->frame lookup. Empty for a run
            # without glitches.
            "glitch_injections": list(simulator_metadata["orchestration"]["noise"].get("glitch_injections") or []),
            "metadata": simulator_metadata["orchestration"]["noise"],
        }

    noise_metadata = simulator_metadata.get("colored_noise", {}).get("arguments", {})
    return {
        "backend": resolve_class_path(cast(SimulatorConfig, batch.simulator_config).class_, batch.simulator_name),
        "psd": noise_metadata.get("psd_file"),
        "metadata": simulator_metadata,
    }


class _OutputArtifact(NamedTuple):
    """One generated file and the descriptor the metadata record holds it under.

    The two travel together because the descriptor's hashes cannot be filled in when it is built.
    They are taken after the record, when embedding is on, has been embedded in the artifact --
    embedding changes the container bytes -- and the path the digest is read from has to be the one
    the descriptor names, not a path re-derived from the string it stores.
    """

    path: Path
    record: dict[str, Any]


def _duty_cycle_output_records(
    simulator: Simulator, batch_data: AdapterOrchestrationResult, working_directory: str | None
) -> list[_OutputArtifact]:
    """Descriptors of a batch's state-vector files and, in the batch that wrote them, the run's segment files."""
    output_records: list[_OutputArtifact] = []
    orchestrator = cast(AdapterOrchestrator, simulator)
    if batch_data.duty_cycle_paths:
        channels = orchestrator.duty_cycle_channels()
        for detector, output_path in batch_data.duty_cycle_paths.items():
            output_records.append(
                _OutputArtifact(
                    output_path,
                    {
                        "kind": "duty-cycle",
                        "path": _to_path_string(output_path, working_directory),
                        "channels": [channels[detector]],
                        "t0": _to_plain_number(orchestrator.start_time),
                        "duration": _to_plain_number(orchestrator.duration),
                    },
                )
            )
    for output_path in batch_data.duty_cycle_segment_paths:
        output_records.append(
            _OutputArtifact(
                output_path,
                {
                    "kind": "duty-cycle-segments",
                    "path": _to_path_string(output_path, working_directory),
                    "channels": [],
                },
            )
        )
    return output_records


def _build_output_records(
    simulator: Simulator,
    batch: SimulationBatch,
    batch_data: object,
    output_files: list[Path],
) -> list[_OutputArtifact]:
    """Build output descriptors for the versioned metadata schema, without their hashes.

    See :func:`_hash_output_records` for why the hashes are absent here.
    """
    working_directory = batch.globals_config.working_directory
    output_records: list[_OutputArtifact] = []

    if isinstance(batch_data, AdapterOrchestrationResult):
        orchestrator = cast(AdapterOrchestrator, simulator)
        signal_config = cast(OrchestrationConfig, batch.simulator_config).signal
        if signal_config is not None and batch_data.signal_segment is not None:
            signal_files = _resolve_output_paths(
                file_name_template=signal_config.output.file_name,
                simulator=simulator,
                output_directory=orchestrator.signal_output_directory(),
            )
            file_channels = orchestrator.signal_file_channels(
                signal_config.output.arguments.get("channel"), len(signal_files)
            )
            for output_file, channels_in_file in zip(signal_files, file_channels, strict=True):
                output_records.append(
                    _OutputArtifact(
                        output_file,
                        {
                            "kind": "signal",
                            "path": _to_path_string(output_file, working_directory),
                            "channels": channels_in_file,
                            "t0": _to_plain_number(batch_data.signal_segment.start_time),
                            "duration": _to_plain_number(batch_data.signal_segment.duration),
                        },
                    )
                )

        if batch_data.noise_result is not None:
            noise_output_config = batch_data.noise_result.config.output
            for detector, output_path in batch_data.noise_result.output_paths.items():
                if noise_output_config.channels and detector in noise_output_config.channels:
                    channel_id = noise_output_config.channels[detector]
                else:
                    channel_id = f"{detector}:{noise_output_config.channel}"
                output_records.append(
                    _OutputArtifact(
                        output_path,
                        {
                            "kind": "noise",
                            "path": _to_path_string(output_path, working_directory),
                            "channels": [channel_id],
                            "t0": _to_plain_number(orchestrator.start_time),
                            "duration": _to_plain_number(orchestrator.duration),
                        },
                    )
                )

        output_records.extend(_duty_cycle_output_records(simulator, batch_data, working_directory))
        return output_records

    if isinstance(batch_data, SimulationResult):
        channel_prefix = str(getattr(simulator, "_active_channel_prefix", "MOCK"))
        for detector, output_path in batch_data.output_paths.items():
            output_records.append(
                _OutputArtifact(
                    output_path,
                    {
                        "kind": batch.simulator_name,
                        "path": _to_path_string(output_path, working_directory),
                        "channels": [f"{detector}:{channel_prefix}"],
                        "t0": _to_plain_number(getattr(simulator, "start_time", None)),
                        "duration": _to_plain_number(getattr(simulator, "duration", None)),
                    },
                )
            )
        return output_records

    expanded_arguments = expand_template_variables(
        cast(SimulatorConfig, batch.simulator_config).output.arguments or {}, simulator
    )
    channels = _flatten_to_strings(expanded_arguments.get("channel"))
    for index, output_file in enumerate(output_files):
        output_records.append(
            _OutputArtifact(
                output_file,
                {
                    "kind": batch.simulator_name,
                    "path": _to_path_string(output_file, working_directory),
                    "channels": channels[index : index + 1] if channels else [],
                    "t0": _to_plain_number(getattr(batch_data, "start_time", getattr(simulator, "start_time", None))),
                    "duration": _to_plain_number(getattr(batch_data, "duration", getattr(simulator, "duration", None))),
                },
            )
        )
    return output_records


def _hash_output_records(output_records: list[_OutputArtifact]) -> None:
    """Fill in each descriptor's hashes, from the artifact as it now stands on disk.

    Separate from :func:`_build_output_records`, and called later, because the run may embed its
    metadata record in the artifacts between the two (it does unless ``globals.metadata.embed`` is
    false), and the hashes must describe the final bytes either way: hashing first would record the digest of a
    file that is never published, and `gwmock validate` would then report a byte mismatch for every
    output of every run.

    Args:
        output_records: The artifacts and their descriptors, mutated in place.
    """
    for artifact in output_records:
        artifact.record["sha256"] = compute_file_hash(artifact.path)
        artifact.record["content_sha256"] = compute_content_hash(artifact.path)


def _includes_injection_parameters(batch: SimulationBatch) -> bool:
    """Return whether this batch's run asked for its injection parameters in its data files.

    False for anything but an orchestration config, which is the only schema carrying the flag --
    and the only one that has injection parameters to withhold.

    Args:
        batch: The batch being recorded.

    Returns:
        Whether the source parameters may be embedded in the outputs.
    """
    if isinstance(batch.simulator_config, OrchestrationConfig):
        return bool(batch.simulator_config.include_injection_parameters)
    return False


def save_batch_metadata(
    simulator: Simulator,
    batch: SimulationBatch,
    metadata_directory: Path,
    batch_data: object,
    output_files: list[Path],
    pre_batch_state: dict[str, Any] | None = None,
) -> None:
    """Save batch metadata including pre-batch simulator state and all output files.

    The metadata file uses batch-indexed naming ({simulator_name}-{batch_index}.metadata.yaml)
    to provide a single source of truth for all outputs from that batch. This handles
    cases where a single batch generates multiple output files (e.g., one per detector).

    An index file is also maintained to enable quick lookup of metadata for a given data file.

    Args:
        simulator: Simulator instance
        batch: SimulationBatch
        metadata_directory: Directory to save metadata
        batch_data: Generated batch artifact used to derive output provenance
        output_files: List of Path objects for all output files generated by this batch
        pre_batch_state: State of simulator before batch generation (for reproducibility).
                        If None, uses current simulator state.
    """
    metadata_directory.mkdir(parents=True, exist_ok=True)

    # Use provided pre_batch_state or current simulator state
    state_to_save = pre_batch_state if pre_batch_state is not None else simulator.state

    seed = _resolve_seed(simulator, batch)
    config_payload = _build_config_payload(batch, simulator)
    resolved_config, replayable = _build_resolved_config(simulator, config_payload)
    output_records = _build_output_records(simulator, batch, batch_data, output_files)
    metadata = create_batch_metadata(
        simulator_name=batch.simulator_name,
        batch_index=batch.batch_index,
        simulator_config=batch.simulator_config,
        globals_config=batch.globals_config,
        simulator_metadata=simulator.metadata,
        pre_batch_state=state_to_save,
        source=batch.source,
        author=batch.author,
        email=batch.email,
        config_payload=config_payload,
        resolved_config=resolved_config,
        replayable=replayable,
        config_sha256=batch.config_sha256,
        seed=seed,
        segment_seeds=_resolve_segment_seeds(simulator, batch, seed),
        population=_build_population_section(simulator, batch),
        signal=_build_signal_section(simulator, batch),
        noise=_build_noise_section(simulator, batch),
        outputs=[artifact.record for artifact in output_records],
        host=_get_host_metadata(),
        environment=capture_environment(),
    )

    # Add output files to metadata for easy discovery
    # Store just the file names, not full paths
    metadata["output_files"] = [f.name for f in output_files]

    metadata_file_name = f"{batch.simulator_name}-{batch.batch_index}.metadata.json"
    metadata_file = metadata_directory / metadata_file_name

    # Split before anything is embedded or indexed: the record that travels with the data -- the
    # sidecar under its usual name, the copy inside each output and the indexes -- is the shareable
    # one, and the user name, host name, kernel build and absolute paths go to a private file beside
    # it. Written first, because the shareable record names it by its SHA-256. With the split off,
    # `record` is the complete record and nothing below differs from a run before the split existed.
    record = metadata
    if batch.globals_config.split_metadata:
        parts = split_metadata_record(
            metadata,
            base_directory=Path(batch.globals_config.working_directory or ".").absolute(),
            record_file_name=metadata_file_name,
        )
        private_file = private_metadata_path(metadata_file)
        digest = write_private_metadata(parts.private, private_file)
        record = parts.shareable
        record[PRIVATE_REFERENCE_KEY] = private_reference(private_file, digest)

    # Unless the run turned it off (`globals.metadata.embed: false`), embed the record in the
    # artifacts it describes, so a file handed to another pipeline says which run wrote it. The
    # embedded copy is this same record, not a second construction that could disagree with the
    # sidecar, and it withholds the injection parameters unless this run asked for them. Before the
    # hashes below, because it changes the container bytes. With embedding off, the outputs carry
    # no record at all.
    if batch.globals_config.embed_metadata:
        include_injection_parameters = _includes_injection_parameters(batch)
        for output_file in output_files:
            embed_metadata_record(
                output_file,
                record,
                include_injection_parameters=include_injection_parameters,
            )

    # Compute and add file hashes for integrity checking. Two hashes are kept:
    #   * file_hashes    -- raw container bytes (exact-file integrity)
    #   * content_hashes -- decoded scientific content, stable across write-time
    #                       and frame-library version (reproducibility check)
    _hash_output_records(output_records)
    if record is metadata:
        record["outputs"] = [artifact.record for artifact in output_records]
    else:
        # The shareable descriptors are copies (a path outside the working directory was reduced to
        # its name), so the digests just taken are carried across to them in order.
        for descriptor, artifact in zip(record["outputs"], output_records, strict=True):
            descriptor["sha256"] = artifact.record["sha256"]
            descriptor["content_sha256"] = artifact.record["content_sha256"]
    file_hashes = {}
    content_hashes = {}
    for output_file in output_files:
        try:
            file_hash = compute_file_hash(output_file)
            file_hashes[output_file.name] = file_hash
            logger.debug("Compute hash for %s: %s", output_file.name, file_hash)
        except OSError as e:
            logger.warning("Failed to compute hash for %s: %s", output_file.name, e)
            # Continue without failing - metadata is still useful
        content_hash = compute_content_hash(output_file)
        if content_hash is not None:
            content_hashes[output_file.name] = content_hash

    record["file_hashes"] = file_hashes
    record["content_hashes"] = content_hashes

    logger.debug("Saving batch metadata to %s with %d output files", metadata_file, len(output_files))

    save_metadata_record(metadata=record, metadata_file=metadata_file)

    # Update the metadata index for quick lookup
    update_metadata_index(metadata_directory, output_files, metadata_file_name)

    # Update the truth indexes (event id -> containing frame file(s)) for event->frame lookup.
    # One per producer: signals into `signal_index.yaml`, glitches into `glitch_index.yaml`. A
    # batch that injected neither writes neither. Built from the shareable record, so an index
    # written during the run is the one `gwmock reindex` rebuilds from the records on disk.
    update_signal_index(metadata_directory, record, metadata_file_name)
    update_glitch_index(metadata_directory, record, metadata_file_name)


def _resolve_output_paths(
    file_name_template: str | list[str], simulator: Simulator, output_directory: Path
) -> list[Path]:
    """Resolve one or more concrete output paths for a template."""
    output_files = expand_template_variables(value=file_name_template, simulator_instance=simulator)
    if isinstance(output_files, str):
        return [output_directory / Path(output_files)]
    return [output_directory / Path(str(f)) for f in np.array(output_files).flatten()]
