"""
Utilities for executing simulation plans via CLI.
"""

from __future__ import annotations

import atexit
import copy
import gc
import logging
import signal
import time
from collections.abc import Callable, Iterable
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import numpy as np
from gwmock_noise import SimulationResult
from tqdm import tqdm

from gwmock.cli.adapter_orchestration import AdapterOrchestrationResult, AdapterOrchestrator
from gwmock.cli.utils.batch_record import (
    _build_noise_section,
    _build_resolved_config,
    _deep_merge,
    _extract_git_sha_from_direct_url,
    _flatten_to_strings,
    _get_distribution_git_sha,
    _get_host_metadata,
    _get_source_tree_git_sha,
    _resolve_output_paths,
    _resolve_seed,
    _to_path_string,
    _to_plain_number,
    _unresolved_external_inputs,
    save_batch_metadata,
)
from gwmock.cli.utils.checkpoint import (
    CheckpointManager,
    package_versions,
    report_unverified_inputs,
    require_matching_config,
    resume_tail,
    run_fingerprint,
    spilled_tail_files,
)
from gwmock.cli.utils.config import OrchestrationConfig, SimulatorConfig, resolve_class_path
from gwmock.cli.utils.index_contents import (
    IndexRebuildError,
    PartialIndexRebuildError,
    RebuiltIndex,
    RebuiltSignalIndex,
    SignalIndexRebuildError,
    _set_aside,
    rebuild_glitch_index,
    rebuild_signal_index,
    rebuild_truth_indexes,
    restore_indexes,
    update_glitch_index,
    update_metadata_index,
    update_signal_index,
)
from gwmock.cli.utils.index_file import (
    _INDEX_RENAME_BACKOFF_SECONDS,
    INDEX_FILE_NAMES,
    INDEX_LOCK_SUFFIX,
    METADATA_INDEX_FILE_NAME,
    IndexDigestNotRecordedError,
    StaleIndexReadError,
    _DirectoryFlush,
    _exclusive_index_lock,
    _fsync_directory,
    _index_lock_file,
    _note_flush_outcome,
    _recorded_digest,
    _warn_unlocked_once,
)
from gwmock.cli.utils.metadata import private_metadata_path
from gwmock.cli.utils.resume import (
    _batch_outputs_present,
    _check_resume_versions,
    _FirstFiles,
    _referenced_population_files,
    _resolved_projection_effects,
    reconcile_completed_batches,
    restore_batch_state,
)
from gwmock.cli.utils.simulation_plan import (
    SimulationBatch,
    SimulationPlan,
)
from gwmock.cli.utils.utils import handle_signal
from gwmock.mixin.time_series import TimeSeriesMixin
from gwmock.simulator.base import Simulator
from gwmock.utils.errors import DeterministicRefusalError
from gwmock.utils.template import expand_template_variables

#: What this module defines, and what others import from here although it now lives in one of the modules above.
__all__ = [
    "INDEX_FILE_NAMES",
    "INDEX_LOCK_SUFFIX",
    "METADATA_INDEX_FILE_NAME",
    "_INDEX_RENAME_BACKOFF_SECONDS",
    "IndexDigestNotRecordedError",
    "IndexRebuildError",
    "PartialIndexRebuildError",
    "RebuiltIndex",
    "RebuiltSignalIndex",
    "SignalIndexRebuildError",
    "StaleIndexReadError",
    "_DirectoryFlush",
    "_FirstFiles",
    "_batch_outputs_present",
    "_build_noise_section",
    "_build_resolved_config",
    "_deep_merge",
    "_exclusive_index_lock",
    "_extract_git_sha_from_direct_url",
    "_flatten_to_strings",
    "_fsync_directory",
    "_get_distribution_git_sha",
    "_get_host_metadata",
    "_get_source_tree_git_sha",
    "_index_lock_file",
    "_note_flush_outcome",
    "_recorded_digest",
    "_referenced_population_files",
    "_resolve_output_paths",
    "_resolve_seed",
    "_resolved_projection_effects",
    "_set_aside",
    "_to_path_string",
    "_to_plain_number",
    "_unresolved_external_inputs",
    "_warn_unlocked_once",
    "execute_plan",
    "instantiate_simulator",
    "process_batch",
    "rebuild_glitch_index",
    "rebuild_signal_index",
    "rebuild_truth_indexes",
    "reconcile_completed_batches",
    "restore_batch_state",
    "restore_indexes",
    "retry_with_backoff",
    "save_batch_metadata",
    "setup_signal_handlers",
    "update_glitch_index",
    "update_metadata_index",
    "update_signal_index",
    "validate_plan",
]

logger = logging.getLogger("gwmock")
logger.setLevel(logging.DEBUG)


#: Failures a backoff cannot help. Raised past the retry loop rather than attempted again.
#: ``DeterministicRefusalError`` is every refusal decided by the configuration and inputs alone.
_NOT_WORTH_RETRYING = (StaleIndexReadError, IndexDigestNotRecordedError, DeterministicRefusalError)


def _is_not_worth_retrying(error: BaseException) -> bool:
    """Return whether this failure, or anything it was raised from, is futile to retry.

    Only ``__cause__`` is followed, never ``__context__``. Explicit chaining --
    ``raise RuntimeError(...) from StaleIndexReadError`` -- says the original failure is the
    reason for this one, so it is still futile to retry. ``__context__`` is set implicitly by
    *any* exception raised while another is being handled, including a cleanup or logging failure
    that is itself the real problem: following it made an ``OSError`` raised while handling a
    stale read non-retryable, which is a different bug from the one this prevents.

    Args:
        error: The exception that ended the attempt.

    Returns:
        Whether to give up immediately.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, _NOT_WORTH_RETRYING):
            return True
        seen.add(id(current))
        current = current.__cause__
    return False


def retry_with_backoff(
    func: Callable[..., Any],
    max_retries: int = 3,
    initial_delay: float = 0.1,
    backoff_factor: float = 2.0,
    state_restore_func: Any = None,
) -> Any:
    """Retry a function with exponential backoff and optional state restoration.

    Args:
        func: Callable to retry
        max_retries: Maximum number of retries
        initial_delay: Initial delay in seconds
        backoff_factor: Multiplier for delay after each retry
        state_restore_func: Optional callable to restore state before each retry.
                           Called before each retry attempt (not before first attempt).

    Returns:
        Result of function call

    Raises:
        Exception: If all retries fail
    """
    delay = initial_delay
    last_exception: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            return func()
        except Exception as e:  # pylint: disable=broad-exception-caught
            if _is_not_worth_retrying(e):
                # Waiting changes nothing for these: a stale index read is a cache state, not a
                # transient fault, an unrecorded digest needs an operator, and a deterministic
                # refusal -- a column or setting the waveform does not read, a placement the
                # simulator refuses -- recurs on the same configuration and inputs. For the index
                # failures, retrying also re-simulates the whole batch each time -- they are raised
                # after the frames and metadata are already written -- so the attempts cost full
                # simulations and fail
                # anyway, with the second onwards tripping over the first's own outputs. Fail
                # now; a resumed run re-runs the batch because its checkpoint was never saved.
                raise
            last_exception = e
            if attempt < max_retries:
                logger.warning(
                    "Attempt %d/%d failed: %s. Retrying in %.2fs...",
                    attempt + 1,
                    max_retries + 1,
                    str(e),
                    delay,
                    exc_info=e,
                )
                time.sleep(delay)
                delay *= backoff_factor

                # Restore state before retry if function provided
                if state_restore_func is not None:
                    try:
                        state_restore_func()
                        logger.debug("State restored before retry attempt %d", attempt + 2)
                    except Exception as restore_error:
                        logger.error("Failed to restore state before retry: %s", restore_error)
                        raise RuntimeError(f"Cannot retry: failed to restore state: {restore_error}") from restore_error
            else:
                logger.error("All %d attempts failed for batch: %s", max_retries + 1, str(e))

    if last_exception is not None:
        raise last_exception
    raise RuntimeError("Unexpected retry failure")


def instantiate_simulator(
    simulator_config: SimulatorConfig | OrchestrationConfig,
    simulator_name: str | None = None,
    global_simulator_arguments: dict[str, Any] | None = None,
) -> Simulator:
    """Instantiate a simulator from configuration.

    Creates a single simulator instance that will be reused across multiple batches.
    The simulator maintains state (RNG, counters, etc.) across iterations.

    Global simulator arguments are merged with simulator-specific arguments,
    with simulator-specific arguments taking precedence.

    Args:
        simulator_config: Configuration for this simulator
        simulator_name: Name of the simulator (used for class path resolution)
        global_simulator_arguments: Global fallback arguments for the simulator

    Returns:
        Instantiated Simulator

    Raises:
        ImportError: If simulator class cannot be imported
        TypeError: If simulator instantiation fails
    """
    if isinstance(simulator_config, OrchestrationConfig):
        simulator = AdapterOrchestrator.from_config(
            orchestration_config=simulator_config,
            global_simulator_arguments=global_simulator_arguments,
        )
        logger.info("Instantiated adapter-backed orchestration path")
        return simulator

    class_spec = simulator_config.class_

    # Resolve short class names to full paths
    class_spec = resolve_class_path(class_spec, simulator_name)

    module_name, class_name = class_spec.rsplit(".", 1)
    simulator_module = import_module(module_name)
    simulator_cls = getattr(simulator_module, class_name)

    # Merge global and simulator-specific arguments
    # Simulator-specific arguments override global defaults
    if global_simulator_arguments:
        merged_arguments = {**global_simulator_arguments, **simulator_config.arguments}
    else:
        merged_arguments = simulator_config.arguments

    # Normalize keys: convert hyphens to underscores (YAML uses hyphens, Python uses underscores)
    normalized_arguments = {k.replace("-", "_"): v for k, v in merged_arguments.items()}

    simulator = simulator_cls(**normalized_arguments)

    logger.info("Instantiated simulator from class %s", class_spec)
    return simulator


def process_batch(
    simulator: Simulator,
    batch_data: object,
    batch: SimulationBatch,
    output_directory: Path,
    overwrite: bool,
    first_files: _FirstFiles | None = None,
) -> list[Path]:
    """Process and save a single batch of generated data.

    A single batch may generate multiple output files (e.g., one per detector).
    This function handles both single and multiple output files.

    Args:
        simulator: Simulator instance
        batch_data: Generated batch data (may contain multiple outputs)
        batch: SimulationBatch metadata
        output_directory: Directory for output files
        overwrite: Whether to overwrite existing files

    Returns:
        List of Path objects for all generated output files
    """
    output_directory.mkdir(parents=True, exist_ok=True)
    if isinstance(batch_data, AdapterOrchestrationResult):
        if not isinstance(batch.simulator_config, OrchestrationConfig):
            raise DeterministicRefusalError("Adapter orchestration results require an OrchestrationConfig batch.")

        signal_output_files: list[Path] = []
        if batch.simulator_config.signal is not None and batch_data.signal_segment is not None:
            signal_output = batch.simulator_config.signal.output
            logger.debug(
                "[PROCESS] Batch %s: Saving signal output - counter=%s, template=%s",
                batch.batch_index,
                simulator.counter,
                signal_output.file_name,
            )
            signal_output_files = _resolve_output_paths(
                file_name_template=signal_output.file_name,
                simulator=simulator,
                output_directory=cast(AdapterOrchestrator, simulator).signal_output_directory(),
            )
            cast(AdapterOrchestrator, simulator).before_writing(signal_output_files)
            if first_files is not None:
                first_files.prepare(signal_output_files)
            simulator.save_data(
                data=batch_data.signal_segment,
                file_name=signal_output.file_name,
                output_directory=cast(AdapterOrchestrator, simulator).signal_output_directory(),
                overwrite=overwrite,
                **cast(AdapterOrchestrator, simulator).signal_output_arguments(),
            )

        noise_output_files: list[Path] = []
        if batch_data.noise_result is not None:
            noise_output_files = list(batch_data.noise_result.output_paths.values())
            missing_noise_outputs = [path for path in noise_output_files if not path.exists()]
            if missing_noise_outputs:
                raise FileNotFoundError(
                    "Noise adapter reported output files that do not exist: "
                    + ", ".join(str(path) for path in missing_noise_outputs)
                )

        duty_cycle_files = [
            *(batch_data.duty_cycle_paths or {}).values(),
            *batch_data.duty_cycle_segment_paths,
        ]
        logger.debug(
            "[PROCESS] Batch %s: adapter outputs - signal=%d files, noise=%d files, duty cycle=%d files",
            batch.batch_index,
            len(signal_output_files),
            len(noise_output_files),
            len(duty_cycle_files),
        )
        return [*signal_output_files, *noise_output_files, *duty_cycle_files]

    if isinstance(batch_data, SimulationResult):
        output_files_list = list(batch_data.output_paths.values())
        missing_outputs = [path for path in output_files_list if not path.exists()]
        if missing_outputs:
            raise FileNotFoundError(
                "Noise adapter reported output files that do not exist: "
                + ", ".join(str(path) for path in missing_outputs)
            )
        logger.debug(
            "[PROCESS] Batch %s: Using upstream-written outputs - %s",
            batch.batch_index,
            [str(path.name) for path in output_files_list],
        )
        return output_files_list

    # Build output configuration
    output_config = cast(SimulatorConfig, batch.simulator_config).output
    logger.debug(
        "[PROCESS] Batch %s: Saving data - counter=%s, file_template=%s",
        batch.batch_index,
        simulator.counter,
        output_config.file_name,
    )
    file_name_template = output_config.file_name
    output_args = output_config.arguments.copy() if output_config.arguments else {}

    # Save data with output directory
    logger.debug(
        "Saving batch data for %s batch %d",
        batch.simulator_name,
        batch.batch_index,
    )

    # Resolve the output file names (may be multiple if template contains arrays)
    output_files = expand_template_variables(value=file_name_template, simulator_instance=simulator)

    # Normalize to list of Paths
    if isinstance(output_files, str):
        output_files_list = [output_directory / Path(output_files)]
    else:
        # If it's an array (multiple detectors), flatten it
        output_files_list = [output_directory / Path(str(f)) for f in np.array(output_files).flatten()]

    logger.debug(
        "[PROCESS] Batch %s: Resolved filenames - %s", batch.batch_index, [str(f.name) for f in output_files_list]
    )

    simulator.save_data(
        data=batch_data,
        file_name=file_name_template,
        output_directory=output_directory,
        overwrite=overwrite,
        **output_args,
    )

    logger.debug("[PROCESS] Batch %s: Data saved - counter=%s", batch.batch_index, simulator.counter)

    return output_files_list


def setup_signal_handlers(checkpoint_dirs: list[Path]) -> None:
    """Set up signal handlers for graceful shutdown.

    Args:
        checkpoint_dirs: List of checkpoint directories to clean up
    """

    def cleanup_checkpoints():
        """Clean up temporary checkpoint files."""
        for checkpoint_dir in checkpoint_dirs:
            for backup_file in checkpoint_dir.glob("*.bak"):
                try:
                    backup_file.unlink()
                    logger.debug("Cleaned up backup file: %s", backup_file)
                except OSError as e:
                    logger.warning("Failed to clean up backup file %s: %s", backup_file, e)

    atexit.register(cleanup_checkpoints)
    signal.signal(signal.SIGINT, handle_signal(cleanup_checkpoints))
    signal.signal(signal.SIGTERM, handle_signal(cleanup_checkpoints))


def validate_plan(plan: SimulationPlan) -> None:
    """Validate simulation plan before execution.

    Args:
        plan: SimulationPlan to validate

    Raises:
        ValueError: If plan validation fails
    """
    logger.info("Validating simulation plan with %d batches", plan.total_batches)

    if plan.total_batches == 0:
        raise ValueError("Simulation plan contains no batches")

    # Validate each batch
    for batch in plan.batches:
        if not batch.simulator_name:
            raise ValueError("Batch has empty simulator name")
        if batch.batch_index < 0:
            raise ValueError(f"Batch {batch.batch_index} has invalid index")

        if isinstance(batch.simulator_config, OrchestrationConfig):
            if batch.simulator_config.signal is not None and not batch.simulator_config.signal.output.file_name:
                raise ValueError(f"Batch {batch.simulator_name}-{batch.batch_index} missing signal output file_name")
            if batch.simulator_config.noise is not None and not batch.simulator_config.noise.output.file_name:
                raise ValueError(f"Batch {batch.simulator_name}-{batch.batch_index} missing noise output file_name")
        else:
            output_config = batch.simulator_config.output
            if not output_config.file_name:
                raise ValueError(f"Batch {batch.simulator_name}-{batch.batch_index} missing file_name")

    logger.info("Simulation plan validation completed successfully")


def execute_plan(  # noqa: PLR0912, PLR0915
    plan: SimulationPlan,
    output_directory: Path,
    metadata_directory: Path,
    overwrite: bool,
    # Keyword-only from here. Inserting `ignore_checkpoint` before `max_retries` made a positional
    # call bind the retry count to it -- any non-zero count is truthy and would silently skip the
    # checkpoint, which is the failure this whole change exists to prevent.
    *,
    ignore_checkpoint: bool = False,
    allow_version_change: bool = False,
    max_retries: int = 3,
    before_writing: Callable[[Iterable[Path]], None] | None = None,
    on_complete: Callable[[], None] | None = None,
) -> None:
    """Execute a complete simulation plan.

    The key insight: Simulators are stateful objects. Each simulator is instantiated
    once and then generates multiple batches by calling next() repeatedly. State
    (RNG, counters, filters) accumulates across batches.

    Checkpoint behavior:
    1. After each successfully completed batch, save checkpoint with updated state
    2. Checkpoint contains: completed batch indices, simulator state
    3. On next run, already-completed batches are skipped (resumption)
    4. On successful completion of all batches, checkpoint is cleaned up

    Workflow:
    1. Group batches by simulator name
    2. Load checkpoint to find already-completed batches
    3. For each simulator:
       a. Create ONE simulator instance
       b. For each batch of that simulator:
          - Skip if already completed (from checkpoint)
          - Restore state if reproducing from metadata
          - Call next(simulator) to generate batch (increments state)
          - Save batch output and metadata
          - Save checkpoint with updated state (for resumption)

    Args:
        plan: SimulationPlan to execute
        output_directory: Directory for output files
        metadata_directory: Directory for metadata files
        overwrite: Whether to overwrite existing files
        ignore_checkpoint: Discard any checkpoint in the directory and start fresh. The way past
            a refused resume for a caller that cannot delete the file by hand.
        allow_version_change: Resume from a checkpoint written under other package versions instead
            of refusing (:func:`require_matching_versions`), with a warning naming them. For a
            version change known not to alter what the run writes.
        max_retries: Maximum retries per batch
        on_complete: Called once every batch is written, before the checkpoint is removed. A caller that notes
            the end of the run here can be stopped at any time: a run without the note still has its checkpoint.
    """
    logger.info("Executing simulation plan: %d batches", plan.total_batches)

    validate_plan(plan)
    setup_signal_handlers([plan.checkpoint_directory] if plan.checkpoint_directory else [])

    # Initialize checkpoint manager for resumption support
    checkpoint_manager = CheckpointManager(plan.checkpoint_directory)
    # One decode for the whole setup. The file carries the spillover -- spilled tails as references to
    # their files, but a tail restored from a checkpoint written before tails were spilled is samples,
    # 131 MB of base64 for a 1000 s tail -- and every `load_checkpoint` decodes all of it, so each
    # convenience getter used here would pay that again before the run started.
    # `--ignore-checkpoint` discards it here rather than deleting the file: the refusal below is a
    # dead end for anything that cannot answer a prompt -- an automated campaign would fail on a
    # stale file with no way forward but manual intervention -- and deleting on the user's behalf is
    # the one action that cannot be undone.
    checkpoint = {} if ignore_checkpoint else (checkpoint_manager.load_checkpoint() or {})
    if ignore_checkpoint:
        logger.warning("Ignoring any checkpoint in %s: --ignore-checkpoint was given.", plan.checkpoint_directory)
    # Checked before anything is read from it. A checkpoint another configuration wrote will
    # otherwise be believed: the batches it records as complete are skipped and their outputs never
    # produced, with no warning and exit code 0.
    # Not `batch.config_sha256` on its own: that hashes the config *file*, so the same file run with
    # a different `--output-dir` fingerprints identically and the guard waves it through -- measured
    # at 2 frames where a clean run writes 3. The identity has to include where the outputs go.
    # The population file's *content*, not only its path: a config names its catalogue by name, so
    # swapping that file's bytes left this identity unchanged and a resume mixed two catalogues into one
    # run -- measured at batch 0 holding the old catalogue's event while batches 1 and 2 held the new
    # one's, exit code 0.
    referenced_populations = _referenced_population_files(plan)
    # The projection effects as resolved, not only as written: a configuration that omits them gets
    # the defaults, which are not in the config hash and are not what an older gwmock projected with.
    plan_sha256 = run_fingerprint(
        [batch.resume_sha256 or batch.config_sha256 for batch in plan.batches],
        output_directory,
        metadata_directory,
        referenced_populations,
        _resolved_projection_effects(plan),
    )
    if (
        checkpoint
        and not checkpoint.get("completed_batch_indices")
        and checkpoint.get("config_sha256") != plan_sha256
        and not any(Path(file).exists() for file in checkpoint.get("first_files") or [])
    ):
        # Only the mark of a part that started (`mark_started`) under another configuration, and none of the files
        # it was to write is there: nothing to mix with.
        checkpoint = {}
    if checkpoint:
        require_matching_config(checkpoint.get("config_sha256"), plan_sha256, checkpoint_manager.checkpoint_file)
    # A set, matching what `get_completed_batch_indices` returned: it is compared against
    # `reconcile_completed_batches`'s output below, and a list never equals a set, which silently
    # sends every resume down the "outputs are missing" branch.
    loaded_batch_indices = set(checkpoint.get("completed_batch_indices") or [])
    resuming = bool(loaded_batch_indices)
    # A part marks its start (`mark_started`), so this is a run stopped before its first batch was complete.
    stopped_in_first_batch = bool(checkpoint) and not resuming
    first_files_found = checkpoint.get("first_files") or []
    # Said on a resume, because that is when an unverifiable population can silently mix two catalogues:
    # the fingerprints match whatever the bytes were, so this check is the only signal the operator gets.
    report_unverified_inputs(referenced_populations, resuming)

    # Reconcile the checkpoint against the filesystem: a batch may be recorded as
    # completed while its output is missing (partial write at interrupt, an external
    # move/backup, fs hiccup). Skipping such a batch would silently drop a file.
    completed_batch_indices = reconcile_completed_batches(plan, metadata_directory, loaded_batch_indices)

    # One tail per simulator -- state and spillover -- carried across the whole run and written
    # back with every checkpoint. A single tail would be overwritten by whichever simulator finished
    # most recently, taking an earlier one's RNG state and the tail of any signal crossing its final
    # boundary with it.
    simulator_tails: dict[str, dict[str, Any]] = {}
    if not resuming:
        logger.debug("No checkpoint found or no batches completed yet")
    elif completed_batch_indices == loaded_batch_indices:
        logger.info("Loaded checkpoint: %d batches already completed", len(completed_batch_indices))
        # From the single decode above, already normalised by `load_checkpoint`. The per-batch
        # scoping the getter would apply is done at the restore call instead, from these values.
        simulator_tails = checkpoint.get("simulator_tails") or {}
    else:
        # One or more checkpointed batches are missing their outputs. The checkpoint
        # only holds each simulator's *last* state, so an interior batch cannot be
        # regenerated in isolation; discard the checkpoint and regenerate from the
        # first batch to keep the simulator/noise-stream/RNG state consistent.
        logger.warning(
            "Checkpoint listed %d completed batch(es) but only the first %d still have all outputs "
            "on disk; regenerating the simulation from the start to restore the missing output(s).",
            len(loaded_batch_indices),
            len(completed_batch_indices),
        )
        completed_batch_indices = set()
        # Dropped rather than carried: every batch is regenerated, so no simulator resumes from a
        # tail, and writing these back out would describe a run that no longer exists.
        simulator_tails = {}
    # Checked on the batches reconciliation keeps: when it keeps none, every batch is regenerated by
    # this version and nothing written by another survives to be mixed in.
    current_versions = package_versions()
    _check_resume_versions(
        checkpoint.get("package_versions"),
        current_versions,
        checkpoint_manager.checkpoint_file,
        resuming=bool(completed_batch_indices),
        allow_version_change=allow_version_change,
    )
    # Everything needed from the decoded checkpoint is now in `simulator_tails` and the batch indices.
    # Its own copy of the last tail is let go, so the files of tails the run consumes are not kept
    # mapped -- which on Windows would stop the sweeps below from deleting them.
    checkpoint = {}

    # Spilled tails that neither the checkpoint nor its backup on disk references -- a fresh run's
    # leftovers from an earlier attempt, say -- are no longer needed.
    checkpoint_manager.remove_unreferenced_tails()

    # Group batches by simulator name to execute sequentially per simulator
    simulator_batches: dict[str, list[SimulationBatch]] = {}
    for batch in plan.batches:
        if batch.simulator_name not in simulator_batches:
            simulator_batches[batch.simulator_name] = []
        simulator_batches[batch.simulator_name].append(batch)

    logger.info("Executing %d simulators", len(simulator_batches))

    with tqdm(total=plan.total_batches, desc="Executing simulation plan") as p_bar:
        for simulator_name, batches in simulator_batches.items():
            logger.info("Starting simulator: %s with %d batches", simulator_name, len(batches))

            # Create ONE simulator instance for all batches of this simulator
            # Extract global simulator arguments from the first batch's global config
            global_sim_args = batches[0].globals_config.simulator_arguments if batches else {}
            simulator = instantiate_simulator(batches[0].simulator_config, simulator_name, global_sim_args)
            if isinstance(simulator, TimeSeriesMixin):
                # Tails that outlive their segment go to disk, beside the checkpoint that records them,
                # so memory holds the segment being built rather than every signal still in band.
                simulator.tail_spill_directory = checkpoint_manager.tail_directory / simulator_name
            # A part of a split stream writes only the segments its events reach. A record being reproduced
            # names its own segment and carries the state before it, so there is nothing to leave out.
            is_part = getattr(simulator, "part", None) is not None and not batches[0].has_state_snapshot()
            first_batch_index = cast(AdapterOrchestrator, simulator).begin_part() if is_part else 0
            first_files = None
            if is_part and not resuming and before_writing is None:  # who else knows what an earlier run left
                recorded = any(metadata_directory.glob("*.metadata.json"))
                if recorded and not stopped_in_first_batch and not overwrite:
                    raise FileExistsError(
                        "This part already exists. Use --overwrite to generate it again; its records are in "
                        f"{metadata_directory}."
                    )
                record = metadata_directory / f"{simulator_name}-{first_batch_index}.metadata.json"
                first_files = _FirstFiles(
                    first_files_found,
                    [record, private_metadata_path(record)],
                    partial(checkpoint_manager.mark_started, plan_sha256, current_versions),
                    recorded,
                    overwrite,
                )

            # Process batches sequentially, maintaining state across them
            for batch_idx, batch in enumerate(batches):
                if batch.batch_index < first_batch_index:
                    p_bar.update(1)
                    continue
                # Skip batches that were already completed AND whose outputs were verified
                # on disk during reconciliation (for resumption after interrupt).
                if batch.batch_index in completed_batch_indices:
                    logger.info(
                        "Skipping batch %d (already completed from checkpoint)",
                        batch.batch_index,
                    )
                    continue

                # On resume, any output present for a batch we are about to run is an
                # unverified leftover (orphan/partial) from the interrupted attempt, not
                # user data, so allow overwriting it even without --overwrite.
                batch_overwrite = overwrite or resuming

                try:
                    logger.debug(
                        "Executing batch %d/%d for simulator %s",
                        batch_idx + 1,
                        len(batches),
                        simulator_name,
                    )

                    # Capture pre-batch state first for potential retries
                    logger.debug(
                        "[EXECUTE] Batch %s: Before restore - counter=%s, has_state_snapshot=%s",
                        batch.batch_index,
                        simulator.counter,
                        batch.has_state_snapshot(),
                    )
                    # This simulator's own tail, never another's. A plan can execute several, and
                    # an unscoped hand-off puts one simulator's RNG state behind another's segment
                    # and one simulator's spillover into another's data -- real strain of the right
                    # shape, in the wrong place. The spillover is also only valid for the batch
                    # immediately after the one that produced it.
                    state_for_batch, spillover_for_batch = resume_tail(
                        simulator_tails, batch.simulator_name, batch.batch_index
                    )
                    # Which batch left that state, so the restore compares batches rather than
                    # falling back to the counter proxy -- which refuses a valid tail as soon as a
                    # simulator's counter and the plan's batch numbering disagree, as they do for
                    # every simulator after the first.
                    tail_batch_index = (simulator_tails.get(batch.simulator_name) or {}).get("batch_index")
                    restore_batch_state(simulator, batch, state_for_batch, spillover_for_batch, tail_batch_index)
                    logger.debug("[EXECUTE] Batch %s: After restore - counter=%s", batch.batch_index, simulator.counter)
                    if (
                        is_part
                        and batch.batch_index > first_batch_index
                        and cast(AdapterOrchestrator, simulator).part_ends_with(batch.batch_index - 1)
                    ):
                        # After the restore, so a run resumed once its last segment was written stops here too.
                        logger.info("The part's events are all written; it ends with batch %d.", batch.batch_index - 1)
                        break
                    pre_batch_state = copy.deepcopy(simulator.state)
                    # Spillover too, and separately, because it is not part of `state`. `simulate`
                    # consumes `cached_data_chunks` and replaces it with the new tail, so a retry
                    # after a failed write would re-run against consumed chunks and produce
                    # different data than the first attempt -- silently, since a retry that
                    # succeeds looks like a success.
                    pre_batch_spillover = copy.deepcopy(getattr(simulator, "cached_data_chunks", None))
                    logger.debug(
                        "[EXECUTE] Batch %s: Captured pre_batch_state - keys=%s",
                        batch.batch_index,
                        list(pre_batch_state.keys()),
                    )

                    def execute_batch(
                        _simulator=simulator,
                        _batch=batch,
                        _output_directory=output_directory,
                        _pre_batch_state=pre_batch_state,
                        _overwrite=batch_overwrite,
                        _first_files=first_files if batch.batch_index == first_batch_index else None,
                    ):
                        """Execute a single batch with state management."""
                        set_batch_context = getattr(_simulator, "set_batch_context", None)
                        if callable(set_batch_context):
                            set_batch_context(
                                batch=_batch,
                                output_directory=_output_directory,
                                overwrite=_overwrite,
                                **({} if before_writing is None else {"before_writing": before_writing}),
                            )

                        # Generate data by calling next() - this advances simulator state
                        logger.debug("[BATCH] %s: Before next() - counter=%s", _batch.batch_index, _simulator.counter)
                        batch_data = _simulator.simulate()
                        logger.debug("[BATCH] %s: After next() - counter=%s", _batch.batch_index, _simulator.counter)

                        # Save the generated data and get all output file paths
                        output_files = process_batch(
                            simulator=_simulator,
                            batch_data=batch_data,
                            batch=_batch,
                            output_directory=_output_directory,
                            overwrite=_overwrite,
                            first_files=_first_files,
                        )

                        if before_writing is not None:
                            record = metadata_directory / f"{_batch.simulator_name}-{_batch.batch_index}.metadata.json"
                            before_writing([record, private_metadata_path(record)])
                        # Only save metadata if data save succeeded
                        # This ensures metadata only exists for successfully saved data
                        save_batch_metadata(
                            _simulator,
                            _batch,
                            metadata_directory,
                            batch_data,
                            output_files,
                            pre_batch_state=_pre_batch_state,
                        )
                        # Update the state after successful save
                        _simulator.update_state()

                    def restore_state_for_retry(
                        _simulator=simulator,
                        _pre_batch_state=pre_batch_state,
                        _pre_batch_spillover=pre_batch_spillover,
                    ):
                        """Restore simulator state to pre-batch state before retry."""
                        _simulator.state = copy.deepcopy(_pre_batch_state)
                        if _pre_batch_spillover is not None:
                            cast(TimeSeriesMixin, _simulator).cached_data_chunks = copy.deepcopy(_pre_batch_spillover)

                    # Execute batch with retry mechanism that restores state on failure
                    retry_with_backoff(
                        execute_batch,
                        max_retries=max_retries,
                        state_restore_func=restore_state_for_retry,
                    )
                    # Bound into both are the simulator and this batch's snapshots, which hold spilled tails.
                    del execute_batch, restore_state_for_retry

                    # After successful completion, save checkpoint with updated state
                    # At this point, state has been incremented by next() -> update_state()
                    # Save checkpoint to enable resumption if interrupted before next batch
                    completed_batch_indices.add(batch.batch_index)
                    state_snapshot = copy.deepcopy(simulator.state)
                    # Beside the state, not inside it: `state` also goes into every batch metadata
                    # record, and spillover is samples, or references to spilled files. See
                    # `save_checkpoint`. A spilled tail's deep copy is a new view of the same file.
                    spillover_snapshot = copy.deepcopy(getattr(simulator, "cached_data_chunks", None))
                    # Replaces only this simulator's entry, so the tails of the simulators that ran
                    # before it are still in the checkpoint after this one completes.
                    simulator_tails[simulator_name] = {
                        "batch_index": batch.batch_index,
                        "state": state_snapshot,
                        "spillover": spillover_snapshot,
                    }
                    checkpoint_manager.save_checkpoint(
                        completed_batch_indices=sorted(completed_batch_indices),
                        last_simulator_name=simulator_name,
                        last_completed_batch_index=batch.batch_index,
                        last_simulator_state=state_snapshot,
                        last_simulator_spillover=spillover_snapshot,
                        config_sha256=plan_sha256,
                        simulator_tails=simulator_tails,
                        package_versions=current_versions,
                    )
                    # The checkpoint just written and its backup -- the one before -- keep their tails.
                    # The tails this run holds are named as well, so that keeping them does not rest on
                    # reading back the file just written.
                    checkpoint_manager.remove_unreferenced_tails(spilled_tail_files(simulator_tails))
                    logger.debug(
                        "Checkpoint saved after batch %d - state counter=%s",
                        batch.batch_index,
                        simulator.counter,
                    )
                    p_bar.update(1)

                except Exception as e:
                    logger.error(
                        "Failed to execute batch %d for simulator %s after %s: %s",
                        batch.batch_index,
                        simulator_name,
                        # Not every failure is retried -- a stale index read and an unrecorded
                        # digest are raised straight past the loop -- and claiming retries that
                        # never happened misleads exactly when someone is reading logs in anger.
                        "no retries (not retryable)" if _is_not_worth_retrying(e) else f"{max_retries} retries",
                        e,
                    )
                    raise

    if on_complete is not None:
        on_complete()
    # All batches completed successfully - clean up checkpoint files.
    # First let go of every spilled tail, so its file can be removed: on Windows a file cannot be deleted
    # while it is mapped. The last simulator, the checkpoint's copy of each tail and the last batch's
    # snapshots are what still hold them.
    simulator_tails.clear()
    simulator = spillover_for_batch = pre_batch_spillover = spillover_snapshot = None
    gc.collect()
    checkpoint_manager.cleanup()
    logger.info("All batches completed successfully. Checkpoint files cleaned up.")
