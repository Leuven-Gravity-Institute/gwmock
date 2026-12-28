"""What a run that starts again may keep: the checkpoint's state, completed batches and the files of a first frame."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from gwmock.cli.utils.checkpoint import (
    ForeignCheckpointError,
    require_matching_versions,
)
from gwmock.cli.utils.index_contents import _set_aside
from gwmock.cli.utils.index_file import INDEX_FILE_NAMES
from gwmock.cli.utils.metadata import (
    STATE_FILE_INFIX,
    with_private_details,
)
from gwmock.cli.utils.simulation_plan import (
    SimulationBatch,
    SimulationPlan,
)
from gwmock.mixin.time_series import TimeSeriesMixin
from gwmock.simulator.base import Simulator

logger = logging.getLogger("gwmock")


def _checkpoint_state_belongs_to(
    batch: SimulationBatch,
    last_simulator_state: dict[str, Any],
    last_state_batch_index: int | None,
) -> bool:
    """Whether a checkpoint's state describes the simulator as it stood before *batch*.

    **Preferred rule: which batch produced it.** A state saved after batch N is the entry state of
    batch N+1 and of nothing else, so the caller passing ``last_state_batch_index`` gets that
    comparison.

    **Fallback: the counter.** Without that provenance the only thing to compare is
    ``state["counter"]`` against the batch index, which is a *proxy* -- it holds when a simulator's
    counter and its batch numbering share an origin, and silently fails when they do not. A plan
    numbering batches across several simulators (alpha 0-2, then beta 3-4) is exactly that case:
    beta's counter after its first batch is 1 while the batch about to run is index 4, so the proxy
    refuses a tail that was perfectly valid and the segment regenerates from scratch, losing the
    spillover with it -- measured at ``beta-0`` where a continued run gives ``beta-1``.

    The proxy is kept for callers that have no provenance to offer rather than removed, because
    dropping the check entirely would apply whatever state a caller happened to hold to whatever
    batch was in hand -- and restoring the *wrong* state is worse than restoring none.

    Args:
        batch: The batch about to run.
        last_simulator_state: The state from the checkpoint.
        last_state_batch_index: The batch this state was saved after, or ``None`` if unknown.

    Returns:
        Whether the state may be restored onto this batch.
    """
    if last_state_batch_index is not None:
        return last_state_batch_index == batch.batch_index - 1
    return batch.batch_index == last_simulator_state.get("counter")


def restore_batch_state(
    simulator: Simulator,
    batch: SimulationBatch,
    last_simulator_state: dict[str, Any] | None = None,
    last_simulator_spillover: Any = None,
    last_state_batch_index: int | None = None,
) -> None:
    """Restore simulator state from batch metadata or checkpoint file if available.

    This is used when reproducing a specific batch. It restores the RNG state,
    filter memory, and other stateful components that existed before this batch
    was generated.

    Both checkpoint arguments belong to *this* simulator: the checkpoint keeps one tail per
    simulator and the caller looks up the entry for the one about to run (:func:`resume_tail`).
    Passing another simulator's tail would resume this segment behind an RNG stream that never
    produced it, and place a signal tail that belongs to different data.

    Args:
        simulator: Simulator instance
        batch: SimulationBatch potentially containing state snapshot
        last_simulator_state (optional): State this simulator left in the checkpoint, or None if
            unavailable. Applied only when it belongs to this batch -- see
            :func:`_checkpoint_state_belongs_to`.
        last_simulator_spillover (optional): Chunks that simulator's previous batch left for this
            one, or None. The caller has already checked they belong to this batch.
        last_state_batch_index (optional): The batch ``last_simulator_state`` was saved after. Pass
            it whenever it is known: without it the check falls back to a counter proxy that refuses
            a valid tail whenever a simulator's counter and the plan's batch numbering disagree.

    Raises:
        ValueError: If state restoration fails
    """
    if batch.has_state_snapshot() and batch.pre_batch_state is not None:
        logger.debug(
            "[RESTORE] Batch %d: Restoring state from snapshot - state_keys=%s",
            batch.batch_index,
            list(batch.pre_batch_state.keys()),
        )
        try:
            logger.debug(
                "[RESTORE] Batch %d: Setting state dict - counter=%s",
                batch.batch_index,
                batch.pre_batch_state.get("counter"),
            )
            simulator.state = batch.pre_batch_state
            logger.debug(
                "[RESTORE] Batch %d: State restored successfully - new_counter=%s",
                batch.batch_index,
                simulator.counter,
            )
        except OSError:
            # Restoring can read state back from disk; an I/O failure is reported as itself, so a
            # caller can tell it from a state that does not fit the simulator.
            raise
        except Exception as e:
            logger.error("Failed to restore batch state: %s", e)
            raise ValueError(f"Failed to restore state for batch {batch.batch_index}: {e}") from e
    elif last_simulator_state is not None and _checkpoint_state_belongs_to(
        batch, last_simulator_state, last_state_batch_index
    ):
        logger.debug(
            "[RESTORE] Batch %d: Restoring state from checkpoint last state - state_keys=%s",
            batch.batch_index,
            list(last_simulator_state.keys()),
        )
        try:
            logger.debug(
                "[RESTORE] Batch %d: Setting state dict - counter=%s",
                batch.batch_index,
                last_simulator_state.get("counter"),
            )
            simulator.state = last_simulator_state
            # Restored only on this branch -- the one that resumes from the checkpoint's *last*
            # state. The branch above restores from a batch metadata record, which by design does
            # not carry samples, so there is no spillover to restore there and a run resumed that
            # way still loses the tail. Stated rather than silently half-handled.
            if last_simulator_spillover is not None:
                cast(TimeSeriesMixin, simulator).cached_data_chunks = last_simulator_spillover
            logger.debug(
                "[RESTORE] Batch %d: State restored successfully - new_counter=%s",
                batch.batch_index,
                simulator.counter,
            )
        except OSError:
            # Restoring can read state back from disk; an I/O failure is reported as itself, so a
            # caller can tell it from a state that does not fit the simulator.
            raise
        except Exception as e:
            logger.error("Failed to restore batch state: %s", e)
            raise ValueError(f"Failed to restore state for batch {batch.batch_index}: {e}") from e
    else:
        logger.debug(
            "[RESTORE] Batch %d: No pre-batch state snapshot available (fresh generation)",
            batch.batch_index,
        )


def _resolve_recorded_output_paths(metadata: dict[str, Any], working_directory: str | None) -> list[Path]:
    """Resolve the output file paths recorded in a batch's metadata.

    Paths in ``outputs[].path`` are stored relative to the working directory (see
    ``_to_path_string``); resolve them back against it so existence can be checked.
    """
    base = Path(working_directory) if working_directory else None
    paths: list[Path] = []
    for record in metadata.get("outputs", []) or []:
        raw = record.get("path") if isinstance(record, dict) else None
        if not raw:
            continue
        path = Path(raw)
        if base is not None and not path.is_absolute():
            path = base / path
        paths.append(path)
    return paths


def _referenced_population_files(plan: SimulationPlan) -> list[str]:
    """Every population source the plan's batches name, for the run's identity.

    Read from each batch's own config rather than the first: a plan assembled from several metadata
    records can name more than one catalogue, and taking one of them would let the rest change
    unnoticed -- the same reasoning as hashing every batch's config rather than the first.

    Only the population is collected. Other paths a config can reference are out of scope here, and
    :func:`run_fingerprint` says so rather than implying they are covered.
    """
    references: list[str] = []
    for batch in plan.batches:
        population = getattr(batch.simulator_config, "population", None)
        if population is None:
            continue
        source = (getattr(population, "arguments", None) or {}).get("path")
        if source:
            references.append(str(source))
    return references


def _resolved_projection_effects(plan: SimulationPlan) -> list[str]:
    """Every batch's projection effects as the run resolves them, for the run's identity.

    One entry per batch in plan order, ``-`` for a batch with no signal block, and nothing at all for
    a plan none of whose batches has one, so a noise-only run keeps the identity it had. Each entry
    names every effect with its value, defaults included: the config hash already covers an effect
    the file sets, and this is what covers one it leaves to the default.
    """
    entries: list[str] = []
    for batch in plan.batches:
        signal = getattr(batch.simulator_config, "signal", None)
        effects = getattr(signal, "effects", None)
        if effects is None:
            entries.append("-")
            continue
        values = effects.model_dump(by_alias=True)
        entries.append("effects:" + ",".join(f"{name}={str(values[name]).lower()}" for name in sorted(values)))
    return entries if any(entry != "-" for entry in entries) else []


def _batch_outputs_present(batch: SimulationBatch, metadata_directory: Path) -> bool | None:
    """Return whether the outputs recorded for ``batch`` all exist on disk.

    Returns:
        ``True`` if the batch metadata exists and every recorded output is present,
        ``False`` if the metadata exists but one or more recorded outputs are missing,
        ``None`` if the batch metadata file itself is missing.
    """
    metadata_file = metadata_directory / f"{batch.simulator_name}-{batch.batch_index}.metadata.json"
    if not metadata_file.exists():
        return None
    try:
        with metadata_file.open("r") as handle:
            metadata = json.load(handle)
    except (OSError, ValueError) as error:
        logger.warning(
            "Failed to read metadata for batch %d during checkpoint reconciliation: %s", batch.batch_index, error
        )
        return None
    # The private details, when they are beside the record, restore an output path outside the
    # working directory that the shareable record holds only as a file name. Without them such an
    # output reads as missing and its batch is re-run, which is safe.
    if isinstance(metadata, dict):
        metadata = with_private_details(metadata_file, metadata)
    working_directory = getattr(batch.globals_config, "working_directory", None)
    recorded = _resolve_recorded_output_paths(metadata, working_directory)
    if not recorded:
        # No output paths recorded to verify; trust the checkpoint for this batch.
        return True
    missing = [path for path in recorded if not path.exists()]
    if missing:
        logger.warning(
            "Checkpoint marks batch %d complete but output(s) are missing: %s",
            batch.batch_index,
            ", ".join(str(path) for path in missing),
        )
        return False
    return True


def reconcile_completed_batches(
    plan: SimulationPlan,
    metadata_directory: Path,
    completed_batch_indices: set[int],
) -> set[int]:
    """Prune checkpointed batches whose outputs are missing from disk.

    Resume restores each simulator's state from the last snapshot it left and assumes
    the completed batches form a contiguous prefix (the orchestration noise stream is
    sequential/stateful). So the completed set is validated in order and truncated at
    the FIRST batch whose recorded outputs (or metadata) are missing: that batch and
    every later batch are dropped so they get re-run.

    Returns the validated contiguous prefix of ``completed_batch_indices``.
    """
    if not completed_batch_indices:
        return set()
    batch_by_index = {batch.batch_index: batch for batch in plan.batches}
    valid: set[int] = set()
    for index in sorted(completed_batch_indices):
        batch = batch_by_index.get(index)
        if batch is None:
            logger.warning("Checkpoint references unknown batch %d; it and later batches will be re-run.", index)
            break
        present = _batch_outputs_present(batch, metadata_directory)
        if present is None:
            logger.warning(
                "Checkpoint marks batch %d complete but its metadata is missing; it and later batches will be re-run.",
                index,
            )
            break
        if not present:
            break
        valid.add(index)
    return valid


def _check_resume_versions(
    saved_versions: dict[str, str | None] | None,
    current_versions: dict[str, str | None],
    checkpoint_file: Path,
    *,
    resuming: bool,
    allow_version_change: bool,
) -> None:
    """Refuse a resume under other package versions, or warn and go on when the user allowed it.

    Only a resume that keeps batches is checked: one keeping none has nothing to mix with.
    """
    if not resuming:
        return
    try:
        require_matching_versions(saved_versions, current_versions, checkpoint_file)
    except ForeignCheckpointError as error:
        if not allow_version_change:
            raise
        logger.warning("Resuming anyway: --allow-version-change was given. %s", error)


class _FirstFiles:
    """Lets a part stopped in its first frame start again, without replacing any file.

    A part has no completed batch to resume from until its first frame is written, recorded and in the checkpoint.
    Just before writing it, the part names its files in a checkpoint of its own. Run again, it moves the ones it finds
    aside, since they may be incomplete, and refuses to run over any other.
    """

    def __init__(
        self, found: list[str], records: list[Path], save: Callable[[list[Path]], None], recorded: bool, overwrite: bool
    ) -> None:
        """Initialize from the checkpoint found.

        Args:
            found: The files named in the checkpoint an earlier run of this part left.
            records: Where the first batch's metadata goes.
            save: Writes a checkpoint that names the given files.
            recorded: Whether the part's metadata directory holds a record of an earlier run.
            overwrite: Whether the run may replace files.
        """
        self._own = set(found)
        self._records = records
        self._save = save
        self._recorded = recorded
        self._overwrite = overwrite

    def prepare(self, frames: list[Path]) -> None:
        """Clear the way for the first batch's *frames* and records. Called just before they are written.

        Raises:
            FileExistsError: If a file this part did not name exists, and the run may not replace files.
        """
        files = [*frames, *self._records]
        existing = [file for file in files if file.exists()]
        others = [file for file in existing if str(file.absolute()) not in self._own]
        if not self._overwrite:
            if others:
                raise FileExistsError(f"File '{others[0]}' already exists. Use --overwrite to replace it.")
            for file in existing:
                _set_aside(file)
        elif self._recorded:
            _remove_records(self._records[0])
        if not others and (self._own or not self._recorded):
            # Not beside the files of an earlier run, which --overwrite has to be given for again.
            self._save(files)
            self._own = {str(file.absolute()) for file in files}


def _remove_records(record: Path) -> None:
    """Delete the records of the run that a part with --overwrite replaces, from the part's own metadata directory.

    The new run may write fewer frames, and the merge would read the old records of the others as part of it. Only files
    named as the run names its own are deleted: each batch's record, private details and state, and the indexes.

    Args:
        record: Where the record of one of the part's batches goes.
    """
    simulator_name, _ = record.name.removesuffix(".metadata.json").rsplit("-", 1)
    batch_file = re.compile(
        rf"{re.escape(simulator_name)}-\d+\.(metadata\.json|private\.json|metadata{re.escape(STATE_FILE_INFIX)}.*\.npy)"
    )
    index_files = {name + suffix for name in INDEX_FILE_NAMES for suffix in ("", ".lock")}
    for file in list(record.parent.iterdir()):
        if file.name in index_files or batch_file.fullmatch(file.name):
            file.unlink()
