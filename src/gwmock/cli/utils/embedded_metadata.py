"""The copy of a metadata record that a data file carries: what it leaves out, and how it is written."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

#: The key the source parameters of the injected signals are recorded under. Removed from an embedded
#: copy at **every depth**, not only from ``signal.injections``: the orchestrator records the same list
#: three times over -- there, inside ``signal.metadata``, and again inside ``simulator_metadata`` --
#: because each of those blobs is a verbatim copy of what the orchestrator reported. A sanitiser that
#: removed the documented one would leave two intact, and a test written against the same documented
#: one would agree with it.
INJECTION_PARAMETERS_KEY = "injections"

#: The key holding the per-event glitch truth catalogue, dropped from an embedded copy alongside the
#: signal injections and for the same reason: a glitch's time, class and SNR are answers in a blind
#: challenge whose task is to find or veto transients, so a released data file must not carry them
#: unless the run said it is not blind.
#:
#: Named apart from the ``glitches`` key carrying the glitch *configuration* -- the models, rates and
#: target SNRs -- deliberately. That configuration is part of the config an embedded copy already
#: includes, and stripping every key called ``glitches`` at every depth would have taken it too while
#: reading as though it removed only the truth.
GLITCH_INJECTIONS_KEY = "glitch_injections"

#: The keys holding what a run's *gaps* did to the injected signals -- which catalogue events fell
#: wholly inside a gap and were therefore written nowhere, and how much of a signal crossing a gap
#: was discarded into it. Dropped from an embedded copy at **every depth**, alongside
#: :data:`INJECTION_PARAMETERS_KEY`, and for exactly the same reason: both carry the source
#: parameters of real events, and even without them "a signal was lost in the gap at this time" is
#: an answer in a blind challenge. A gapped run is precisely the one whose consumers are counting
#: livetime, so this is the record that would most tempt a release to leak.
GAP_INJECTION_KEYS = ("gap_excluded_injections", "gap_discarded_injections")

#: The key holding the simulator's RNG state, kept for replay. Dropped from an embedded copy at
#: **every depth**, for the same reason as the injections and then one more.
#:
#: The reasons it is not useful there: it is megabytes of array in a record that has to fit in a file
#: attribute, and the sidecar externalises it to ``.npy`` files an embedded copy could not point at.
#:
#: The reason the depth matters: ``gwmock merge`` copies each source's *whole* record under
#: ``source_files``, so a top-level-only drop left every merged artifact carrying its sources' RNG
#: state. Measured before this was fixed. That state, with the configuration beside it, regenerates
#: the run -- which is to say it regenerates the injections that the same document went to the
#: trouble of withholding.
_REPLAY_STATE_KEY = "pre_batch_state"

#: Top-level hash maps an embedded copy drops, and the per-output keys that duplicate them. A file
#: cannot carry its own hash: the digest is taken after the record, if any, is embedded, precisely so that what
#: the sidecar records describes the bytes that were published. Left in, they would be the hashes of a
#: file that no longer exists.
#:
#: Top-level only, deliberately, and unlike the two keys above. The nested ones a merge brings in
#: under ``source_files`` are the hashes of the *inputs*, which nothing in this file can invalidate:
#: they say which artifacts this one was made from, and that is provenance worth carrying rather than
#: a self-reference to remove.
_SELF_REFERENTIAL_KEYS = ("file_hashes", "content_hashes")
_SELF_REFERENTIAL_OUTPUT_KEYS = ("sha256", "content_sha256")


def _normalize_json_value(value: Any) -> Any:
    """Convert Python objects to JSON-safe values.

    Non-finite floats become ``None``. JSON has no way to write one: ``json.dumps`` emits the bare
    tokens ``Infinity``, ``-Infinity`` and ``NaN``, which Python reads back but which are not JSON,
    so a strict parser rejects the whole document rather than the one field. That was survivable
    while the record only ever went to a sidecar Python read; it is not when a copy of it is written
    into the data file for another pipeline to parse.

    ``None`` rather than a string, because these are numeric fields and a consumer doing arithmetic
    on them should get "no value" rather than a type it did not expect. It is also the spelling the
    one reachable case already has on the way in: ``max_samples`` is ``np.inf`` exactly when the run
    asked for no limit, and ``Simulator(max_samples=None)`` is how that limit is *requested*, so the
    round trip lands back on its own input.

    The array branch recurses rather than returning ``tolist()`` directly, so a non-finite sample
    inside an array is normalised too.
    """
    normalized = value
    if isinstance(value, Path):
        normalized = str(value)
    elif hasattr(value, "unit") and hasattr(value, "value"):
        normalized = _normalize_json_value(value.value)
    elif isinstance(value, np.ndarray):
        normalized = _normalize_json_value(value.tolist())
    elif isinstance(value, np.generic):
        normalized = _normalize_json_value(value.item())
    elif isinstance(value, dict):
        normalized = {str(key): _normalize_json_value(val) for key, val in value.items()}
    elif isinstance(value, (list, tuple, set)):
        normalized = [_normalize_json_value(item) for item in value]
    if isinstance(normalized, float) and not math.isfinite(normalized):
        normalized = None
    return normalized


def _without_key(document: Any, name: str) -> Any:
    """Return *document* with every entry called *name* removed, at any depth.

    The document is rebuilt rather than edited in place, because the caller's copy is the one that
    goes into the sidecar with everything intact.

    Args:
        document: The record, or any part of one.
        name: The key to remove wherever it appears.

    Returns:
        The same structure without that key.
    """
    if isinstance(document, dict):
        return {key: _without_key(value, name) for key, value in document.items() if key != name}
    if isinstance(document, list):
        return [_without_key(item, name) for item in document]
    return document


def without_injection_parameters(document: Any) -> Any:
    """Return *document* with the injection truth removed, at any depth.

    Both kinds of it: the signals' source parameters and the glitches' per-event catalogue. Which
    transients a released file holds is as much an answer to a blind challenge as the parameters of
    the signals in it, so the two are withheld together and released together.

    Depth matters: see :data:`INJECTION_PARAMETERS_KEY`.

    Args:
        document: The record, or any part of one.

    Returns:
        The same structure without either key.
    """
    document = _without_key(_without_key(document, INJECTION_PARAMETERS_KEY), GLITCH_INJECTIONS_KEY)
    for key in GAP_INJECTION_KEYS:
        document = _without_key(document, key)
    return document


def embeddable_metadata(metadata: dict[str, Any], *, include_injection_parameters: bool = False) -> dict[str, Any]:
    """Return the copy of a metadata record that may be written inside a data file.

    What it drops, and why, is in :data:`_REPLAY_STATE_KEY`, :data:`_SELF_REFERENTIAL_KEYS` and
    :data:`INJECTION_PARAMETERS_KEY`. Everything else the run recorded is kept, so the embedded copy
    still names the configuration, the seeds, the software versions and the outputs -- which is what
    makes the file self-describing, and which is also worth knowing before releasing one: a blind
    challenge whose population is *drawn* rather than loaded from a withheld file is reproducible from
    the configuration and the seed alone, whether or not the parameters themselves are embedded.

    Args:
        metadata: The record, as built for the sidecar.
        include_injection_parameters: Keep the source parameters of the injected signals. False by
            default, so a run has to say that its data is not a blind challenge.

    Returns:
        A JSON-safe copy of the record.
    """
    document = dict(metadata)
    for key in _SELF_REFERENTIAL_KEYS:
        document.pop(key, None)
    document = _without_key(document, _REPLAY_STATE_KEY)
    if not include_injection_parameters:
        document = without_injection_parameters(document)
    document = _normalize_json_value(document)
    outputs = document.get("outputs")
    if isinstance(outputs, list):
        document["outputs"] = [
            {key: value for key, value in record.items() if key not in _SELF_REFERENTIAL_OUTPUT_KEYS}
            if isinstance(record, dict)
            else record
            for record in outputs
        ]
    return document


def embed_metadata_record(
    file_path: Path | str,
    metadata: dict[str, Any],
    *,
    include_injection_parameters: bool = False,
) -> bool:
    """Write a run's metadata record into the data file it describes.

    The only writer of the embedded copy, so that one place decides what a released file may say about
    its run -- and so that a caller cannot embed a record by reaching past the exclusion of the
    injection parameters, which is the default and has to be asked out of.

    Call it after the samples are written and **before** the file is hashed. It changes the container
    bytes, so a hash taken first describes a file that is never published, and ``gwmock validate``
    would then report every output of every run as a byte mismatch.

    It is a no-op for the formats with nowhere to put a document -- ``.npy`` and ``.gwf``, exactly the
    ones :func:`gwmock.strain_schema.declare_strain_schema` skips -- so a caller writing several
    formats does not branch on the format.

    Args:
        file_path: The artifact to write into.
        metadata: The record, as built for the sidecar.
        include_injection_parameters: Embed the source parameters of the injected signals too.

    Returns:
        True if the record was embedded, False if the format cannot carry one.

    Raises:
        FileNotFoundError: If the artifact does not exist. Embedding describes an artifact that was
            already written; creating one here would publish a file holding metadata and no data.
    """
    from gwmock.strain_schema import (  # noqa: PLC0415  # deferred to keep the import graph acyclic
        RUN_METADATA_ATTRIBUTE,
        carries_strain_schema,
    )

    artifact = Path(file_path)
    if not carries_strain_schema(artifact):
        return False
    if not artifact.exists():
        raise FileNotFoundError(f"Cannot embed a metadata record in a file that does not exist: {artifact}")

    document = json.dumps(
        embeddable_metadata(metadata, include_injection_parameters=include_injection_parameters),
        sort_keys=True,
    )

    from gwmock_data import hdf5  # noqa: PLC0415

    hdf5.update_attrs(artifact, {"": {RUN_METADATA_ATTRIBUTE: document}})
    return True
