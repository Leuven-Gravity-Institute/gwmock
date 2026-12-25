"""
Utility functions to load and save configuration files.
"""

from __future__ import annotations

import importlib.resources
import logging
import math
import warnings
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError, field_validator, model_validator

logger = logging.getLogger("gwmock")

_LEGACY_SIMULATORS_MIGRATION_URL = "https://leuven-gravity-institute.github.io/gwmock/user-guide/orchestration/"
_LEGACY_SIMULATORS_REMOVAL_VERSION = "v0.5.0"

_REMOVED_SIGNAL_SIMULATOR_CLASS_SPECS = frozenset(
    {
        "SignalSimulator",
        "gwmock.signal.SignalSimulator",
        "gwmock.signal.base.SignalSimulator",
        "gwmock.signal:SignalSimulator",
        "gwmock.signal.base:SignalSimulator",
        "CBCSignalSimulator",
        "gwmock.signal.CBCSignalSimulator",
        "gwmock.signal.cbc.CBCSignalSimulator",
        "gwmock.signal:CBCSignalSimulator",
        "gwmock.signal.cbc:CBCSignalSimulator",
    }
)

_REMOVED_NOISE_SIMULATOR_CLASS_SPECS = frozenset(
    {
        "NoiseSimulator",
        "gwmock.noise.NoiseSimulator",
        "gwmock.noise.base.NoiseSimulator",
        "gwmock.noise:NoiseSimulator",
        "gwmock.noise.base:NoiseSimulator",
        "ColoredNoiseSimulator",
        "gwmock.noise.ColoredNoiseSimulator",
        "gwmock.noise.colored_noise.ColoredNoiseSimulator",
        "gwmock.noise:ColoredNoiseSimulator",
        "gwmock.noise.colored_noise:ColoredNoiseSimulator",
        "CorrelatedNoiseSimulator",
        "gwmock.noise.CorrelatedNoiseSimulator",
        "gwmock.noise.correlated_noise.CorrelatedNoiseSimulator",
        "gwmock.noise:CorrelatedNoiseSimulator",
        "gwmock.noise.correlated_noise:CorrelatedNoiseSimulator",
        "StationaryGaussianNoiseSimulator",
        "gwmock.noise.StationaryGaussianNoiseSimulator",
        "gwmock.noise.stationary_gaussian.StationaryGaussianNoiseSimulator",
        "gwmock.noise:StationaryGaussianNoiseSimulator",
        "gwmock.noise.stationary_gaussian:StationaryGaussianNoiseSimulator",
    }
)


def _raise_removed_signal_simulator_error(class_spec: str) -> None:
    raise ValueError(
        f"Legacy 'simulators.signal.class: {class_spec}' is no longer supported because "
        "the in-tree signal simulator classes have been removed. Migrate this config to the adapter-backed "
        "'orchestration' schema using 'orchestration.population', 'orchestration.signal', and "
        "'orchestration.noise'."
    )


def _raise_removed_noise_simulator_error(class_spec: str) -> None:
    raise ValueError(
        f"Legacy 'simulators.noise.class: {class_spec}' is no longer supported because "
        "the in-tree noise simulator classes have been removed. Use 'orchestration.noise' for new runs, "
        "or point 'simulators.noise.class' at a public 'gwmock_noise.*' class instead."
    )


class SimulatorOutputConfig(BaseModel):
    """Configuration for simulator output handling."""

    file_name: str | list[str] = Field(
        ...,
        description=(
            "Output file name template (supports {{ variable }} placeholders), "
            "or a pre-resolved list of filenames as stored in batch metadata."
        ),
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict, description="Output-specific arguments (e.g., channel name)"
    )
    output_directory: str | None = Field(
        default=None, description="Optional directory override for this simulator's output"
    )
    metadata_directory: str | None = Field(
        default=None, description="Optional directory override for this simulator's metadata"
    )

    # Allow unknown fields
    model_config = ConfigDict(extra="allow")


class SimulatorConfig(BaseModel):
    """Configuration for a single simulator."""

    class_: str = Field(alias="class", description="Simulator class name or full import path")
    arguments: dict[str, Any] = Field(default_factory=dict, description="Arguments passed to simulator constructor")
    output: SimulatorOutputConfig = Field(
        default_factory=lambda: SimulatorOutputConfig(file_name="output-{{counter}}.hdf5"),
        description="Output configuration for this simulator",
    )

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    @field_validator("class_", mode="before")
    @classmethod
    def validate_class_name(cls, v: str) -> str:
        """Validate class specification is non-empty."""
        if not isinstance(v, str) or not v.strip():
            raise ValueError("'class' must be a non-empty string")
        return v


class PopulationPart(BaseModel):
    """Which part of a split signal stream a run is: part ``index`` of ``count``, counted from 1."""

    index: int = Field(..., ge=1, description="Which part this run is, from 1 to count")
    count: int = Field(..., ge=1, description="How many parts the stream is split into")

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate_index(self) -> PopulationPart:
        if self.index > self.count:
            raise ValueError(f"there is no part {self.index} of {self.count}: parts are numbered 1 to {self.count}")
        return self


class PopulationConfig(BaseModel):
    """Adapter-backed population configuration."""

    backend: str = Field(..., description="Public gwmock-pop backend or loader name")
    n_samples: int | None = Field(
        default=None,
        alias="n-samples",
        description="Number of population events to draw. Omit to load the full catalogue (file-backed loaders only).",
    )
    source_type: str | None = Field(default=None, alias="source-type", description="Optional explicit source type")
    sort_by: str | None = Field(default="coa_time", alias="sort-by", description="Event ordering key")
    arguments: dict[str, Any] = Field(default_factory=dict, description="Arguments passed to the population backend")
    part: PopulationPart | None = Field(
        default=None,
        description=(
            "Generate only one part of the population's events. Set by 'gwmock simulate --part', which also "
            "gives the part directories of its own, and recorded so that the part can be reproduced."
        ),
    )

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    @field_validator("backend", mode="before")
    @classmethod
    def validate_backend_name(cls, v: str) -> str:
        """Validate the backend identifier is non-empty."""
        if not isinstance(v, str) or not v.strip():
            raise ValueError("'backend' must be a non-empty string")
        return v

    @field_validator("n_samples")
    @classmethod
    def validate_n_samples(cls, v: int | None) -> int | None:
        """Reject n_samples=0 or negative; None means load the full catalogue."""
        if v is not None and v <= 0:
            raise ValueError("'n-samples' must be a positive integer")
        return v


class ProjectionEffectsConfig(BaseModel):
    """Which physical effects the detector projection includes: ``orchestration.signal.effects``.

    The configuration form of gwmock-signal's ``ProjectionEffects``, one key per field, with its
    defaults: every effect on. A misspelled key is refused rather than ignored, because an effect
    left on by a typo changes the data while the run looks normal.
    """

    earth_rotation: bool = Field(
        default=True,
        alias="earth-rotation",
        description=(
            "The antenna pattern and the geocentre-to-detector delay follow the Earth's rotation sample "
            "by sample. Off, both are held at the span's midpoint, which suits only a signal of seconds."
        ),
    )
    finite_arm_length: bool = Field(
        default=True,
        alias="finite-arm-length",
        description=(
            "Each arm responds to the strain averaged along the light's round trip to its end mirror and "
            "back, rather than to the strain at the vertex. Needs every detector's arm length."
        ),
    )
    source_precession: bool = Field(
        default=True,
        alias="source-precession",
        description=(
            "The J2000 source direction is precessed to the epoch of date before the Earth's orientation "
            "is applied, as LALPulsar's barycentring does."
        ),
    )
    roemer_delay: bool = Field(
        default=True,
        alias="roemer-delay",
        description="The light-travel time between the geocentre and the solar-system barycentre.",
    )
    einstein_delay: bool = Field(
        default=True,
        alias="einstein-delay",
        description="The relativistic time dilation of the Earth's clock, TDB minus TT.",
    )
    shapiro_delay: bool = Field(
        default=True,
        alias="shapiro-delay",
        description="The Sun's gravitational delay.",
    )

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)

    def to_projection_effects(self) -> Any:
        """Return these settings as the ``gwmock_signal`` ``ProjectionEffects`` they describe.

        Imported here rather than at module scope, so loading a configuration does not import the
        signal package.
        """
        from gwmock_signal.projection import ProjectionEffects  # noqa: PLC0415

        return ProjectionEffects(**self.model_dump(by_alias=False))


#: The top-level key that chose the Earth's rotation before ``effects`` existed, in both spellings the
#: model accepts.
_DEPRECATED_EARTH_ROTATION_KEYS = ("earth-rotation", "earth_rotation")


class SignalConfig(BaseModel):
    """Adapter-backed signal configuration."""

    backend: str | None = Field(
        default=None,
        description="Optional public gwmock-signal backend alias, entry point, or import path",
    )
    source_type: str | None = Field(
        default=None,
        alias="source-type",
        description="Optional source type for signal-only orchestration, e.g. 'sgwb'.",
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments passed to the gwmock-signal backend constructor.",
    )
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="Fixed signal parameters passed to the backend simulate method.",
    )
    waveform_model: str | None = Field(default=None, alias="waveform-model", description="Waveform model name")
    waveform_backend: str | None = Field(
        default=None,
        alias="waveform-backend",
        description=(
            "Which waveform library generates the polarizations: a built-in alias "
            "('lal', 'pycbc', 'ripple', 'gwsignal'), an entry point in 'gwmock.waveform', or a "
            "'module:Class' reference. Defaults to LAL where lalsuite is installed; where it is not, to ripple "
            "if the jax extra is installed, and otherwise the run stops with an error naming both. Note this "
            "selects a library, not a "
            "compute device: 'ripple' generates with ripple through the same per-event path."
        ),
    )
    waveform_backend_arguments: dict[str, Any] = Field(
        default_factory=dict,
        alias="waveform-backend-arguments",
        description=(
            "Constructor arguments for the waveform backend, e.g. 'f_ref', 'ringdown_fraction', "
            "'segment_duration', or ripple's 'taper_fraction'. Distinct from 'arguments', which "
            "goes to the simulator rather than to the waveform backend."
        ),
    )
    projection_backend: str | None = Field(
        default=None,
        alias="projection-backend",
        description=(
            "Which implementation projects the polarizations onto the detectors: 'numpy' (the "
            "host path, and what a run does today) or 'jax'. The two agree to ~1e-10 of peak, so "
            "this chooses a speed and not an answer -- and projection is where a long segment "
            "spends almost all of its time. Omit it to leave the choice to the gwmock-signal "
            "backend, which is the host path for compact binaries. Needs only JAX, not ripple; "
            "whether that JAX runs on a CPU or a GPU depends on which JAX is installed."
        ),
    )
    waveform_arguments: dict[str, Any] = Field(
        default_factory=dict,
        alias="waveform-arguments",
        description=(
            "Fixed waveform arguments merged into every event's parameters and passed to gwmock-signal. "
            "A key the waveform backend does not accept stops the run; backend constructor settings "
            "such as 'f_ref' belong under 'waveform-backend-arguments'."
        ),
    )
    ignored_population_columns: list[str] = Field(
        default_factory=list,
        alias="ignored-population-columns",
        description=(
            "Population columns that are not waveform inputs and may be left out of the waveform "
            "call. A column the waveform does not read stops the run unless it is population-only "
            "(redshift, labels), restates a column the waveform reads and agrees with it (source-frame "
            "masses, spin magnitudes and tilts, theta_jn, a per-event f_ref), or is listed here."
        ),
    )
    waveform_options: dict[str, Any] = Field(
        default_factory=dict,
        alias="waveform-options",
        description=(
            "Extra waveform options (e.g. LAL dictionary entries such as ModeArray) "
            "passed to gwmock-signal as its waveform_arguments parameter"
        ),
    )
    detectors: list[str] = Field(..., description="Detector names or detector config paths")
    minimum_frequency: float = Field(default=5.0, alias="minimum-frequency", description="Minimum waveform frequency")
    effects: ProjectionEffectsConfig = Field(
        default_factory=ProjectionEffectsConfig,
        description=(
            "Which physical effects the detector projection includes: 'earth-rotation', "
            "'finite-arm-length', 'source-precession', 'roemer-delay', 'einstein-delay' and "
            "'shapiro-delay', each true by default. Set all six false for the long-wavelength "
            "convention of LAL's, Bilby's and PyCBC's default projection. The top-level "
            "'earth-rotation' key this replaces is still read, with a deprecation warning."
        ),
    )
    execution: str = Field(
        default="per-event",
        alias="execution",
        description=(
            "How the segment's events are generated: 'per-event' (default) calls the backend once "
            "per event, 'batched' generates them together through gwmock-signal's batched path, "
            "which is what makes GPU execution possible. Distinct from 'waveform-backend', which "
            "chooses the library: 'batched' always generates with ripple, and whether that runs on "
            "a GPU depends on the JAX device available, not on this setting."
        ),
    )
    output: SimulatorOutputConfig = Field(
        default_factory=lambda: SimulatorOutputConfig(
            # HDF5 by default: it is the format gwmock produces, and the one its own tooling reads
            # without a frame library. GWF remains fully supported and is selected the same way any
            # format is, by naming it here -- it exists so other gravitational-wave pipelines can read
            # what gwmock writes, not because a run needs it.
            file_name="signal-{{ detectors }}-{{ start_time }}-{{ duration }}.hdf5",
            output_directory="signal",
            arguments={"channel": "{{ detectors }}:STRAIN"},
        ),
        description="Signal output configuration",
    )

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    @field_validator("detectors")
    @classmethod
    def validate_detectors(cls, v: list[str]) -> list[str]:
        """Require at least one detector."""
        if not v:
            raise ValueError("'detectors' must contain at least one detector")
        return v

    @field_validator("projection_backend")
    @classmethod
    def validate_projection_backend(cls, v: str | None) -> str | None:
        """Reject an unknown projection backend rather than passing the name downstream.

        Checked against gwmock-signal's own list, so this cannot accept a name the projection
        would then refuse. ``None`` means the setting is absent, which is not the same as
        naming the default: it leaves each backend on whatever it chooses for itself.
        """
        if v is None:
            return None
        from gwmock.signal.projection_backend import validate_projection_backend_name  # noqa: PLC0415

        return validate_projection_backend_name(v)

    @model_validator(mode="before")
    @classmethod
    def _read_deprecated_earth_rotation(cls, data: Any) -> Any:
        """Read the top-level ``earth-rotation`` key into ``effects``, warning that it is deprecated.

        It chose the one projection effect gwmock-signal had before ``ProjectionEffects``. Given
        alone it still means what it did, and sets ``effects.earth-rotation``. Given alongside
        ``effects`` it is refused rather than merged: which of the two wins would be a rule the
        reader has to know, and the configuration would say the same thing in two places.

        The warning is a ``FutureWarning`` rather than a ``DeprecationWarning`` because the reader
        is whoever wrote the configuration, and Python hides a ``DeprecationWarning`` raised inside
        a library from everyone but that library's developers.
        """
        if not isinstance(data, dict):
            return data
        given = [key for key in _DEPRECATED_EARTH_ROTATION_KEYS if key in data]
        if not given:
            return data
        if len(given) > 1:
            raise ValueError("'earth-rotation' is given twice, as 'earth-rotation' and 'earth_rotation'")
        key = given[0]
        if "effects" in data:
            raise ValueError(
                f"'{key}' and 'effects' are both given. The top-level '{key}' is a deprecated "
                "spelling of 'effects.earth-rotation'; move its value there and remove it."
            )
        warnings.warn(
            f"orchestration.signal.{key} is deprecated; write it as 'effects: {{earth-rotation: ...}}' "
            "instead. The other projection effects are not set by it, and are all on unless 'effects' "
            "turns them off.",
            FutureWarning,
            stacklevel=2,
        )
        remaining = {name: value for name, value in data.items() if name != key}
        return {**remaining, "effects": {"earth-rotation": data[key]}}

    @model_validator(mode="after")
    def _validate_projection_backend_is_usable(self) -> SignalConfig:
        """Refuse a device projection this run could not perform, while parsing rather than later.

        Both conditions are enforced by gwmock-signal too, and would be caught there. The point
        of repeating them is *when*: from inside the projection they surface after the population
        is drawn and the earlier segments are already written, and the message is about a
        function argument rather than about the setting that chose it.
        """
        if self.projection_backend != "jax":
            return self
        if not self.effects.earth_rotation:
            raise ValueError(
                "'projection-backend: jax' is only available with 'effects.earth-rotation: true'. The "
                "constant-pattern branch applies one frequency-domain phase shift for the whole "
                "span and has no device implementation; it is also the cheap branch, being the "
                "one that skips the resampler. Set 'effects.earth-rotation: true', or use "
                "'projection-backend: numpy'."
            )

        from gwmock.signal.projection_backend import require_projection_backend_runnable  # noqa: PLC0415

        require_projection_backend_runnable(self.projection_backend)
        return self

    @field_validator("ignored_population_columns")
    @classmethod
    def validate_ignored_population_columns(cls, v: list[str]) -> list[str]:
        """Refuse an entry that cannot mean what it says.

        A column the waveform reads is never left out, so listing one would read as an instruction
        the run silently does not follow.
        """
        from gwmock.signal.device_chunks import BATCHED_PARAMETERS, canonicalise_parameters  # noqa: PLC0415

        blank = [name for name in v if not isinstance(name, str) or not name.strip()]
        if blank:
            raise ValueError("'ignored-population-columns' entries must be non-empty column names")
        duplicated = sorted({name for name in v if v.count(name) > 1})
        if duplicated:
            raise ValueError(f"'ignored-population-columns' lists {', '.join(duplicated)} more than once")
        read = sorted(name for name in v if next(iter(canonicalise_parameters({name: 0}))) in BATCHED_PARAMETERS)
        if read:
            raise ValueError(
                f"'ignored-population-columns' lists {', '.join(read)}, which the waveform reads; a "
                "column the waveform reads is never left out. Remove it from the list."
            )
        return v

    @field_validator("execution")
    @classmethod
    def validate_execution(cls, v: str) -> str:
        """Reject an unknown execution mode rather than silently falling back to per-event.

        A typo here would otherwise leave the run on the default path while the author believed
        they had switched it, and the output would look entirely normal.
        """
        allowed = {"per-event", "batched"}
        if v not in allowed:
            raise ValueError(f"'execution' must be one of {sorted(allowed)}, got {v!r}")
        return v


#: Keys the default noise backend reads from ``orchestration.noise.arguments`` (after hyphens are
#: normalised to underscores). ``detectors`` and ``seed`` are resolved by the orchestrator itself;
#: the rest are forwarded to ``NoiseAdapter.build_config`` and ``NoiseAdapter.open_stream``. Any
#: other key is rejected, because it would otherwise be ignored and the run would look normal while
#: generating noise from a setting the author never made. A custom ``noise.backend`` receives the
#: arguments as constructor keywords instead, so it is the constructor that decides what it accepts.
DEFAULT_NOISE_ARGUMENT_KEYS = frozenset(
    {
        "detectors",
        "seed",
        "psd_file",
        "psd_schedule",
        "psd_files",
        "csd_files",
        "low_frequency_cutoff",
        "high_frequency_cutoff",
        "fill_below_cutoff",
        "spectral_lines",
        "glitches",
    }
)


def check_default_noise_arguments(arguments: dict[str, Any]) -> None:
    """Raise if the default noise backend would refuse, or ignore, a key in *arguments*.

    Checked when the configuration is loaded, so a misnamed key fails ``gwmock simulate`` and
    ``gwmock validate`` before anything is generated rather than partway into a run. Covers the
    top-level keys and the keys of each ``glitches`` entry, which gwmock-noise passes to the glitch
    model's constructor as keyword arguments: ``minimum_frequency`` there is a ``TypeError`` at run
    time, because the glitch models, like the noise itself, call their floor
    ``low_frequency_cutoff``. A glitch entry with a ``population`` key names a population
    registered in gwmock-noise and expands to its class models; gwmock-noise checks it in full here,
    including any pinned ``digest``, so a population that has changed is refused at load time.

    Args:
        arguments: ``orchestration.noise.arguments`` as written.

    Raises:
        ValueError: If a top-level key is not one the default backend reads, a glitch entry names an
            unknown ``kind``, a glitch entry has a key its model does not accept, gwmock-noise
            refuses a ``population`` entry, or ``fill_below_cutoff`` is not a boolean or is on for noise
            that cannot be filled.
    """
    unrecognised = sorted(key for key in arguments if key.replace("-", "_") not in DEFAULT_NOISE_ARGUMENT_KEYS)
    if unrecognised:
        raise ValueError(
            f"Unrecognised noise.arguments key(s) for the default noise backend: {', '.join(unrecognised)}. "
            f"Recognised keys: {', '.join(sorted(DEFAULT_NOISE_ARGUMENT_KEYS))}."
        )
    given = {key.replace("-", "_"): value for key, value in arguments.items()}
    if "fill_below_cutoff" in given:
        from gwmock.noise.adapter import check_fill_below_cutoff  # noqa: PLC0415

        try:
            check_fill_below_cutoff(
                given["fill_below_cutoff"],
                coloured=bool(given.get("psd_file") or given.get("psd_schedule")),
                correlated=bool(given.get("psd_files") or given.get("csd_files")),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"noise.arguments: {error}") from error
    glitches = given.get("glitches")
    if not isinstance(glitches, list):
        # The type itself is gwmock-noise's to refuse, with its own message.
        return
    import inspect  # noqa: PLC0415

    from gwmock_noise.glitches.models import supported_glitch_kinds  # noqa: PLC0415

    kinds = supported_glitch_kinds()
    for index, entry in enumerate(glitches):
        if not isinstance(entry, dict):
            continue
        if "population" in entry:
            _check_glitch_population_entry(index, entry)
            continue
        kind = entry.get("kind")
        if kind not in kinds:
            raise ValueError(
                f"noise.arguments.glitches[{index}] has kind {kind!r}; the supported kinds are "
                f"{', '.join(sorted(kinds))}."
            )
        parameters = inspect.signature(kinds[kind]).parameters
        if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
            continue
        rejected = sorted(key for key in entry if key != "kind" and key not in parameters)
        if rejected:
            raise ValueError(
                f"noise.arguments.glitches[{index}] (kind {kind!r}) has key(s) the glitch model does not "
                f"accept: {', '.join(rejected)}. Accepted keys: {', '.join(sorted(parameters))}. The "
                "frequency floor is 'low_frequency_cutoff'."
            )


def _check_glitch_population_entry(index: int, entry: dict[str, Any]) -> None:
    """Expand one ``population`` glitch entry with gwmock-noise, as the run will, and report its refusal.

    Args:
        index: The entry's position in ``glitches``, for the message.
        entry: The entry as written.

    Raises:
        ValueError: If gwmock-noise refuses the entry.
    """
    from gwmock_noise.glitches.models import normalize_glitch_models  # noqa: PLC0415

    try:
        normalize_glitch_models([entry])
    except (TypeError, ValueError, OSError) as error:
        # OSError: a population's models read their noise curve when built, so a missing file or an
        # unreachable URL surfaces here.
        raise ValueError(f"noise.arguments.glitches[{index}] (population {entry['population']!r}): {error}") from error


class NoiseAdapterConfig(BaseModel):
    """Adapter-backed noise configuration."""

    backend: str | None = Field(
        default=None,
        description="Optional public gwmock-noise backend alias, entry point, or import path",
    )
    arguments: dict[str, Any] = Field(default_factory=dict, description="Arguments passed to the gwmock-noise adapter")
    output: SimulatorOutputConfig = Field(
        default_factory=lambda: SimulatorOutputConfig(
            # HDF5 by default, as for signal output above.
            file_name="noise-{{ counter }}.hdf5",
            output_directory="noise",
            arguments={"channel": "MOCK_NOISE"},
        ),
        description="Noise output configuration",
    )

    @model_validator(mode="after")
    def _validate_default_backend_arguments(self) -> NoiseAdapterConfig:
        """Refuse, at load time, arguments the default noise backend would reject or ignore."""
        if self.backend is None:
            check_default_noise_arguments(self.arguments)
        return self

    model_config = ConfigDict(extra="allow", populate_by_name=True)


class MaintenanceConfig(BaseModel):
    """Planned maintenance of a duty cycle (``orchestration.duty-cycle.maintenance``).

    Each field left unset takes gwmock-noise's default (``gwmock_noise.duty_cycle.MaintenanceSchedule``),
    so the defaults are defined in one place.
    """

    strategy: Literal["coincident", "rotating", "none"] | None = Field(
        default=None,
        description="'coincident' maintains every interferometer together; 'rotating' one after another; 'none' never.",
    )
    period: float | None = Field(default=None, description="Seconds between successive windows of one interferometer.")
    duration: float | None = Field(default=None, description="Seconds one interferometer's window lasts.")
    offset: float | None = Field(
        default=None, description="Opening time of the windows, GPS seconds modulo the period."
    )

    model_config = ConfigDict(extra="forbid")


class DutyCycleConfig(BaseModel):
    """When each interferometer observes (``orchestration.duty-cycle``).

    The model is gwmock-noise's ``DutyCycleModel``: unplanned unlocks as a continuous-time Markov chain
    with correlated unlocks, and planned maintenance laid over it. Each model field left unset takes
    gwmock-noise's default. The run draws one realization over its whole span, so every frame of a
    run, a resumed one included, sees the same duty cycle. It writes a state-vector channel per
    interferometer and frame, the run's observing segments, and an ``observing`` flag on every
    injected signal and glitch. Unless ``mask-strain`` is off, the strain written outside an
    interferometer's science segments is NaN.
    """

    mean_uptime: float | None = Field(default=None, alias="mean-uptime", description="Mean unplanned lock, seconds.")
    mean_downtime: float | None = Field(default=None, alias="mean-downtime", description="Mean unplanned gap, seconds.")
    correlated_downtime_fraction: float | None = Field(
        default=None,
        alias="correlated-downtime-fraction",
        description="Share of unplanned downtime caused by unlocks that take every observing interferometer down.",
    )
    maintenance: MaintenanceConfig = Field(default_factory=MaintenanceConfig)
    seed: int | None = Field(
        default=None,
        description="Seed of the duty cycle. Unset, it is derived from the noise seed.",
    )
    sampling_frequency: float = Field(
        default=16.0,
        alias="sampling-frequency",
        description="Samples per second of the state-vector channel; LIGO's calibrated state vector is 16 Hz.",
    )
    mask_strain: bool = Field(
        default=True,
        alias="mask-strain",
        description=(
            "Write NaN in every strain sample outside its interferometer's science segments (the whole "
            "seconds inside each observing interval), as open data does, so a pipeline that ignores the "
            "state vector and the segments cannot analyse that time unaware. Off, the strain is written in "
            "full, as a pipeline that filters continuously and reads the state vector needs."
        ),
    )
    output: SimulatorOutputConfig = Field(
        default_factory=lambda: SimulatorOutputConfig(
            file_name="duty-cycle-{{ detectors }}-{{ counter }}.hdf5",
            output_directory="duty-cycle",
            arguments={"channel": "STATE_VECTOR"},
        ),
        description="State-vector output. The channel is written as '<interferometer>:<channel>'.",
    )

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @model_validator(mode="after")
    def _validate_model(self) -> DutyCycleConfig:
        """Build the gwmock-noise model, so an invalid value fails at load time."""
        self.to_model()
        if not (math.isfinite(self.sampling_frequency) and self.sampling_frequency > 0.0):
            raise ValueError(
                f"duty-cycle sampling-frequency must be positive and finite, not {self.sampling_frequency!r}."
            )
        return self

    def to_model(self) -> Any:
        """Return the ``gwmock_noise.duty_cycle.DutyCycleModel`` this configuration describes."""
        from gwmock_noise.duty_cycle import DutyCycleModel, MaintenanceSchedule  # noqa: PLC0415

        schedule = MaintenanceSchedule(**self.maintenance.model_dump(exclude_none=True))
        fields = self.model_dump(
            include={"mean_uptime", "mean_downtime", "correlated_downtime_fraction"}, exclude_none=True
        )
        return DutyCycleModel(**fields, maintenance=schedule)


class OrchestrationConfig(BaseModel):
    """Composite adapter-backed orchestration configuration."""

    noise: NoiseAdapterConfig | None = None
    population: PopulationConfig | None = None
    signal: SignalConfig | None = None
    duty_cycle: DutyCycleConfig | None = Field(default=None, alias="duty-cycle")
    include_injection_parameters: bool = Field(
        default=False,
        alias="include-injection-parameters",
        description=(
            "Embed the source parameters of the injected signals in the HDF5 output as well as in the "
            "metadata sidecar. False by default: a blind mock data challenge is released as the data "
            "files alone, and those parameters are the answer its participants are asked to find. Set "
            "it for data generated for a different purpose -- a training set, a benchmark, a released "
            "'solved' challenge. It does not change the sidecar, which always records them."
        ),
    )

    @model_validator(mode="after")
    def _validate_combinations(self) -> OrchestrationConfig:
        if self.noise is None and self.population is None and self.signal is None:
            raise ValueError("orchestration must define at least one of: noise, population, signal")
        if self.duty_cycle is not None and self.noise is None and self.signal is None:
            raise ValueError(
                "orchestration.duty-cycle needs the interferometers of orchestration.noise or orchestration.signal."
            )
        if self.signal is not None and self.population is None and self.signal.source_type != "sgwb":
            raise ValueError(
                "orchestration.signal without orchestration.population is only supported when "
                "signal.source_type is 'sgwb'; other source types require orchestration.population "
                "and will fail in AdapterOrchestrator._simulate()"
            )
        return self

    model_config = ConfigDict(extra="allow", populate_by_name=True)


class MetadataSettings(BaseModel):
    """How a run writes its metadata records (``globals.metadata``).

    ``split`` (default ``true``) writes each record as two files: the shareable record under the usual
    name, with no user name, no host name, no absolute path and a reduced host fingerprint, and a
    private details file beside it holding those. ``false`` writes one combined record, the layout
    gwmock wrote before the split existed.

    ``embed`` (default ``true``) also writes the shareable record into each HDF5 output, so a file
    handed on says which run wrote it. ``false`` leaves it out: the embedded record keeps the
    configuration and the seeds, from which a population drawn from a public catalogue can be
    reproduced, so data released for a blind challenge should carry none. The record is still written
    beside the outputs.

    Unknown keys are refused rather than ignored, and each value must be a boolean -- ``1`` or ``"yes"``
    is refused rather than coerced -- so a misspelt switch cannot silently leave a run writing the layout
    its author meant to turn off.
    """

    split: StrictBool = Field(
        default=True,
        description="Write each metadata record as a shareable record plus a private details file "
        "(true, the default), or as one combined record (false).",
    )
    embed: StrictBool = Field(
        default=True,
        description="Write the shareable record into each HDF5 output (true, the default), or leave the "
        "outputs without one (false), as data released for a blind challenge should be.",
    )

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class GlobalsConfig(BaseModel):
    """Global configuration applying to all simulators.

    This configuration provides universal directory settings and fallback arguments
    for simulators and output handlers. The simulator_arguments and output_arguments
    are agnostic to simulator type, supporting both time-series and population simulators.
    """

    working_directory: str = Field(
        default=".", alias="working-directory", description="Base working directory for all output"
    )
    output_directory: str | None = Field(
        default=None, alias="output-directory", description="Default output directory (can be overridden per simulator)"
    )
    metadata_directory: str | None = Field(
        default=None,
        alias="metadata-directory",
        description="Default metadata directory (can be overridden per simulator)",
    )
    simulator_arguments: dict[str, Any] = Field(
        default_factory=dict,
        alias="simulator-arguments",
        description="Global default arguments for simulators (e.g., sampling-frequency, duration, seed). "
        "Simulator-specific arguments override these.",
    )
    output_arguments: dict[str, Any] = Field(
        default_factory=dict,
        alias="output-arguments",
        description="Global default arguments for output handlers (e.g., channel names). "
        "Simulator-specific output arguments override these.",
    )
    # None rather than a default instance, so a config that does not set it records no `metadata`
    # key: the snapshot of the config in every record stays what the user wrote.
    metadata: MetadataSettings | None = Field(
        default=None,
        description="How metadata records are written; see MetadataSettings.",
    )

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    @property
    def split_metadata(self) -> bool:
        """Whether this run writes shareable records with private details files beside them."""
        return True if self.metadata is None else self.metadata.split

    @property
    def embed_metadata(self) -> bool:
        """Whether this run writes its shareable record into each HDF5 output."""
        return True if self.metadata is None else self.metadata.embed


class ChunkConfig(BaseModel):
    """Configuration for splitting a signal stream's events between the tasks of a job array."""

    enabled: bool = Field(default=False, description="Split a signal stream into parts that run as array tasks")
    n_chunks: int = Field(
        default=1, alias="n-chunks", description="Number of parts, the n of 'gwmock simulate --part k/n'"
    )
    parallel: bool = Field(
        default=True, description="Submit the parts as a job array; false submits the stream as one job"
    )
    max_running: int | None = Field(
        default=None, ge=1, alias="max-running", description="Number of parts that may run at once"
    )

    @field_validator("n_chunks")
    @classmethod
    def validate_n_chunks(cls, v: int) -> int:
        if v < 1:
            raise ValueError("n-chunks must be at least 1")
        return v

    def refuse_limit_without_effect(self, what: str) -> None:
        """Refuse 'max-running' where *what* could be split and is not, unless ``enabled: false`` keeps it for later.

        Raises:
            ValueError: If the limit would have no effect.
        """
        if self.max_running is None:
            return
        if "enabled" not in self.model_fields_set:
            raise ValueError(
                f"'chunks' of {what} has 'max-running' but not 'enabled'. Add 'enabled: true' and 'n-chunks' to split "
                "it, or 'enabled: false' to keep the number for later."
            )
        if self.enabled and not self.parallel:
            raise ValueError(f"'max-running' of {what} has no effect with 'parallel: false', which makes it one job.")

    model_config = ConfigDict(extra="allow", populate_by_name=True)


class BatchConfig(BaseModel):
    """Batch configuration applying to all simulators."""

    scheduler: str = Field(
        default="slurm", alias="scheduler", description="Name of the scheduler (`slurm` or `htcondor`)"
    )
    job_name: str = Field(default="gwmock_job", alias="job-name", description="Name of the job")
    resources: dict[str, Any] = Field(
        default_factory=dict,
        alias="resources",
        description="Default resources for the simulation (e.g., nodes, ntasks_per_node, cpus_per_task, mem)",
    )
    submit: dict[str, Any] | None = Field(
        default=None,
        alias="submit",
        description="Additional sbatch options (e.g., account, cluster, time, partition)",
    )
    extra_lines: list[str] | None = Field(
        default=None,
        alias="extra_lines",
        description="Custom lines to insert into the submit script before the simulation command (e.g., module loads, conda activate)",  # pylint: disable=line-too-long
    )
    chunks: ChunkConfig | None = Field(default=None, description="Chunking configuration for parallel execution")

    @model_validator(mode="after")
    def refuse_two_limits(self) -> BatchConfig:
        """Refuse a scheduler's own way to limit the running parts beside 'max-running'."""
        if self.chunks is not None and self.chunks.max_running is not None:
            for key in {**self.resources, **(self.submit or {})}:
                if str(key).lower() in ("array", "max_materialize"):  # HTCondor takes either case
                    raise ValueError(f"The batch settings have both '{key}' and 'max-running' of 'chunks'. Remove one.")
        return self

    model_config = ConfigDict(extra="allow", populate_by_name=True)


class Config(BaseModel):
    """Top-level configuration model."""

    globals: GlobalsConfig = Field(default_factory=GlobalsConfig, description="Global configuration")
    orchestration: OrchestrationConfig = Field(..., description="Adapter-backed orchestration configuration")
    batch: BatchConfig | None = Field(default=None, description="Resources and scheduler configuration")

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    @model_validator(mode="after")
    def _validate_projection_span(self) -> Config:
        """Refuse a segment the device projection could not accept, while parsing.

        The device path extrapolates sidereal time linearly from a single Astropy anchor, which
        is validated up to :data:`~gwmock.signal.projection_backend.MAX_PROJECTION_SPAN_SECONDS`
        and refused beyond it. A run of any length made of ordinary segments is unaffected,
        because each one re-anchors.

        What this catches is a *configured segment* longer than the limit. It is not the whole
        condition: the span the projection measures is the polarization buffer, and a compact
        binary's buffer starts well before its coalescence, so a buffer can be longer than the
        segment it lands in. That case is still caught, from inside gwmock-signal, with a message
        naming the span it was given -- the check here exists because the common case is knowable
        without generating anything.
        """
        signal = self.orchestration.signal
        if signal is None or signal.projection_backend != "jax":
            return self

        from gwmock.signal.projection_backend import MAX_PROJECTION_SPAN_SECONDS  # noqa: PLC0415

        arguments = {key.replace("-", "_"): value for key, value in self.globals.simulator_arguments.items()}
        if "duration" not in arguments:
            return self
        try:
            duration = float(arguments["duration"])
        except (TypeError, ValueError):
            # Not this validator's error to report: an unparsable duration fails where the
            # simulation is set up, with a message about the duration rather than about a
            # projection backend the user may not even have connected to it.
            return self
        if duration > MAX_PROJECTION_SPAN_SECONDS:
            raise ValueError(
                f"'projection-backend: jax' accepts a span of at most "
                f"{MAX_PROJECTION_SPAN_SECONDS:.0f} s and 'globals.simulator-arguments.duration' "
                f"is {duration:.0f} s. The device path extrapolates sidereal time linearly from "
                f"one anchor and is only validated to that span. Use shorter segments -- each one "
                f"re-anchors, so a run of any total length is fine -- or "
                f"'projection-backend: numpy', which asks Astropy for every sample."
            )
        return self

    @model_validator(mode="after")
    def _validate_part(self) -> Config:
        """Refuse a part of a stream whose parts could not add up to the unsplit run."""
        population = self.orchestration.population
        if population is None or population.part is None:
            return self
        if self.orchestration.noise is not None:
            raise ValueError(
                "a run that generates noise or glitches cannot be split into parts: every part would generate the "
                "same noise again, and the parts added together would hold it several times. Put the noise in a "
                "stream of its own and split only the signal stream."
            )
        if self.orchestration.signal is None:
            raise ValueError("a run without orchestration.signal generates no events to split into parts.")
        if self.orchestration.duty_cycle is not None:
            raise ValueError(
                "a run with a duty cycle cannot be split into parts: every part would write the same state vectors "
                "and segment lists. Put the duty cycle in the noise stream."
            )
        if not any(
            key.replace("-", "_") == "seed" and value is not None
            for key, value in self.globals.simulator_arguments.items()
        ):
            raise ValueError(
                "a run split into parts needs 'seed' in globals.simulator-arguments: every part must draw the same "
                "population."
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_simulators(cls, data: Any) -> Any:
        """Reject removed legacy simulator configs before model parsing."""
        if isinstance(data, dict) and "simulators" in data:
            raise ValueError(
                "Legacy 'simulators' configurations are no longer supported. Use the adapter-backed 'orchestration' schema."
            )
        return data


def require_population_path_found(config: Config, config_file: Path) -> None:
    """Refuse a relative population path that is missing where it is read but present beside the file.

    Relative paths in a configuration -- the population, PSD files, the working and output
    directories -- are read from the directory gwmock runs in, not from the configuration file's.
    The bundled examples write their catalogue path from their own directory, so running one in
    place from elsewhere names a file that is not there. That failed deep in the population loader
    with the bare path; this says which directory to run from instead, before anything starts.

    Args:
        config: The loaded configuration.
        config_file: The file it was loaded from.

    Raises:
        DeterministicRefusalError: If the population path is relative, absent from the current
            directory and present relative to *config_file*'s directory.
    """
    from gwmock.utils.errors import DeterministicRefusalError  # noqa: PLC0415

    orchestration = config.orchestration
    population = None if orchestration is None else orchestration.population
    value = None if population is None else (population.arguments or {}).get("path")
    if not isinstance(value, str) or "://" in value or Path(value).is_absolute() or Path(value).exists():
        return
    beside = (config_file.parent / value).resolve()
    if not beside.exists():
        return
    raise DeterministicRefusalError(
        f"The population path {value!r} does not exist from the directory gwmock runs in, "
        f"{Path.cwd()}: relative paths in a configuration are read from there, not from the "
        f"configuration file's directory. It does exist relative to {config_file}. Run gwmock from "
        f"{config_file.parent.resolve()}, give an absolute path, or copy the example with "
        "`gwmock config --get`, which puts the catalogue next to the configuration it writes."
    )


def load_config(file_name: Path, encoding: str = "utf-8") -> Config:
    """Load configuration file with validation.

    Args:
        file_name (Path): File name.
        encoding (str, optional): File encoding. Defaults to "utf-8".

    Returns:
        Config: Validated configuration dataclass.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If the configuration is invalid or cannot be parsed.
    """
    if not file_name.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_name}")
    try:
        with file_name.open(encoding=encoding) as f:
            raw_config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"Failed to parse YAML configuration: {e}") from e

    if not isinstance(raw_config, dict):
        raise ValueError("Configuration must be a YAML dictionary")
    if not {"streams", "sources", "networks"}.isdisjoint(raw_config):
        raise ValueError(
            f"{file_name} declares several streams. Run it with `gwmock simulate` (all streams, or one with "
            "--stream NAME); in Python, read it with gwmock.cli.utils.streams.load_streams."
        )

    # Validate and convert to Config dataclass
    try:
        config = Config(**raw_config)
        logger.info("Configuration loaded and validated")
        return config
    except (ValueError, ValidationError) as e:
        raise ValueError(f"Configuration validation failed: {e}") from e


def save_config(
    file_name: Path, config: Config, overwrite: bool = False, encoding: str = "utf-8", backup: bool = True
) -> None:
    """Save configuration to YAML file safely.

    Args:
        file_name: Path to save configuration to
        config: Config dataclass instance
        overwrite: If True, overwrite existing file
        encoding: File encoding (default: utf-8)
        backup: If True and overwriting, create backup

    Raises:
        FileExistsError: If file exists and overwrite=False
    """
    if file_name.exists() and not overwrite:
        raise FileExistsError(f"File already exists: {file_name}. Use overwrite=True to overwrite.")

    # Create backup if needed
    if file_name.exists() and overwrite and backup:
        backup_path = file_name.with_suffix(f"{file_name.suffix}.backup")
        logger.info("Creating backup: %s", backup_path)
        backup_path.write_text(file_name.read_text(encoding=encoding), encoding=encoding)

    # Atomic write
    temp_file = file_name.with_suffix(f"{file_name.suffix}.tmp")
    try:
        # Convert to dict, excluding internal fields and defaults
        config_dict = config.model_dump(by_alias=True, exclude_none=True, exclude_defaults=True)

        with temp_file.open("w", encoding=encoding) as f:
            yaml.safe_dump(config_dict, f, default_flow_style=False, sort_keys=False)

        temp_file.replace(file_name)
        logger.info("Configuration saved to: %s", file_name)

    except Exception as e:
        if temp_file.exists():
            temp_file.unlink()
        if isinstance(e, OSError):
            # A disk or permission failure is reported as itself, not as a configuration error.
            raise
        raise ValueError(f"Failed to save configuration: {e}") from e


def validate_config(config: dict) -> None:
    """Validate configuration structure and provide helpful error messages.

    Args:
        config (dict): Configuration dictionary to validate

    Raises:
        ValueError: If configuration is invalid with detailed error message
    """
    has_orchestration = "orchestration" in config

    if "simulators" in config:
        raise ValueError(
            "Invalid configuration: legacy 'simulators' is no longer supported; use 'orchestration' instead"
        )

    if not has_orchestration:
        raise ValueError("Invalid configuration: must define 'orchestration'")

    orchestration = config["orchestration"]
    if not isinstance(orchestration, dict):
        raise ValueError("'orchestration' must be a dictionary")

    known_sections = {"population", "signal", "noise"}
    present_sections = known_sections & set(orchestration.keys())
    if not present_sections:
        raise ValueError("'orchestration' must define at least one of: noise, population, signal")
    for section in present_sections:
        if not isinstance(orchestration[section], dict):
            raise ValueError(f"'orchestration.{section}' must be a dictionary")
    if "signal" in orchestration and "population" not in orchestration:
        raise ValueError("'orchestration.signal' requires 'orchestration.population'")

    # Validate globals section if present
    if "globals" in config:
        globals_config = config["globals"]
        if not isinstance(globals_config, dict):
            raise ValueError("'globals' must be a dictionary")

    logger.info("Configuration validation passed")


def resolve_class_path(class_spec: str, section_name: str | None) -> str:
    """Resolve class specification to full module path.

    Args:
        class_spec: Either 'ClassName' or 'third_party.module.ClassName'
        section_name: Section name (e.g., 'noise', 'signal', 'glitch')

    Returns:
        Full path like 'gwmock.noise.ClassName' or 'third_party.module.ClassName'

    Examples:
        resolve_class_path("WhiteNoise", "noise") -> "gwmock.noise.WhiteNoise"
        resolve_class_path("numpy.random.Generator", "noise") -> "numpy.random.Generator"
    """
    if section_name == "signal" and class_spec.strip() in _REMOVED_SIGNAL_SIMULATOR_CLASS_SPECS:
        _raise_removed_signal_simulator_error(class_spec.strip())
    if section_name == "noise" and class_spec.strip() in _REMOVED_NOISE_SIMULATOR_CLASS_SPECS:
        _raise_removed_noise_simulator_error(class_spec.strip())
    if "." not in class_spec and section_name:
        # Just a class name - use section_name as submodule, class imported in __init__.py
        return f"gwmock.{section_name}.{class_spec}"
    # Contains dots - assume it's a third-party package, use as-is
    return class_spec


def merge_parameters(globals_config: GlobalsConfig, simulator_args: dict[str, Any]) -> dict[str, Any]:
    """Merge global and simulator-specific parameters.

    Flattens simulator_arguments from globals into the result, then applies
    simulator-specific overrides.

    Args:
        globals_config: GlobalsConfig dataclass instance
        simulator_args: Simulator-specific arguments dict

    Returns:
        Merged parameters with simulator args taking precedence

    Note:
        Simulator_arguments from globals_config are flattened into the result.
        Directory settings (working-directory, output-directory, metadata-directory)
        are included. Output_arguments are not included (handled separately).
    """
    # Start with directory settings from globals
    merged = {}
    if globals_config.working_directory:
        merged["working-directory"] = globals_config.working_directory
    if globals_config.output_directory:
        merged["output-directory"] = globals_config.output_directory
    if globals_config.metadata_directory:
        merged["metadata-directory"] = globals_config.metadata_directory

    # Flatten simulator_arguments from globals
    merged.update(globals_config.simulator_arguments)

    # Override with simulator-specific arguments (takes precedence)
    merged.update(simulator_args)

    return merged


def get_output_directories(
    globals_config: GlobalsConfig,
    simulator_config: SimulatorConfig,
    simulator_name: str,
    working_directory: Path | None = None,
) -> tuple[Path, Path]:
    """Get output and metadata directories for a simulator.

    Args:
        globals_config: Global configuration
        simulator_config: Simulator-specific configuration
        simulator_name: Name of the simulator
        working_directory: Override working directory (for testing)

    Returns:
        Tuple of (output_directory, metadata_directory)

    Priority (highest to lowest):
        1. Simulator output.output_directory / output.metadata_directory
        2. Global output-directory / metadata-directory
        3. working-directory / output / {simulator_name}

    Examples:
        >>> globals_cfg = GlobalsConfig(working_directory="/data")
        >>> sim_cfg = SimulatorConfig(class_="Noise")
        >>> get_output_directories(globals_cfg, sim_cfg, "noise")
        (Path("/data/output/noise"), Path("/data/output/noise"))
    """
    working_dir = working_directory or Path(globals_config.working_directory)

    # Simulator-specific overrides
    if simulator_config.output.output_directory:
        output_path = Path(simulator_config.output.output_directory)
        # Prepend working_dir if path is relative
        output_directory = output_path if output_path.is_absolute() else working_dir / output_path
    elif globals_config.output_directory:
        output_path = Path(globals_config.output_directory)
        # Prepend working_dir if path is relative
        output_directory = output_path if output_path.is_absolute() else working_dir / output_path
    else:
        output_directory = working_dir / "output" / simulator_name

    if simulator_config.output.metadata_directory:
        metadata_path = Path(simulator_config.output.metadata_directory)
        # Prepend working_dir if path is relative
        metadata_directory = metadata_path if metadata_path.is_absolute() else working_dir / metadata_path
    elif globals_config.metadata_directory:
        metadata_path = Path(globals_config.metadata_directory)
        # Prepend working_dir if path is relative
        metadata_directory = metadata_path if metadata_path.is_absolute() else working_dir / metadata_path
    else:
        metadata_directory = working_dir / "metadata" / simulator_name

    return output_directory, metadata_directory


def get_examples_dir() -> Path:
    """Get the path to the examples directory.

    Returns:
        Path to the examples directory.
    """
    try:
        examples_resource = importlib.resources.files("gwmock") / "examples"
        examples_path = Path(str(examples_resource))
        if examples_path.exists() and list(examples_path.rglob("*.yaml")):
            return examples_path
    except (TypeError, AttributeError):
        logger.warning("Could not access examples via importlib.resources, falling back to filesystem search.")

    try:
        project_root = Path(__file__).resolve().parent.parent.parent.parent.parent
        examples_path = project_root / "examples"
        if examples_path.exists():
            return examples_path
    except Exception:  # pylint: disable=broad-except
        logger.error("Could not determine project root for examples directory.")
    raise FileNotFoundError("Could not locate the examples directory.")
