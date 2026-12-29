"""Configuration of the signal: the waveform and projection backends, and the effects of the projection."""

from __future__ import annotations

import warnings
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from gwmock.cli.utils.simulator_config import SimulatorOutputConfig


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
