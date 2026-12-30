"""Configuration of one simulator and of its output, and the errors for simulators that were removed."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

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
