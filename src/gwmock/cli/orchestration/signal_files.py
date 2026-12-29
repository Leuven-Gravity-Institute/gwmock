"""The files that a signal segment is written to: their format, their channels and their content."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from gwmock_signal import DetectorStrainStack

from gwmock.cli.orchestration.base import OrchestrationBase
from gwmock.data.time_series.time_series import TimeSeries
from gwmock.strain_schema import declare_strain_schema
from gwmock.utils.errors import DeterministicRefusalError
from gwmock.utils.template import expand_template_variables


class SignalFiles(OrchestrationBase):
    """Writes signal segments."""

    def _save_data(
        self,
        data: TimeSeries,
        file_name: str | Path | np.ndarray[Any, np.dtype[np.object_]],
        **kwargs,
    ) -> None:
        """Persist orchestration signal output through ``DetectorStrainStack.write``."""
        if not isinstance(data, TimeSeries):
            raise DeterministicRefusalError(
                f"AdapterOrchestrator can only save TimeSeries signal data, got {type(data)}."
            )

        if isinstance(file_name, list):
            file_name = np.asarray(file_name, dtype=object)

        channel_names = self._resolve_signal_channels(
            count=data.num_of_channels, channel_spec=kwargs.pop("channel", None)
        )
        if kwargs:
            unsupported = ", ".join(sorted(kwargs))
            raise DeterministicRefusalError(
                f"Signal orchestration output arguments only support channel. Unsupported keys: {unsupported}."
            )

        if isinstance(file_name, (str, Path)):
            output_path = Path(file_name)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            self._build_signal_stack(data=data, channel_names=channel_names).write(
                output_path,
                format=self._infer_signal_output_format(output_path),
            )
            declare_strain_schema(output_path)
            return

        if len(file_name.shape) != 1 or file_name.shape[0] != data.num_of_channels:
            raise DeterministicRefusalError(
                "Resolved signal output paths must be a single path or a one-dimensional array "
                "matching the number of detector channels."
            )

        for index in range(data.num_of_channels):
            detector_name = self.detectors[index]
            output_path = Path(file_name[index])
            output_path.parent.mkdir(parents=True, exist_ok=True)
            self._build_signal_stack(
                data=data,
                detector_names=[detector_name],
                channel_names=channel_names[index : index + 1],
                indices=[index],
            ).write(
                output_path,
                format=self._infer_signal_output_format(output_path),
            )
            declare_strain_schema(output_path)

    @staticmethod
    def _infer_signal_output_format(path: Path) -> Literal["gwf", "hdf5", "npy", "txt"]:
        suffix = path.suffix.lower().lstrip(".")
        if suffix == "h5":
            suffix = "hdf5"
        if suffix not in {"gwf", "hdf5", "npy", "txt"}:
            raise DeterministicRefusalError("Signal output files must end with .gwf, .hdf5, .h5, .npy, or .txt.")
        return cast(Literal["gwf", "hdf5", "npy", "txt"], suffix)

    def signal_file_channels(self, channel_spec: Any, file_count: int) -> list[list[str]]:
        """The names of the series in each of a batch's signal files, as :meth:`_save_data` writes them.

        Args:
            channel_spec: The signal output's ``channel`` argument, or None.
            file_count: How many files the batch writes: one per detector, or one for all of them.
        """
        channels = self._resolve_signal_channels(count=len(self.detectors), channel_spec=channel_spec)
        if file_count == 1:
            return [self._series_names(self.detectors, channels)]
        return [
            self._series_names([detector], [channel])
            for detector, channel in zip(self.detectors, channels, strict=True)
        ]

    @staticmethod
    def _series_names(detector_names: list[str], channel_names: list[str | None]) -> list[str]:
        """The name of each series in one file: its channel or, without one, its detector; a repeated name gets both."""
        names: list[str] = []
        for detector_name, channel_name in zip(detector_names, channel_names, strict=True):
            name = channel_name if channel_name is not None else detector_name
            names.append(f"{name}__{detector_name}" if name in names else name)
        return names

    def _resolve_signal_channels(self, *, count: int, channel_spec: Any) -> list[str | None]:
        if channel_spec is None:
            return [None] * count

        channel_value = expand_template_variables(channel_spec, self)
        if isinstance(channel_value, str):
            return [channel_value] * count

        channel_names: list[str | None] = [str(channel) for channel in list(channel_value)]
        if len(channel_names) != count:
            raise DeterministicRefusalError("Length of channel list must match number of channels in data.")
        return channel_names

    def _build_signal_stack(
        self,
        *,
        data: TimeSeries,
        channel_names: list[str | None],
        detector_names: list[str] | None = None,
        indices: list[int] | None = None,
    ) -> DetectorStrainStack:
        active_detector_names = self.detectors if detector_names is None else detector_names
        active_indices = list(range(data.num_of_channels)) if indices is None else indices
        if len(active_detector_names) != len(active_indices) or len(channel_names) != len(active_indices):
            raise DeterministicRefusalError("Signal detector, channel, and data selections must have matching lengths.")

        mapping = {}
        effective_names = self._series_names(active_detector_names, channel_names)
        for detector_name, effective_name, index in zip(
            active_detector_names, effective_names, active_indices, strict=True
        ):
            series = data[index]
            if self.duty_cycle is not None and self.duty_cycle.mask_strain:
                series = series.with_data(self.duty_cycle.mask(detector_name, series.value, series.times))
            mapping[effective_name] = series
        return DetectorStrainStack.from_mapping(effective_names, mapping)
