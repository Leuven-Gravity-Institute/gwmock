"""What the configuration models and the metadata record refuse, and what they leave as it is."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from gwmock.cli.utils.config import PopulationPart, validate_config
from gwmock.cli.utils.metadata import SCHEMA_VERSION, MetadataRecord, load_metadata_with_external_state
from gwmock.cli.utils.signal_config import SignalConfig
from gwmock.cli.utils.simulator_config import SimulatorConfig


@pytest.mark.parametrize("name", ["", "  ", 3])
def test_a_simulator_needs_a_class_name(name: Any) -> None:
    """An empty name would only fail later, when the class is imported."""
    with pytest.raises(ValidationError, match="'class' must be a non-empty string"):
        SimulatorConfig.model_validate({"class": name})


def test_a_signal_needs_a_detector() -> None:
    """A run without a detector has no channel to write."""
    with pytest.raises(ValidationError, match="must contain at least one detector"):
        SignalConfig.model_validate({"detectors": []})


def test_an_absent_projection_backend_stays_absent() -> None:
    """``None`` leaves the choice to the backend. It is not replaced by the name of the default."""
    assert SignalConfig.model_validate({"detectors": ["H1"], "projection-backend": None}).projection_backend is None


def test_a_signal_section_must_be_a_mapping() -> None:
    """The reader of the deprecated key passes other values on, and the model refuses them."""
    with pytest.raises(ValidationError, match="valid dictionary or instance of SignalConfig"):
        SignalConfig.model_validate(["earth-rotation"])


def test_earth_rotation_in_both_spellings_is_refused() -> None:
    """Two values for one setting leave open which of them applies."""
    with pytest.raises(ValidationError, match="'earth-rotation' is given twice"):
        SignalConfig.model_validate({"earth-rotation": True, "earth_rotation": False})


def test_a_blank_ignored_column_is_refused() -> None:
    """A blank entry names no column."""
    with pytest.raises(ValidationError, match="must be non-empty column names"):
        SignalConfig.model_validate({"ignored-population-columns": [" "]})


def test_a_part_beyond_the_count_is_refused() -> None:
    """Parts are numbered from 1 to their count."""
    with pytest.raises(ValidationError, match="there is no part 3 of 2"):
        PopulationPart(index=3, count=2)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"orchestration": []}, "'orchestration' must be a dictionary"),
        ({"orchestration": {"other": {}}}, "must define at least one of: noise, population, signal"),
        ({"orchestration": {"noise": []}}, "'orchestration.noise' must be a dictionary"),
        ({"orchestration": {"signal": {}}}, "'orchestration.signal' requires 'orchestration.population'"),
    ],
)
def test_validate_config_names_what_is_wrong(config: dict[str, Any], message: str) -> None:
    """Each message names the section to correct."""
    with pytest.raises(ValueError, match=message):
        validate_config(config)


def test_validate_config_accepts_a_config_without_globals() -> None:
    """``globals`` is optional."""
    validate_config({"orchestration": {"noise": {}}})


@pytest.mark.parametrize(
    ("version", "message"),
    [
        ("1.2", "must follow semantic versioning"),
        (f"{int(SCHEMA_VERSION.split('.', maxsplit=1)[0]) + 1}.0.0", "Unsupported metadata schema major version"),
    ],
)
def test_a_record_of_an_unknown_schema_is_refused(version: str, message: str) -> None:
    """A record of another major version may mean something else by the same keys."""
    with pytest.raises(ValidationError, match=message):
        MetadataRecord.model_validate({"schema_version": version})


def test_a_record_that_is_not_json_is_refused(tmp_path: Path) -> None:
    """The error says that the file could not be parsed as JSON."""
    path = tmp_path / "batch.metadata.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to parse metadata JSON") as error:
        load_metadata_with_external_state(path)
    assert isinstance(error.value.__cause__, json.JSONDecodeError)
