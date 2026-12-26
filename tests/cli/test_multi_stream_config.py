"""One configuration file declaring several streams, each run exactly as its own file would run.

A mock data challenge is several independent streams: noise, glitches and each source class. The
multi-stream form names them in one file; each stream expands to the single-stream configuration it
would have as a file of its own, and runs through the same path. These tests hold the expansion to
that, refuse the files that cannot mean one thing, and compare the frames and metadata of each kind
of stream with the same stream run from its own file.
"""

from __future__ import annotations

import copy
import inspect
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from gwmock.cli.simulate import _simulate_impl
from gwmock.cli.utils.checkpoint import CheckpointManager
from gwmock.cli.utils.config import Config, load_config
from gwmock.cli.utils.streams import _Variable, expand_streams, load_streams, merge_globals, select_streams

_START = 1_000_000_000
_DURATION = 8
_SEGMENTS = 3

_SHARED_GLOBALS = {
    "simulator-arguments": {
        "sampling-frequency": 256,
        "duration": _DURATION,
        "total-duration": _SEGMENTS * _DURATION,
        "start-time": _START,
    },
    "working-directory": ".",
    "output-directory": "output",
}


def _output(directory: str, tag: str) -> dict[str, Any]:
    return {
        "output_directory": directory,
        "file_name": f"E-{{{{ detectors }}}}_STRAIN_{tag}-{{{{ start_time }}}}-{{{{ duration }}}}.gwf",
        "arguments": {"channel": "{{ detectors }}:STRAIN"},
    }


#: One stream of each kind: noise, noise with glitches, a population read from a file, and bursts.
STREAMS: dict[str, dict[str, Any]] = {
    "noise": {
        "globals": {"metadata-directory": "metadata/noise"},
        "orchestration": {
            "noise": {
                "arguments": {"seed": 11, "detectors": ["H1"], "psd_file": "ET_10_full_cryo_psd"},
                "output": _output("noise", "NOISE"),
            }
        },
    },
    "glitch": {
        "globals": {"metadata-directory": "metadata/glitch"},
        "orchestration": {
            "noise": {
                "arguments": {
                    "seed": 12,
                    "detectors": ["H1"],
                    "psd_file": "ET_10_full_cryo_psd",
                    "glitches": [
                        {
                            "kind": "scattered_light",
                            "rate": 1.0,
                            "amplitude_distribution": {"distribution": "lognormal", "mean": 1e-21, "std": 0.0},
                            "duration": 2.0,
                            "peak_frequency": 10.0,
                        }
                    ],
                },
                "output": _output("glitch", "GLITCH"),
            }
        },
    },
    "bbh": {
        "globals": {"metadata-directory": "metadata/bbh"},
        "orchestration": {
            "population": {"backend": "file", "source-type": "bbh", "arguments": {"path": "bbh.csv"}},
            "signal": {
                "waveform-model": "IMRPhenomD",
                "waveform-backend": "lal",
                "minimum-frequency": 20,
                "detectors": ["ET-Triangle-Sardinia"],
                "output": _output("signal-bbh", "BBH"),
            },
        },
    },
    "burst": {
        "globals": {"metadata-directory": "metadata/burst"},
        "orchestration": {
            "population": {
                # No `source-type`: gwmock reads it from the backend, which takes no such argument.
                "backend": "gwmock_pop.simulators:StandardCandleBurstPopulation",
                "arguments": {
                    "start_time": _START,
                    "end_time": _START + _SEGMENTS * _DURATION,
                    "energy": 1.0e-6,
                    "seed": 13,
                    "components": [
                        {
                            "family": {"burst_model": "sine_gaussian", "frequency": 36.0, "quality_factor": 9.0},
                            "rate_density": 1.0e13,
                            "max_distance": 5.0,
                        }
                    ],
                },
            },
            "signal": {
                "backend": "burst",
                "minimum-frequency": 10,
                "detectors": ["ET-Triangle-Sardinia"],
                "output": _output("signal-burst", "BURST"),
            },
        },
    },
}

_POPULATION = (
    "detector_frame_mass_1,detector_frame_mass_2,coa_time,distance,declination,right_ascension,"
    "polarization_angle,inclination\n"
    f"36.0,29.0,{_START + 5.0},400.0,0.3,1.1,0.2,0.5\n"
    f"30.0,25.0,{_START + 17.5},600.0,-0.4,2.1,1.2,2.5\n"
)


def _multi_stream(streams: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"globals": copy.deepcopy(_SHARED_GLOBALS), "streams": copy.deepcopy(streams or STREAMS)}


def _single_stream(name: str) -> dict[str, Any]:
    stream = STREAMS[name]
    return {
        "globals": merge_globals(_SHARED_GLOBALS, stream.get("globals", {})),
        "orchestration": copy.deepcopy(stream["orchestration"]),
    }


# ---------------------------------------------------------------- expansion


def test_each_stream_expands_to_the_configuration_of_its_own_file(tmp_path):
    """The expanded stream and its single-stream file give the same configuration, field for field."""
    configs = expand_streams(_multi_stream())
    assert list(configs) == list(STREAMS)
    for name, config in configs.items():
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(_single_stream(name), sort_keys=False))
        own = load_config(path)
        assert config.model_dump(by_alias=True, exclude_none=True) == own.model_dump(by_alias=True, exclude_none=True)


def test_globals_merge_key_by_key_and_either_spelling_is_the_same_key():
    """Nested mappings merge; other values are replaced; `-` and `_` name one key, the stream's spelling kept."""
    merged = merge_globals(
        {"simulator-arguments": {"duration": 8, "start-time": 1}, "output-directory": "a"},
        {"simulator_arguments": {"start_time": 2}, "output_directory": "b"},
    )
    assert merged == {"simulator_arguments": {"duration": 8, "start_time": 2}, "output_directory": "b"}


def test_a_stream_may_replace_the_shared_batch_section():
    raw = _multi_stream()
    raw["batch"] = {"resources": {"memory": "4GB"}}
    raw["streams"]["bbh"]["batch"] = {"resources": {"memory": "16GB"}}
    configs = expand_streams(raw)
    assert configs["noise"].batch is not None
    assert configs["bbh"].batch is not None
    assert configs["noise"].batch.model_dump() != configs["bbh"].batch.model_dump()


def test_streams_are_selected_by_name_in_the_file_s_order():
    configs = expand_streams(_multi_stream())
    assert list(select_streams(configs, ["burst", "noise"])) == ["noise", "burst"]
    assert list(select_streams(configs, None)) == list(STREAMS)
    with pytest.raises(ValueError, match=r"No stream named 'nope'; the file's streams are noise, glitch, bbh, burst"):
        select_streams(configs, ["nope"])


# ---------------------------------------------------------------- refusals


def test_an_invalid_stream_is_refused_naming_the_stream():
    raw = _multi_stream()
    raw["streams"]["bbh"]["orchestration"]["signal"]["projection-backend"] = "fortran"
    with pytest.raises(ValueError, match="Stream 'bbh':"):
        expand_streams(raw)


def test_a_stream_without_orchestration_or_with_unknown_keys_is_refused():
    raw = _multi_stream()
    raw["streams"]["noise"] = {"globals": {"metadata-directory": "m"}}
    with pytest.raises(ValueError, match="Stream 'noise' has no 'orchestration' section"):
        expand_streams(raw)
    raw = _multi_stream()
    raw["streams"]["noise"]["signal"] = {}
    with pytest.raises(ValueError, match=r"Stream 'noise' has unrecognised key\(s\) signal"):
        expand_streams(raw)


def test_top_level_sections_other_than_the_shared_ones_are_refused():
    raw = _multi_stream()
    raw["orchestration"] = {}
    with pytest.raises(ValueError, match="move 'orchestration' into the streams"):
        expand_streams(raw)


@pytest.mark.parametrize("name", ["", "has space", "../escape", "a/b", "-dash-first"])
def test_a_stream_name_that_could_not_name_a_directory_is_refused(name):
    raw = {"globals": {}, "streams": {name: STREAMS["noise"]}}
    with pytest.raises(ValueError, match="is not allowed"):
        expand_streams(raw)


def test_streams_sharing_a_metadata_directory_are_refused():
    """gwmock names metadata records by batch number, so a shared directory would mix two streams' records."""
    streams = copy.deepcopy(STREAMS)
    streams["glitch"]["globals"]["metadata-directory"] = "metadata/noise/"
    with pytest.raises(ValueError, match="Streams 'noise' and 'glitch' share the metadata directory"):
        expand_streams(_multi_stream(streams))


def test_streams_writing_the_same_files_are_refused():
    streams = copy.deepcopy(STREAMS)
    streams["glitch"]["orchestration"]["noise"]["output"] = _output("noise", "NOISE")
    with pytest.raises(
        ValueError, match=r"Streams 'noise' \(noise\) and 'glitch' \(noise\) can both write the same file"
    ):
        expand_streams(_multi_stream(streams))


@pytest.mark.parametrize(
    "alias",
    ["metadata/../metadata/noise", "./metadata/noise", "metadata//noise", "{cwd}/metadata/noise"],
    ids=["dot-dot", "dot", "double-slash", "absolute"],
)
def test_a_metadata_directory_spelt_another_way_is_still_shared(alias, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    streams = copy.deepcopy(STREAMS)
    streams["glitch"]["globals"]["metadata-directory"] = alias.format(cwd=tmp_path)
    with pytest.raises(ValueError, match="Streams 'noise' and 'glitch' share the metadata directory"):
        expand_streams(_multi_stream(streams))


@pytest.mark.parametrize(
    "alias",
    ["../output/noise", "./noise", "sub/../noise", "{cwd}/output/noise"],
    ids=["dot-dot", "dot", "sub-dot-dot", "absolute"],
)
def test_an_output_directory_spelt_another_way_still_collides(alias, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    streams = copy.deepcopy(STREAMS)
    streams["glitch"]["orchestration"]["noise"]["output"] = _output(alias.format(cwd=tmp_path), "NOISE")
    with pytest.raises(
        ValueError, match=r"Streams 'noise' \(noise\) and 'glitch' \(noise\) can both write the same file"
    ):
        expand_streams(_multi_stream(streams))


def test_streams_whose_duty_cycles_share_a_directory_are_refused():
    """The duty cycle writes fixed names beside its state vectors, so two duty cycles in one directory collide.

    Everything else about the two streams is distinct (metadata directories and strain outputs), so
    the refusal can only come from the duty-cycle sections.
    """
    streams = copy.deepcopy(STREAMS)
    streams["noise"]["orchestration"]["duty-cycle"] = {}
    streams["glitch"]["orchestration"]["duty-cycle"] = {}
    with pytest.raises(
        ValueError, match=r"Streams 'noise' \(duty-cycle\) and 'glitch' \(duty-cycle\) can both write the same file"
    ):
        expand_streams(_multi_stream(streams))
    streams["glitch"]["orchestration"]["duty-cycle"] = {
        "output": {
            "output_directory": "duty-cycle-glitch",
            "file_name": "duty-cycle-{{ detectors }}-{{ counter }}.hdf5",
        }
    }
    assert set(expand_streams(_multi_stream(streams))) == set(STREAMS)


def test_a_literal_file_name_that_a_template_can_render_to_collides():
    """A template and a literal collide when the template can render to the literal, whatever its variables' values.

    The two streams keep their own metadata directories, so only the file names can collide.
    """
    streams = copy.deepcopy(STREAMS)
    output = _output("noise", "GLITCH")
    output["file_name"] = f"E-H1_STRAIN_NOISE-{_START}-{_DURATION}.gwf"
    streams["glitch"]["orchestration"]["noise"]["output"] = output
    with pytest.raises(
        ValueError, match=r"Streams 'noise' \(noise\) and 'glitch' \(noise\) can both write the same file"
    ):
        expand_streams(_multi_stream(streams))


def test_a_network_alias_collides_through_the_interferometer_tokens_it_expands_to():
    """gwmock names files after the interferometer tokens of a network alias, never after the alias itself.

    So a literal holding a token such as ``ET1_SARD`` collides with the template, and one holding the
    alias ``ET-Triangle-Sardinia``, or an interferometer outside the network such as ``H1``, does not.
    """
    streams = copy.deepcopy(STREAMS)
    streams["noise"]["orchestration"]["noise"]["arguments"]["detectors"] = ["ET-Triangle-Sardinia"]
    output = _output("noise", "GLITCH")
    streams["glitch"]["orchestration"]["noise"]["output"] = output
    output["file_name"] = f"E-ET-Triangle-Sardinia_STRAIN_NOISE-{_START}-{_DURATION}.gwf"
    assert set(expand_streams(_multi_stream(streams))) == set(STREAMS)
    # An interferometer outside the network cannot be named either.
    output["file_name"] = f"E-H1_STRAIN_NOISE-{_START}-{_DURATION}.gwf"
    assert set(expand_streams(_multi_stream(streams))) == set(STREAMS)
    output["file_name"] = f"E-ET1_SARD_STRAIN_NOISE-{_START}-{_DURATION}.gwf"
    with pytest.raises(
        ValueError, match=r"Streams 'noise' \(noise\) and 'glitch' \(noise\) can both write the same file"
    ):
        expand_streams(_multi_stream(streams))


def test_names_the_expander_does_not_substitute_are_compared_as_text():
    """A noise file-name list is written as given, and a filter expression is not a placeholder: both are text.

    Here the shared directory's names differ as text, so the streams load; the same text collides.
    """
    streams = copy.deepcopy(STREAMS)
    streams["noise"]["orchestration"]["noise"]["output"]["file_name"] = ["E-{{ detectors }}_NOISE.gwf"]
    glitch = streams["glitch"]["orchestration"]["noise"]["output"]
    glitch["output_directory"] = "noise"
    glitch["file_name"] = "E-H1_NOISE.gwf"
    assert set(expand_streams(_multi_stream(streams))) == set(STREAMS)
    glitch["file_name"] = "E-{{ detectors | lower }}_NOISE.gwf"
    assert set(expand_streams(_multi_stream(streams))) == set(STREAMS)
    glitch["file_name"] = ["E-{{ detectors }}_NOISE.gwf"]
    with pytest.raises(
        ValueError, match=r"Streams 'noise' \(noise\) and 'glitch' \(noise\) can both write the same file"
    ):
        expand_streams(_multi_stream(streams))


def test_a_named_file_in_another_stream_s_duty_cycle_directory_collides_only_if_the_names_can_meet():
    """A duty cycle shares its directory with another stream's files only while their names cannot coincide."""
    streams = copy.deepcopy(STREAMS)
    streams["noise"]["orchestration"]["duty-cycle"] = {}
    output = _output("duty-cycle", "GLITCH")
    output["output_directory"] = "duty-cycle"
    output["file_name"] = "duty-cycle-segments.json"
    streams["glitch"]["orchestration"]["noise"]["output"] = output
    with pytest.raises(
        ValueError, match=r"Streams 'noise' \(duty-cycle\) and 'glitch' \(noise\) can both write the same file"
    ):
        expand_streams(_multi_stream(streams))
    streams["glitch"]["orchestration"]["noise"]["output"] = {**output, "file_name": _output("x", "GLITCH")["file_name"]}
    assert set(expand_streams(_multi_stream(streams))) == set(STREAMS)


@pytest.mark.parametrize("start", ["1e-05", "1e+22", "-5", "-1.5", "1000000000.25"])
def test_a_literal_holding_a_number_as_python_writes_it_collides(start):
    """Times are written with ``str``, so a small, large or negative one has a sign or an exponent."""
    streams = copy.deepcopy(STREAMS)
    streams["noise"]["orchestration"]["noise"]["output"]["file_name"] = "n-{{ start_time }}.gwf"
    glitch = streams["glitch"]["orchestration"]["noise"]["output"]
    glitch.update(output_directory="noise", file_name=f"n-{start}.gwf")
    with pytest.raises(ValueError, match="can both write the same file"):
        expand_streams(_multi_stream(streams))


@pytest.mark.parametrize("other", ["n-{{ start_time }}-{{ duration }}.gwf", "n-1-2.gwf", "n-e5.gwf", "n-1e.gwf"])
def test_a_number_s_sign_and_exponent_stand_only_where_a_number_has_them(other):
    """``n-<start>`` can never read ``n-<start>-<duration>``: one number does not hold a dash between digits."""
    streams = copy.deepcopy(STREAMS)
    streams["noise"]["orchestration"]["noise"]["output"]["file_name"] = "n-{{ start_time }}.gwf"
    glitch = streams["glitch"]["orchestration"]["noise"]["output"]
    glitch.update(output_directory="noise", file_name=other)
    assert set(expand_streams(_multi_stream(streams))) == set(STREAMS)


@pytest.mark.parametrize(
    ("directory", "file_name"),
    [
        ("glitch", "../noise/frame-H1.gwf"),
        ("glitch", ["../noise/frame-H1.gwf"]),
        ("glitch", "{cwd}/output/noise/frame-H1.gwf"),
        (".", "noise/frame-{{ detectors }}.gwf"),
        (".", "{{ detectors }}/../noise/frame-H1.gwf"),
        ("link", "frame-H1.gwf"),
        (".", "link/frame-H1.gwf"),
    ],
)
def test_a_file_name_holding_a_path_is_compared_where_it_lands(directory, file_name, tmp_path, monkeypatch):
    """The writers join the file name to the directory, so the whole path decides whether two files are one."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output" / "noise").mkdir(parents=True)
    (tmp_path / "output" / "link").symlink_to(tmp_path / "output" / "noise", target_is_directory=True)
    streams = copy.deepcopy(STREAMS)
    streams["noise"]["orchestration"]["noise"]["output"]["file_name"] = "frame-{{ detectors }}.gwf"
    names = [file_name] if isinstance(file_name, str) else file_name
    names = [name.replace("{cwd}", str(tmp_path)) for name in names]
    glitch = streams["glitch"]["orchestration"]["noise"]["output"]
    glitch.update(output_directory=directory, file_name=names[0] if isinstance(file_name, str) else names)
    with pytest.raises(ValueError, match="can both write the same file"):
        expand_streams(_multi_stream(streams))


@pytest.mark.parametrize("variable", ["duration", "start_time", "counter"])
def test_a_directory_that_depends_on_a_variable_is_refused_naming_its_stream(variable):
    """Where it leads is known only during the run: ``8/link`` may point into another stream's directory."""
    streams = copy.deepcopy(STREAMS)
    output = streams["glitch"]["orchestration"]["noise"]["output"]
    output["file_name"] = f"{{{{ {variable} }}}}/link/frame-{{{{ detectors }}}}.gwf"
    with pytest.raises(ValueError, match=r"Stream 'glitch': .* has a template variable in a directory"):
        expand_streams(_multi_stream(streams))
    output["file_name"] = f"{{{{ detectors }}}}/frame-{{{{ {variable} }}}}.gwf"
    assert set(expand_streams(_multi_stream(streams))) == set(STREAMS)


def test_file_names_holding_paths_to_different_files_are_accepted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    streams = copy.deepcopy(STREAMS)
    streams["noise"]["orchestration"]["noise"]["output"]["file_name"] = "a/frame-{{ detectors }}.gwf"
    glitch = streams["glitch"]["orchestration"]["noise"]["output"]
    glitch.update(output_directory="noise", file_name="b/frame-{{ detectors }}.gwf")
    assert set(expand_streams(_multi_stream(streams))) == set(STREAMS)


def test_streams_may_share_an_output_directory_when_their_names_cannot_coincide():
    """The documented layout: one output directory, each stream's files told apart by a literal tag."""
    streams = copy.deepcopy(STREAMS)
    for stream in streams.values():
        section = stream["orchestration"].get("noise") or stream["orchestration"]["signal"]
        section["output"]["output_directory"] = "shared"
    assert set(expand_streams(_multi_stream(streams))) == set(STREAMS)


def test_a_directory_that_cannot_be_resolved_is_refused_naming_its_stream():
    streams = copy.deepcopy(STREAMS)
    streams["glitch"]["globals"]["metadata-directory"] = "metadata/gl\x00itch"
    with pytest.raises(ValueError, match=r"Stream 'glitch': the directory .* cannot be used"):
        expand_streams(_multi_stream(streams))


def test_a_metadata_directory_reached_through_a_symbolic_link_is_still_shared(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "metadata" / "noise").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "metadata" / "noise", target_is_directory=True)
    streams = copy.deepcopy(STREAMS)
    streams["glitch"]["globals"]["metadata-directory"] = "link"
    with pytest.raises(ValueError, match="Streams 'noise' and 'glitch' share the metadata directory"):
        expand_streams(_multi_stream(streams))


def test_an_ordinary_configuration_is_not_a_multi_stream_one_and_vice_versa(tmp_path):
    single = tmp_path / "single.yaml"
    single.write_text(yaml.safe_dump(_single_stream("noise")))
    assert load_streams(single) is None
    multi = tmp_path / "multi.yaml"
    multi.write_text(yaml.safe_dump(_multi_stream()))
    assert isinstance(load_streams(multi)["noise"], Config)
    with pytest.raises(ValueError, match=r"declares several streams.*--stream NAME"):
        load_config(multi)


def test_stream_options_that_cannot_apply_are_refused(tmp_path, monkeypatch):
    """--stream on an ordinary file or metadata, and a directory override shared by several streams."""
    import typer

    monkeypatch.chdir(tmp_path)
    (tmp_path / "single.yaml").write_text(yaml.safe_dump(_single_stream("noise")))
    (tmp_path / "multi.yaml").write_text(yaml.safe_dump(_multi_stream()))
    (tmp_path / "bbh.csv").write_text(_POPULATION)
    for arguments in (
        {"config_file_names": "single.yaml", "streams": ["noise"]},
        {"config_file_names": ["a.metadata.json", "b.metadata.json"], "streams": ["noise"]},
        {"config_file_names": "multi.yaml", "streams": ["noise", "glitch"], "output_dir": "elsewhere"},
        {"config_file_names": "multi.yaml", "streams": ["missing"]},
    ):
        with pytest.raises(typer.Exit):
            _simulate_impl(**arguments, dry_run=True)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    ("option", "directory", "message"),
    [
        ("metadata_dir", "metadata/noise", "share the metadata directory"),
        ("output_dir", "output/shared", "can both write the same file"),
    ],
)
def test_an_override_into_another_stream_s_directory_is_refused(
    option, directory, message, tmp_path, monkeypatch, caplog
):
    """A stream run alone must not land on a sibling's files either: the sibling may have run already."""
    import typer

    monkeypatch.chdir(tmp_path)
    streams = {name: copy.deepcopy(STREAMS[name]) for name in ("noise", "glitch")}
    # The glitch stream writes in `<output directory>/x`, and the noise stream in `output/shared/x`.
    streams["noise"]["orchestration"]["noise"]["output"] = _output("shared/x", "NOISE")
    streams["glitch"]["orchestration"]["noise"]["output"] = _output("x", "NOISE")
    (tmp_path / "mdc.yaml").write_text(yaml.safe_dump(_multi_stream(streams)))
    with pytest.raises(typer.Exit):
        _simulate_impl("mdc.yaml", streams=["glitch"], dry_run=True, **{option: directory})
    assert message in caplog.text
    _simulate_impl("mdc.yaml", streams=["glitch"], dry_run=True, **{option: "elsewhere"})


def test_a_stream_s_checkpoint_is_apart_from_an_ordinary_run_s_files(tmp_path, monkeypatch):
    """An ordinary run deletes its spilled tails in ``.gwmock_checkpoints/tails``, whatever a stream is called."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mdc.yaml").write_text(yaml.safe_dump(_multi_stream({"tails": STREAMS["noise"]})))
    _simulate_impl("mdc.yaml", dry_run=True)
    ordinary = CheckpointManager(tmp_path / ".gwmock_checkpoints")
    assert (tmp_path / ".gwmock_checkpoints" / "streams" / "tails").is_dir()
    assert not ordinary.tail_directory.exists()


def test_a_name_given_twice_is_refused(tmp_path):
    """YAML keeps the last of two equal keys, which would drop the first stream without a word."""
    text = yaml.safe_dump(_multi_stream({"noise": STREAMS["noise"]}), sort_keys=False)
    stream = text[text.index("  noise:\n") :]
    path = tmp_path / "mdc.yaml"
    path.write_text(text + stream)
    with pytest.raises(ValueError, match=r"'noise' is given twice.*line"):
        load_streams(path)


@pytest.mark.parametrize("first", ["-", "_"])
@pytest.mark.parametrize(
    "path",
    [("globals",), ("streams", "noise", "globals"), ("streams", "noise", "orchestration", "noise", "output")],
)
def test_two_spellings_of_one_key_are_refused(tmp_path, path, first):
    """gwmock reads both spellings as one setting, so one of the two values would be lost."""
    document = _multi_stream({"noise": copy.deepcopy(STREAMS["noise"])})
    mapping = document
    for key in path:
        mapping = mapping[key]
    second = "_" if first == "-" else "-"
    mapping.pop("output_directory", None)
    mapping.pop("output-directory", None)
    mapping |= {f"output{first}directory": "x", f"output{second}directory": "y"}
    file = tmp_path / "mdc.yaml"
    file.write_text(yaml.safe_dump(document, sort_keys=False))
    with pytest.raises(ValueError, match=rf"'output{first}directory' and 'output{second}directory' are two spell"):
        load_streams(file)


@pytest.mark.parametrize(
    ("section", "mapping"),
    [
        ("globals", "simulator-arguments"),
        ("globals", "output-arguments"),
        ("noise", "arguments"),
        ("signal", "arguments"),
        ("signal", "waveform-backend-arguments"),
    ],
)
def test_two_spellings_are_refused_in_arguments_gwmock_reads_as_one(section, mapping):
    streams = copy.deepcopy({"noise": STREAMS["noise"], "bbh": STREAMS["bbh"]})
    stream = streams["bbh" if section == "signal" else "noise"]
    holder = stream.setdefault("globals", {}) if section == "globals" else stream["orchestration"][section]
    holder[mapping] = {**holder.get(mapping, {}), "low-frequency-cutoff": 5, "low_frequency_cutoff": 9}
    with pytest.raises(ValueError, match=rf"{mapping}: 'low-frequency-cutoff' and 'low_frequency_cutoff' are"):
        expand_streams(_multi_stream(streams))


@pytest.mark.parametrize(
    ("section", "mapping"),
    [
        ("population", "arguments"),
        ("signal", "parameters"),
        ("signal", "waveform-options"),
        ("signal", "output.arguments"),
    ],
)
def test_two_spellings_are_two_names_in_a_mapping_handed_on_as_written(section, mapping):
    streams = copy.deepcopy({"bbh": STREAMS["bbh"]})
    holder = streams["bbh"]["orchestration"][section]
    *outer, mapping = mapping.split(".")
    for key in outer:
        holder = holder[key]
    holder[mapping] = {**holder.get(mapping, {}), "custom-key": 1, "custom_key": 2}
    loaded = expand_streams(_multi_stream(streams))["bbh"].model_dump(by_alias=True)["orchestration"][section]
    for key in outer:
        loaded = loaded[key]
    assert (loaded[mapping]["custom-key"], loaded[mapping]["custom_key"]) == (1, 2)


def test_a_second_spelling_arriving_through_a_merge_key_is_refused(tmp_path):
    text = yaml.safe_dump(_multi_stream({"noise": STREAMS["noise"]}), sort_keys=False)
    arguments = "      noise:\n        arguments:\n"
    assert text.count(arguments) == 1
    text = text.replace(arguments, arguments + "          <<: {psd-file: other_psd}\n")
    path = tmp_path / "mdc.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=r"Stream 'noise': .*'psd-file' and 'psd_file' are two spellings"):
        load_streams(path)


@pytest.mark.parametrize(
    ("template", "fixed", "meet"),
    [
        ("n-{{ start_time }}-{{ start_time }}.gwf", "n-1-2.gwf", False),
        ("n-{{ start_time }}-{{ start_time }}.gwf", "n-12-12.gwf", True),
        ("n-{{ counter }}{{ duration }}-{{ counter }}.gwf", "n-1234-12.gwf", True),
        ("n-{{ counter }}{{ duration }}-{{ counter }}.gwf", "n-1234-34.gwf", False),
        ("{{ start_time }}_{{ duration }}_{{ start_time }}.gwf", "-1.5_8_-1.5.gwf", True),
    ],
)
@pytest.mark.parametrize("template_first", [True, False])
def test_a_variable_used_twice_takes_one_value(template, fixed, meet, template_first):
    names = [template, fixed] if template_first else [fixed, template]
    streams = copy.deepcopy({"noise": STREAMS["noise"], "glitch": STREAMS["glitch"]})
    for stream, name in zip(streams.values(), names, strict=True):
        stream["orchestration"]["noise"]["output"].update(output_directory="shared", file_name=name)
    if meet:
        with pytest.raises(ValueError, match="can both write the same file"):
            expand_streams(_multi_stream(streams))
    else:
        assert set(expand_streams(_multi_stream(streams))) == {"noise", "glitch"}


@pytest.mark.parametrize(
    ("template", "fixed", "loads", "most_steps"),
    [
        # 4.0 million steps; more than 60 million if every split is tried again from each place.
        (
            "{{ counter }}{{ start_time }}{{ duration }}{{ end_time }}-{{ counter }}.gwf",
            "1" * 240 + "-2.gwf",
            True,
            5_000_000,
        ),
        # Too many ways to split the digits to try them all, so the pair is refused without an answer,
        # after 32 thousand steps.
        ("{{ counter }}{{ start_time }}{{ duration }}{{ end_time }}" * 2 + ".gwf", "1" * 201 + ".gwf", False, 50_000),
    ],
)
def test_comparing_repeated_variables_with_a_long_name_stays_fast(monkeypatch, template, fixed, loads, most_steps):
    """The work is counted, not timed, so that a busy machine does not fail the test."""
    steps = itertools.count(1)
    step = _Variable.step

    def counted(variable, state, character):
        if next(steps) > most_steps:
            pytest.fail(f"comparing the two names takes more than {most_steps} steps")
        return step(variable, state, character)

    monkeypatch.setattr(_Variable, "step", counted)
    streams = copy.deepcopy({"noise": STREAMS["noise"], "glitch": STREAMS["glitch"]})
    for stream, name in zip(streams.values(), [template, fixed], strict=True):
        stream["orchestration"]["noise"]["output"].update(output_directory="shared", file_name=name)
    if loads:
        assert set(expand_streams(_multi_stream(streams))) == {"noise", "glitch"}
    else:
        with pytest.raises(ValueError, match="can both write the same file"):
            expand_streams(_multi_stream(streams))
    assert next(steps) > 1, "the comparison no longer goes through _Variable.step, so nothing was counted"


def test_stream_names_that_differ_by_a_dash_and_an_underscore_are_two_streams(tmp_path):
    streams = {name: copy.deepcopy(STREAMS["noise"]) for name in ("a-b", "a_b")}
    for name, stream in streams.items():
        stream["globals"] = {"metadata-directory": f"metadata/{name}"}
        stream["orchestration"]["noise"]["output"]["output_directory"] = name
    path = tmp_path / "mdc.yaml"
    path.write_text(yaml.safe_dump(_multi_stream(streams), sort_keys=False))
    assert set(load_streams(path)) == {"a-b", "a_b"}


@pytest.mark.parametrize("method", ["simulate", "from_config", "_resolve_output_directory"])
def test_a_template_variable_naming_a_method_is_refused(method):
    streams = copy.deepcopy(STREAMS)
    streams["glitch"]["orchestration"]["noise"]["output"]["file_name"] = f"E-{{{{ {method} }}}}.gwf"
    with pytest.raises(ValueError, match=f"Stream 'glitch': the template variable '{method}'"):
        expand_streams(_multi_stream(streams))


def test_yaml_merge_keys_and_aliases_are_not_taken_for_repeated_names(tmp_path):
    document = _multi_stream({"noise": STREAMS["noise"]})
    noise = yaml.safe_dump(document["streams"]["noise"]["orchestration"]["noise"], default_flow_style=True, width=1e6)
    path = tmp_path / "mdc.yaml"
    path.write_text(
        f"globals: {yaml.safe_dump(document['globals'], default_flow_style=True, width=1e6)}"
        "streams:\n"
        f"  a: {{globals: {{metadata-directory: m/a}}, orchestration: {{noise: &noise {noise.strip()}}}}}\n"
        "  b:\n"
        "    globals: {metadata-directory: m/b}\n"
        "    orchestration:\n"
        "      noise:\n"
        "        <<: *noise\n"
        "        output: {output_directory: b, file_name: 'b-{{ detectors }}.gwf'}\n"
    )
    assert set(load_streams(path)) == {"a", "b"}


def test_no_metadata_is_refused_for_a_multi_stream_file(tmp_path, monkeypatch, caplog):
    """gwmock writes metadata records regardless, so --no-metadata would send every stream's to one directory."""
    import typer

    monkeypatch.chdir(tmp_path)
    (tmp_path / "multi.yaml").write_text(yaml.safe_dump(_multi_stream()))
    (tmp_path / "bbh.csv").write_text(_POPULATION)
    for selection in (None, ["noise"]):
        with pytest.raises(typer.Exit):
            _simulate_impl("multi.yaml", streams=selection, metadata=False, dry_run=True)
        assert "--no-metadata is refused" in caplog.text
        caplog.clear()
    _simulate_impl("multi.yaml", streams=["noise"], dry_run=True)
    assert "--no-metadata is refused" not in caplog.text


# ---------------------------------------------------------------- end to end

#: Fields any two runs differ in, whatever their configuration: when and by whom (`timestamp`,
#: `author`, `email`, `host`, `environment`); the frame files' digests, because a GWF file records the
#: time it was written (`file_hashes`, each output's `sha256`); the private record's digest, because it
#: holds the run's absolute paths; and `config_sha256`, the digest of the configuration *file*, which
#: names the file a stream was read from.
_VOLATILE = {"timestamp", "author", "email", "host", "environment", "file_hashes", "private_metadata", "config_sha256"}


def _metadata(root: Path, name: str) -> dict[str, dict[str, Any]]:
    """Every metadata record of a stream, without the fields that differ between any two runs."""
    records = {}
    for path in sorted((root / "metadata" / name).glob("*.metadata.json")):
        record = {key: value for key, value in json.loads(path.read_text()).items() if key not in _VOLATILE}
        record["outputs"] = [{k: v for k, v in output.items() if k != "sha256"} for output in record.get("outputs", [])]
        records[path.name] = record
    return records


def _channels(path: Path) -> list[str]:
    from gwpy.io.gwf import get_channel_names  # heavy import

    return get_channel_names(str(path))


def _frames_by_channel(root: Path) -> dict[str, np.ndarray]:
    from gwpy.timeseries import TimeSeries  # heavy import

    frames = {}
    for path in sorted((root / "output").rglob("*.gwf")):
        for channel in _channels(path):
            frames[f"{path.relative_to(root)}:{channel}"] = np.asarray(
                TimeSeries.read(str(path), channel=channel).value
            )
    return frames


@pytest.mark.requires_gwpy
@pytest.mark.integration
@pytest.mark.slow
def test_every_stream_equals_the_same_stream_run_from_its_own_file(tmp_path, monkeypatch):
    """Run the multi-stream file (one stream alone, then the rest) and each stream's own file; compare.

    Frames are compared sample for sample with `array_equal`, and the metadata records field for
    field, apart from the fields any two runs differ in (see `_VOLATILE`) and the configuration
    file's digest, which names the file a stream came from.
    """
    multi, single = tmp_path / "multi", tmp_path / "single"
    for root in (multi, single):
        root.mkdir()
        (root / "bbh.csv").write_text(_POPULATION)
    (multi / "mdc.yaml").write_text(yaml.safe_dump(_multi_stream(), sort_keys=False))

    monkeypatch.chdir(multi)
    _simulate_impl("mdc.yaml", streams=["burst"])
    assert (multi / "resource_usage_summary.burst.json").exists()
    _simulate_impl("mdc.yaml", streams=["noise", "glitch", "bbh"])
    for name in STREAMS:
        assert (multi / ".gwmock_checkpoints" / "streams" / name).is_dir()

    monkeypatch.chdir(single)
    for name in STREAMS:
        (single / f"{name}.yaml").write_text(yaml.safe_dump(_single_stream(name), sort_keys=False))
        _simulate_impl(f"{name}.yaml")

    ours, theirs = _frames_by_channel(multi), _frames_by_channel(single)
    assert sorted(ours) == sorted(theirs)
    assert len({key.split("/")[1] for key in ours}) == len(STREAMS), sorted(ours)
    for key in ours:
        np.testing.assert_array_equal(ours[key], theirs[key], strict=True)
    for directory in ("signal-bbh", "signal-burst"):
        assert any(np.any(ours[key] != 0) for key in ours if f"/{directory}/" in key), (
            f"{directory} holds no signal, so comparing it would show nothing"
        )
    glitches = [
        row
        for record in _metadata(multi, "glitch").values()
        for row in (record.get("noise") or {}).get("glitch_injections") or []
    ]
    assert glitches, "the glitch stream injected no glitch, so comparing it would show nothing"

    for name in STREAMS:
        records = _metadata(multi, name)
        assert records, f"stream {name} wrote no metadata"
        assert records == _metadata(single, name)
        sha = {
            json.loads(path.read_text())["config_sha256"]
            for path in (multi / "metadata" / name).glob("*.metadata.json")
        }
        assert len(sha) == 1


@pytest.mark.requires_gwpy
def test_a_single_stream_configuration_runs_unchanged_through_simulate(tmp_path, monkeypatch):
    """An ordinary file still runs without streams: one checkpoint directory and the plain summary name."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "noise.yaml").write_text(yaml.safe_dump(_single_stream("noise"), sort_keys=False))
    _simulate_impl("noise.yaml")
    assert (tmp_path / "resource_usage_summary.json").exists()
    assert not any(path.is_dir() for path in (tmp_path / ".gwmock_checkpoints").iterdir())
    assert len(list((tmp_path / "output" / "noise").glob("*.gwf"))) == _SEGMENTS


@pytest.mark.requires_gwpy
@pytest.mark.integration
@pytest.mark.slow
def test_an_interrupted_stream_resumes_on_its_own_and_every_stream_validates(tmp_path, monkeypatch):
    """One stream fails part-way while the other completes; the failed one then resumes from its own checkpoint.

    The resumed stream must equal the same stream run without interruption, and `gwmock validate`
    must pass on each stream's metadata.
    """
    import typer
    from typer.testing import CliRunner

    from gwmock.cli import simulate_utils
    from gwmock.cli.main import app

    streams = {name: STREAMS[name] for name in ("noise", "glitch")}
    reference, work = tmp_path / "reference", tmp_path / "work"
    for root in (reference, work):
        root.mkdir()
        (root / "mdc.yaml").write_text(yaml.safe_dump(_multi_stream(streams), sort_keys=False))

    monkeypatch.chdir(reference)
    _simulate_impl("mdc.yaml")

    monkeypatch.chdir(work)
    real_process_batch = simulate_utils.process_batch

    def fail_the_glitch_stream_from_batch_1(simulator, batch_data, batch, *args, **kwargs):
        if batch.globals_config.metadata_directory == "metadata/glitch" and batch.batch_index >= 1:
            raise RuntimeError("interrupted")
        return real_process_batch(simulator, batch_data, batch, *args, **kwargs)

    monkeypatch.setattr(simulate_utils, "process_batch", fail_the_glitch_stream_from_batch_1)
    with pytest.raises(typer.Exit):
        _simulate_impl("mdc.yaml")
    checkpoints = work / ".gwmock_checkpoints" / "streams"
    assert not (checkpoints / "noise" / "simulation.checkpoint.json").exists(), "the completed stream left a checkpoint"
    glitch_checkpoint = json.loads((checkpoints / "glitch" / "simulation.checkpoint.json").read_text())
    assert sorted(glitch_checkpoint["completed_batch_indices"]) == [0]
    assert len(list((work / "output" / "noise").glob("*.gwf"))) == _SEGMENTS

    monkeypatch.setattr(simulate_utils, "process_batch", real_process_batch)
    _simulate_impl("mdc.yaml", streams=["glitch"])

    ours, theirs = _frames_by_channel(work), _frames_by_channel(reference)
    assert sorted(ours) == sorted(theirs)
    for key in ours:
        np.testing.assert_array_equal(ours[key], theirs[key], strict=True)
    for name in streams:
        assert _metadata(work, name) == _metadata(reference, name)

    runner = CliRunner()
    for name in streams:
        result = runner.invoke(app, ["validate", f"output/{name}", "--metadata-paths", f"metadata/{name}"])
        assert result.exit_code == 0, result.output
        assert "No metadata found" not in result.output
        assert f"{_SEGMENTS}/{_SEGMENTS} files passed validation" in result.output


def test_the_writers_expand_signal_list_entries_and_write_noise_and_duty_cycle_entries_as_given():
    """The collision check reads list entries as the writers do: this pins the writers' side of that."""
    from types import SimpleNamespace

    from gwmock.cli.adapter_orchestration import AdapterOrchestrator
    from gwmock.cli.simulate_utils import _resolve_output_paths

    entry = "E-{{ detectors }}.gwf"
    as_given = AdapterOrchestrator._expand_per_detector_paths(None, [entry], ["H1"], Path("d"), "Noise")
    assert as_given == [Path("d") / entry]
    expanded = _resolve_output_paths([entry], SimpleNamespace(detectors=["H1", "L1"]), Path("d"))
    assert expanded == [Path("d/E-H1.gwf"), Path("d/E-L1.gwf")]


@pytest.mark.parametrize("field", ["file_name", "channel"])
def test_a_template_variable_gwmock_cannot_fill_is_refused_at_load_naming_its_stream(field):
    """A mistyped placeholder would fail the run after the streams before it had run."""
    streams = copy.deepcopy(STREAMS)
    output = streams["glitch"]["orchestration"]["noise"]["output"]
    if field == "file_name":
        output["file_name"] = "E-{{ detector_typo }}_GLITCH-{{ start_time }}.gwf"
    else:
        output.setdefault("arguments", {})["channel"] = "{{ detector_typo }}:STRAIN"
    with pytest.raises(ValueError, match=r"Stream 'glitch': the template variable 'detector_typo'"):
        expand_streams(_multi_stream(streams))


def test_the_known_template_variables_cover_every_attribute_of_a_built_orchestrator(tmp_path, monkeypatch):
    """The load-time list of names is derived from the class; a built orchestrator must not hold more values."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bbh.csv").write_text(_POPULATION)
    from gwmock.cli.adapter_orchestration import AdapterOrchestrator
    from gwmock.cli.utils.streams import _template_variable_names

    for config in expand_streams(_multi_stream(STREAMS)).values():
        orchestrator = AdapterOrchestrator.from_config(
            orchestration_config=config.orchestration,
            global_simulator_arguments=config.globals.simulator_arguments,
        )
        values = {name for name in dir(orchestrator) if not name.startswith("__")}
        values -= {name for name in values if inspect.isroutine(getattr(orchestrator, name))}
        assert values <= _template_variable_names()
