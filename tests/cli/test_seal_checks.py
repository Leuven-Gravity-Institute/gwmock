"""What seal finds in a release by its contents, and in the seeds of the withheld configuration."""

from __future__ import annotations

import bz2
import gzip
import io
import json
import lzma
import shutil
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from gwmock_data import hdf5
from typer.testing import CliRunner

from gwmock.cli.main import app
from gwmock.cli.seal import SealError, seal_release
from gwmock.cli.utils.hash import compute_content_hash, compute_file_hash
from gwmock.strain_schema import RUN_METADATA_ATTRIBUTE

_SEED = 0x5D3A_91C7_E2B8_4F61
_MASTER = 312557250818143700825682929581371331202


def _strain(path: Path, scale: float, channel: str = "E1:STRAIN") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdf5.write(hdf5.Group({channel: hdf5.Dataset(scale * np.arange(8.0), {"t0": 100.0, "dt": 0.25})}), str(path))
    return path


def _record(orchestration: dict, *files: tuple[Path, str]) -> dict:
    """A run's record of *files*, each with its kind of output."""
    return {
        "config": {"globals": {}, "orchestration": orchestration},
        "config_sha256": "sha256:0",
        "outputs": [{"path": f"output/{path.name}", "kind": kind, "channels": ["E1:STRAIN"]} for path, kind in files],
        "file_hashes": {path.name: compute_file_hash(path) for path, _ in files},
        "content_hashes": {path.name: compute_content_hash(path) for path, _ in files},
    }


_NOISE = {"noise": {"arguments": {"psd-file": "ET2026a_10km_psd", "detectors": ["E1"], "seed": _SEED}}}
_GLITCH = {"noise": {"arguments": {"glitches": [{"kind": "blip"}], "detectors": ["E1"], "seed": _SEED}}}
_BBH = {"population": {"backend": "file", "arguments": {"seed": _SEED}}, "signal": {"detectors": ["E1"]}}


class _Run:
    """A producer's run of three streams and their merge, and a release holding the merged file."""

    def __init__(self, root: Path) -> None:
        self.root, self.release, self.metadata = root, root / "release", root / "metadata"
        self.release.mkdir()
        self.metadata.mkdir()
        self.streams = {name: _strain(root / "output" / f"{name}.hdf5", n + 1.0) for n, name in enumerate(_KINDS)}
        records = {
            name: _record(orchestration, (self.streams[name], kind)) for name, (orchestration, kind) in _KINDS.items()
        }
        for name, record in records.items():
            (self.metadata / f"{name}.metadata.json").write_text(json.dumps(record))
        self.records = records
        merged = _strain(root / "output" / "strain.hdf5", 6.0)
        self.merge("strain", merged, *records)
        shutil.copy(merged, self.release)
        self.config = root / "mdc.yaml"
        self.configure(seed=_MASTER)

    def merge(self, name: str, path: Path, *sources: str) -> None:
        document = {
            "type": "merged",
            "source_files": {f"output/{source}.hdf5": self.records[source] for source in sources},
            "file_hashes": {path.name: compute_file_hash(path)},
        }
        (self.metadata / f"{name}.metadata.yaml").write_text(yaml.safe_dump(document))

    def configure(self, **changes) -> dict:
        document = {
            "seed": _MASTER,
            "sources": {"bbh": {"population": {"backend": "file"}}},
            "networks": {"et": {"detectors": ["E1"], "noise": {}, "sources": ["bbh"]}},
            **changes,
        }
        self.config.write_text(yaml.safe_dump(document))
        return document

    def seal(self, archive: str = "withheld.tar", **options):
        return seal_release(self.release, [self.config, self.metadata], self.root / archive, overwrite=True, **options)


#: What makes the configuration of a run one that gwmock can expand.
_WHOLE = {
    "globals": {"simulator-arguments": {"start-time": 0, "duration": 8, "total-duration": 8}},
    "sources": {"bbh": {"population": {"backend": "file"}, "signal": {"waveform-model": "IMRPhenomD"}}},
}
_KINDS = {"noise": (_NOISE, "noise"), "glitch": (_GLITCH, "noise"), "bbh": (_BBH, "signal")}


@pytest.fixture
def run(tmp_path: Path) -> _Run:
    """A run whose release seals."""
    return _Run(tmp_path)


class TestStreamOutputs:
    """One stream's data beside the strain leaves the rest by subtraction."""

    def test_the_merged_strain_is_published(self, run):
        assert run.seal().public_files == ("strain.hdf5",)

    @pytest.mark.parametrize(("stream", "held"), [("noise", "noise"), ("glitch", "glitches"), ("bbh", "signal")])
    def test_one_streams_output_is_refused_whatever_its_name(self, run, stream, held):
        shutil.copy(run.streams[stream], run.release / "extra.hdf5")
        with pytest.raises(SealError, match=rf"extra\.hdf5: a stream's own output \({held} alone\)"):
            run.seal()
        assert not (run.release / "SHA256SUMS").exists()
        assert "extra.hdf5" in run.seal(allow_stream_output=True).public_files

    def test_a_stream_written_again_is_recognised_by_its_contents(self, run):
        _strain(run.release / "again.hdf5", 1.0)
        with (run.release / "again.hdf5").open("ab") as handle:
            handle.write(b"\x00" * 64)
        with pytest.raises(SealError, match="noise alone"):
            run.seal()

    @pytest.mark.parametrize("name", ["again.dat", "again", "again.gwf"])
    def test_a_stream_written_again_is_recognised_under_any_ending(self, run, name):
        _strain(run.root / "again.hdf5", 1.0).rename(run.release / name)
        with (run.release / name).open("ab") as handle:
            handle.write(b"\x00" * 64)
        with pytest.raises(SealError, match="noise alone"):
            run.seal()

    @pytest.mark.parametrize("ending", ["hdf5", "gwf", "dat"])
    def test_a_stream_under_another_channel_name_is_recognised(self, run, ending):
        copy = run.release / f"other.{ending}"
        if ending == "hdf5":
            _strain(copy, 1.0, channel="E1:OTHER")
        else:
            timeseries = pytest.importorskip("gwpy.timeseries")
            series = timeseries.TimeSeries(np.arange(8.0), t0=100.0, dt=0.25, name="E1:OTHER", channel="E1:OTHER")
            series.write(str(copy.with_suffix(".gwf")), format="gwf")
            copy.with_suffix(".gwf").rename(copy)
        with pytest.raises(SealError, match="noise alone"):
            run.seal()

    @pytest.mark.parametrize("names", [("E1:A", "L1:A"), ("Z1:A", "L1:STRAIN"), ("L1:STRAIN", "E1:STRAIN")])
    def test_a_stream_of_several_channels_is_recognised_under_any_names(self, run, names):
        """Renamed in their order, in another one, and with the two names exchanged."""

        def write(path: Path, *channels: str) -> Path:
            data = zip(channels, (np.arange(8.0), np.ones(8)), strict=True)
            meta = {"t0": 100.0, "dt": 0.25}
            hdf5.write(hdf5.Group({name: hdf5.Dataset(values, meta) for name, values in data}), str(path))
            return path

        stream = write(run.root / "output" / "pair.hdf5", "E1:STRAIN", "L1:STRAIN")
        record = _record(_NOISE, (stream, "noise"))
        record["outputs"][0]["channels"] = ["E1:STRAIN", "L1:STRAIN"]
        (run.metadata / "pair.metadata.json").write_text(json.dumps(record))
        write(run.release / "x.hdf5", *names)
        with pytest.raises(SealError, match=r"x\.hdf5: a stream's own output \(noise alone\)"):
            run.seal()

    def test_a_file_of_many_channels_is_published_only_as_a_recorded_merge(self, run):
        """Too many to try every pairing of names and data: renamed, refused; the merge itself, accepted."""

        def write(path: Path, scale: float, prefix: str = "D") -> Path:
            meta = {"t0": 100.0, "dt": 0.25}
            data = {f"{prefix}{i}:STRAIN": hdf5.Dataset(np.arange(8.0) * scale + i, meta) for i in range(5)}
            hdf5.write(hdf5.Group(data), str(path))
            return path

        stream = write(run.root / "output" / "five.hdf5", 1.0)
        record = _record(_NOISE, (stream, "noise"))
        record["outputs"][0]["channels"] = [f"D{i}:STRAIN" for i in range(5)]
        (run.metadata / "five.metadata.json").write_text(json.dumps(record))
        renamed = write(run.release / "renamed.hdf5", 1.0, prefix="Z")
        with pytest.raises(SealError, match=r"renamed\.hdf5: a file of 5 channels"):
            run.seal()
        assert "renamed.hdf5" in run.seal(allow_stream_output=True).public_files
        renamed.unlink()
        merged = write(run.release / "merged.hdf5", 3.0)
        with pytest.raises(SealError, match=r"merged\.hdf5: a file of 5 channels"):
            run.seal()
        run.merge("merged5", merged, "noise", "bbh")
        assert "merged.hdf5" in run.seal().public_files

    @pytest.mark.parametrize("name", ["x.hdf5", "x.dat"])
    @pytest.mark.parametrize("attribute", ["other", RUN_METADATA_ATTRIBUTE])
    def test_an_attribute_that_is_not_text_is_refused_without_a_crash(self, run, name, attribute):
        h5py = pytest.importorskip("h5py")
        with h5py.File(run.release / name, "w") as file:
            file.attrs[attribute] = np.bytes_(b"\xff\xfe\xfd")
        with pytest.raises(SealError, match="embedded run record"):
            run.seal()

    @pytest.mark.parametrize("name", ["x.hdf5", "x.dat", "x.gwf"])
    def test_a_record_inside_an_hdf5_file_is_found_under_any_ending(self, run, name):
        data = {"E1:STRAIN": hdf5.Dataset(np.ones(8), {"t0": 100.0, "dt": 0.25})}
        document = json.dumps(run.records["noise"])
        hdf5.write(hdf5.Group(data, {RUN_METADATA_ATTRIBUTE: document}), str(run.root / "x.hdf5"))
        (run.root / "x.hdf5").rename(run.release / name)
        with pytest.raises(SealError, match=f"{name}: an HDF5 file carrying its run's record"):
            run.seal()
        assert name in run.seal(allow_embedded_record=True).public_files

    @pytest.mark.parametrize(
        ("arguments", "held"),
        [
            ({}, "noise"),
            ({"low-frequency-cutoff": 2.5}, "noise"),
            ({"glitches": [{}], "high-frequency-cutoff": 900.0, "fill-below-cutoff": True}, "glitches"),
            ({"glitches": [{}], "spectral-lines": [{}]}, "glitches and noise"),
        ],
    )
    def test_the_noise_arguments_say_what_a_stream_holds(self, run, arguments, held):
        orchestration = {"noise": {"arguments": {"detectors": ["E1"], "seed": _SEED, **arguments}}}
        run.records["noise"] = _record(orchestration, (run.streams["noise"], "noise"))
        (run.metadata / "noise.metadata.json").write_text(json.dumps(run.records["noise"]))
        # The merged file's record quotes the streams' records, so it changes with them.
        run.merge("strain", run.root / "output" / "strain.hdf5", *run.records)
        shutil.copy(run.streams["noise"], run.release / "x.hdf5")
        with pytest.raises(SealError, match=rf"x\.hdf5: a stream's own output \({held} alone\)"):
            run.seal()

    def test_a_merge_without_noise_or_without_signal_is_refused(self, run):
        for name, sources, held in (("a", ("noise", "glitch"), "glitches and noise"), ("b", ("bbh",), "signal")):
            merged = _strain(run.root / "output" / f"{name}.hdf5", 10.0 + len(name + held))
            run.merge(name, merged, *sources)
            shutil.copy(merged, run.release)
            with pytest.raises(SealError, match=rf"{name}\.hdf5: a stream's own output \({held} alone\)"):
                run.seal()
            (run.release / merged.name).unlink()

    def test_a_run_that_writes_signal_and_noise_apart_publishes_neither(self, run):
        both = _record({**_NOISE, **_BBH}, (run.streams["noise"], "noise"), (run.streams["bbh"], "signal"))
        for old in run.metadata.iterdir():
            old.unlink()
        (run.metadata / "orchestration-0.metadata.json").write_text(json.dumps(both))
        for stream, held in (("noise", "noise"), ("bbh", "signal")):
            shutil.copy(run.streams[stream], run.release / "x.hdf5")
            with pytest.raises(SealError, match=f"{held} alone"):
                run.seal()

    @pytest.mark.parametrize(("stream", "held"), [("noise", "noise"), ("bbh", "signal")])
    def test_a_merge_of_one_kind_of_a_run_that_writes_both_is_refused(self, run, stream, held):
        """The run's record speaks of signal and noise; the file that was merged has one of them."""
        both = _record({**_NOISE, **_BBH}, (run.streams["noise"], "noise"), (run.streams["bbh"], "signal"))
        run.records["noise"] = run.records["bbh"] = both
        merged = _strain(run.root / "output" / "half.hdf5", 20.0)
        run.merge("half", merged, stream)
        shutil.copy(merged, run.release)
        with pytest.raises(SealError, match=rf"half\.hdf5: a stream's own output \({held} alone\)"):
            run.seal()
        run.merge("half", merged, "noise", "bbh")
        assert "half.hdf5" in run.seal().public_files

    @pytest.mark.parametrize("change", ["no kind", "one name"])
    def test_a_merge_of_a_file_of_unknown_kind_is_refused(self, run, change):
        """The record does not say whether the file that was merged holds the signal or the noise."""
        both = _record({**_NOISE, **_BBH}, (run.streams["noise"], "noise"), (run.streams["bbh"], "signal"))
        if change == "no kind":
            del both["outputs"][0]["kind"]
        else:
            both["outputs"][1]["path"] = "output/signal/noise.hdf5"
        run.records["noise"] = both
        merged = _strain(run.root / "output" / "half.hdf5", 20.0)
        run.merge("half", merged, "noise")
        shutil.copy(merged, run.release)
        with pytest.raises(SealError, match=r"half\.hdf5: a stream's own output \(signal or noise alone\)"):
            run.seal()

    def test_the_times_without_data_make_no_merge_whole(self, run):
        times = _strain(run.root / "output" / "times.hdf5", 5.0)
        files = ((run.streams["noise"], "noise"), (run.streams["bbh"], "signal"), (times, "duty-cycle"))
        run.records["noise"] = run.records["times"] = _record({**_NOISE, **_BBH}, *files)
        run.streams["times"] = times
        merged = _strain(run.root / "output" / "half.hdf5", 20.0)
        run.merge("half", merged, "noise", "times")
        shutil.copy(merged, run.release)
        with pytest.raises(SealError, match=r"half\.hdf5: a stream's own output \(noise alone\)"):
            run.seal()

    def test_the_times_without_data_are_published(self, run):
        segments = run.release / "E1-SEGMENTS.txt"
        segments.write_text("0 1000 1100\n")
        record = _record(_NOISE, (run.streams["noise"], "noise"), (segments, "duty-cycle-segments"))
        (run.metadata / "noise.metadata.json").write_text(json.dumps(record))
        assert "E1-SEGMENTS.txt" in run.seal().public_files


class TestDescriptionsOfTheRun:
    """Files recognised by what they hold."""

    @pytest.mark.parametrize("name", ["noise.metadata.json", "strain.metadata.yaml"])
    def test_a_renamed_metadata_record_is_refused(self, run, name):
        text = (run.metadata / name).read_text() + "\n"  # one byte more, so it is no copy of the withheld file
        (run.release / "notes.txt").write_text(text)
        with pytest.raises(SealError, match=r"notes\.txt: a gwmock metadata record"):
            run.seal()
        assert "notes.txt" in run.seal(allow_bookkeeping=True).public_files

    def test_a_renamed_truth_index_is_refused(self, run):
        index = {"0": {"batches": [{"frames": ["output/bbh.hdf5"], "metadata": "x"}], "coa_time": 104.2}}
        (run.release / "times").write_text(yaml.safe_dump(index))
        with pytest.raises(SealError, match="times: a gwmock truth index"):
            run.seal()

    @pytest.mark.parametrize(
        "log",
        [
            "14:53 INFO     Config mode: mdc.yaml            simulate.py:383\n14:54 WARNING  coa_time 104.2 x.py:4\n",
            "14:53 CRITICAL no frame for the event at 104.2   adapter_orchestration.py:2364\n",
            "14:53 gwmock INFO    : coa_time 104.2\n",
        ],
    )
    def test_a_run_log_is_refused(self, run, log):
        (run.release / "readme").write_text(log)
        with pytest.raises(SealError, match="readme: a gwmock run log"):
            run.seal()

    def test_a_long_line_of_levels_does_not_take_the_square_of_its_length(self, run):
        """400,000 levels in one line: a second here, hours when each starts a scan of the rest of the line."""
        (run.release / "readme").write_text("INFO " * 400_000)
        started = time.perf_counter()
        assert "readme" in run.seal().public_files
        assert time.perf_counter() - started < 30

    @pytest.mark.parametrize(
        ("wrap", "reason"),
        [
            (lambda record: {"record": record}, "metadata record"),
            (lambda record: {"runs": [record]}, "metadata record"),
            (lambda record: [record], "metadata record"),
            (lambda record: {"config": record["config"]}, "configuration"),
            (lambda _: {"signals": {"0": {"batches": [{"frames": ["a.gwf"]}]}}}, "truth index"),
            (lambda _: {"0": {"batches": []}, "1": {"batches": [{"frames": ["a.gwf"]}]}}, "truth index"),
            (lambda _: {"0": {"metadata": "x", "frames": ["a.hdf5"]}}, "truth index"),
            (lambda _: {"kind": "gwmock-private-metadata", "author": "someone"}, "private details file"),
        ],
    )
    def test_a_description_inside_another_document_is_refused(self, run, wrap, reason):
        (run.release / "notes").write_text(json.dumps(wrap(run.records["noise"])))
        with pytest.raises(SealError, match=f"notes: a gwmock {reason}"):
            run.seal()

    def test_a_configuration_in_the_second_yaml_document_is_refused(self, run):
        (run.release / "notes").write_text("title: x\n---\n" + run.config.read_text())
        with pytest.raises(SealError, match="notes: a gwmock configuration"):
            run.seal()

    @pytest.mark.parametrize(
        "text",
        [
            "orchestration: {service: local, steps: [a, b]}\n",
            '{"config": {"name": "x"}, "outputs": [{"path": "a"}]}',
            '{"video": {"frames": ["one.png", "two.png"]}}',
            "10:01 INFO  another program  main_loop.py:12\n",
            "10:01 INFO  another program  config.py:12 loaded\n",
            "PK is not always a zip file\n",
        ],
    )
    def test_an_ordinary_text_file_is_published(self, run, text):
        (run.release / "notes").write_text(text)
        assert "notes" in run.seal().public_files

    def test_a_copy_of_a_withheld_file_is_refused(self, run):
        (run.metadata / "state.bin").write_bytes(b"%PDF-1.7 state")
        (run.release / "data.bin").write_bytes(b"%PDF-1.7 state")
        with pytest.raises(SealError, match=r"data\.bin: the same bytes as the withheld metadata/state\.bin"):
            run.seal()
        assert "data.bin" in run.seal(allow_bookkeeping=True).public_files

    def test_empty_files_are_not_copies_of_each_other(self, run):
        (run.metadata / "empty").touch()
        (run.release / "marker").touch()
        assert "marker" in run.seal().public_files

    def test_an_earlier_seals_archive_is_refused(self, run):
        run.seal("first.tar")
        (run.root / "first.tar").rename(run.release / "more-data")
        with pytest.raises(SealError, match="more-data: an archive written by gwmock seal"):
            run.seal(allow_unchecked=True)
        assert "more-data" in run.seal(allow_bookkeeping=True).public_files

    @pytest.mark.parametrize("kind", ["gzip", "bzip2", "xz", "zip", "tar", "tar.gz"])
    def test_a_file_that_cannot_be_looked_into_is_refused(self, run, kind):
        data = run.config.read_bytes() + b" "
        buffer = io.BytesIO()
        if kind == "zip":
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr("mdc.yaml", data)
        elif kind.startswith("tar"):
            with tarfile.open(fileobj=buffer, mode="w:gz" if kind.endswith("gz") else "w") as archive:
                info = tarfile.TarInfo("mdc.yaml")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        else:
            buffer.write({"gzip": gzip.compress, "bzip2": bz2.compress, "xz": lzma.compress}[kind](data))
        (run.release / "part.dat").write_bytes(buffer.getvalue())
        with pytest.raises(SealError, match=rf"part\.dat: a {kind.split('.')[0]} .*contents are not checked"):
            run.seal()
        assert "part.dat" in run.seal(allow_unchecked=True).public_files

    @pytest.mark.parametrize("data", [b"\x0b\x02\x80seed: 7\x03", b"LZIP\x01\x0c\xff", b"PK\x05\x06" + bytes(18)])
    def test_a_binary_file_of_an_unknown_format_is_refused(self, run, data):
        """Such as a Brotli file, which starts with no fixed bytes."""
        (run.release / "part.dat").write_bytes(data)
        with pytest.raises(SealError, match=r"part\.dat: a .*contents are not checked"):
            run.seal()
        assert "part.dat" in run.seal(allow_unchecked=True).public_files

    @pytest.mark.parametrize("head", [b"\x89PNG\r\n\x1a\n", b"%PDF-1.7\n", b"\xff\xd8\xff\xe0"])
    def test_figures_are_published(self, run, head):
        (run.release / "part.dat").write_bytes(head + b"\x00\xff")
        assert "part.dat" in run.seal().public_files

    @pytest.mark.parametrize("values", [np.arange(5.0), np.zeros(0)])
    def test_arrays_are_published(self, run, values):
        np.save(run.release / "curve.npy", values)
        assert "curve.npy" in run.seal().public_files

    @pytest.mark.parametrize("head", [b"\x93NUMPY", b"\x89HDF\r\n\x1a\n"])
    def test_a_data_file_that_cannot_be_read_is_refused(self, run, head):
        (run.release / "part.dat").write_bytes(head + b"\x00\xff" * 40)
        with pytest.raises(SealError, match=r"part\.dat: a data file that cannot be read"):
            run.seal(allow_embedded_record=True)
        assert "part.dat" in run.seal(allow_embedded_record=True, allow_unchecked=True).public_files

    @pytest.mark.parametrize("without", ["records", "stream check"])
    def test_an_unreadable_data_file_is_refused_without_the_stream_check(self, run, without):
        (run.release / "part.npy").write_bytes(b"\x93NUMPY" + b"\x00\xff" * 40)
        withheld = [run.root / "mdc.yaml"] if without == "records" else [run.root / "mdc.yaml", run.metadata]
        with pytest.raises(SealError, match=r"part\.npy: a data file that cannot be read"):
            seal_release(
                run.release, withheld, run.root / "withheld.tar", allow_stream_output=without == "stream check"
            )

    @pytest.mark.requires_gwpy
    @pytest.mark.parametrize("kept", [1.0, 0.9, 0.1])
    def test_a_frame_file_that_was_cut_off_is_refused(self, run, kept):
        """The frame library ends the process on such a file, without a word on which file it was."""
        series = pytest.importorskip("gwpy.timeseries").TimeSeries(np.arange(4096.0), t0=100, dt=0.25, name="E1:X")
        file = run.release / "E-A-100-1024.gwf"
        series.write(file)
        file.write_bytes(file.read_bytes()[: int(kept * file.stat().st_size)])
        if kept == 1:
            assert file.name in run.seal().public_files
            return
        with pytest.raises(SealError, match=r"E-A-100-1024\.gwf: a data file that cannot be read"):
            run.seal()

    def test_a_file_of_zeros_is_no_archive(self, run):
        (run.release / "blank.dat").write_bytes(bytes(2048))
        assert "blank.dat" in run.seal().public_files


class TestSeeds:
    """A seed that can be found by trying gives every injection to whoever knows one."""

    @pytest.mark.parametrize("seed", [0, 7, 20250101, 2**32 - 1, 2**63 - 1])
    def test_a_guessable_master_seed_is_refused(self, run, seed):
        run.configure(seed=seed)
        with pytest.raises(SealError, match=rf"mdc\.yaml: 'seed' has {seed.bit_length()} bits, fewer than 64") as error:
            run.seal()
        assert "secrets.randbits(128)" in str(error.value)
        assert not (run.root / "withheld.tar").exists()
        assert run.seal(allow_guessable_seed=True).public_files

    def test_a_guessable_seed_set_for_one_component_is_refused(self, run):
        run.configure(sources={"bbh": {"seed": 42, "population": {"backend": "file"}}})
        with pytest.raises(SealError, match=r"'sources\.bbh\.seed' has 6 bits, fewer than 56"):
            run.seal()

    def test_a_streams_file_is_checked_too(self, run):
        streams = {"noise": {"orchestration": {"noise": {"arguments": {"glitches": [{"seed": "12"}], "seed": _SEED}}}}}
        run.config.write_text(yaml.safe_dump({"streams": streams}))
        with pytest.raises(SealError, match=r"arguments\.glitches\.0\.seed' has 4 bits"):
            run.seal()

    def test_the_records_are_checked_when_no_configuration_is_withheld(self, run):
        guessable = {"noise": {"arguments": {"psd-file": "x", "seed": 1103}}}
        record = _record(guessable, (run.streams["noise"], "noise"))
        (run.metadata / "noise.metadata.json").write_text(json.dumps(record))
        with pytest.raises(SealError, match=r"noise\.metadata\.json: .*seed' has 11 bits"):
            seal_release(run.release, [run.metadata], run.root / "withheld.tar")

    def test_the_records_inside_a_merged_record_are_checked(self, run):
        guessable = {"noise": {"arguments": {"psd-file": "x", "seed": 1103}}}
        run.records["noise"] = _record(guessable, (run.streams["noise"], "noise"))
        run.merge("strain", run.root / "output" / "strain.hdf5", "noise", "bbh")
        only = run.metadata / "strain.metadata.yaml"
        with pytest.raises(SealError, match=r"strain\.metadata\.yaml: .*seed' has 11 bits"):
            seal_release(run.release, [only], run.root / "withheld.tar")

    def test_the_record_of_another_run_is_checked_beside_a_configuration(self, run):
        run.configure(seed=2**127)
        run.records["noise"]["seed"] = 1103
        (run.metadata / "noise.metadata.json").write_text(json.dumps(run.records["noise"]))
        run.merge("strain", run.root / "output" / "strain.hdf5", "noise", "bbh")
        with pytest.raises(SealError, match=r"'seed' has 11 bits, fewer than 56") as error:
            run.seal()
        assert str(error.value).count("11 bits") == 1  # both records have it

    @pytest.mark.parametrize(("bits", "refused"), [(41, True), (55, True), (56, False)])
    def test_the_seed_of_a_record_without_a_configuration_needs_56_bits(self, run, bits, refused):
        run.records["noise"]["seed"] = 2 ** (bits - 1)
        record = run.metadata / "noise.metadata.json"
        record.write_text(json.dumps(run.records["noise"]))
        withheld = [record, run.metadata / "strain.metadata.yaml"]
        if not refused:
            assert seal_release(run.release, withheld, run.root / "withheld.tar").public_files
            return
        with pytest.raises(SealError, match=rf"'seed' has {bits} bits, fewer than 56"):
            seal_release(run.release, withheld, run.root / "withheld.tar")

    @pytest.mark.parametrize("configured", [False, True])
    @pytest.mark.parametrize(("bits", "refused"), [(63, True), (64, False)])
    def test_the_master_seed_in_a_record_needs_64_bits(self, run, configured, bits, refused):
        document = run.configure(seed=2 ** (bits - 1))
        run.records["noise"]["config"] = document
        (run.metadata / "noise.metadata.json").write_text(json.dumps(run.records["noise"]))
        run.configure(seed=2**127)
        withheld = [run.metadata, *([run.config] if configured else [])]
        if refused:
            with pytest.raises(SealError, match=r"noise\.metadata\.json: 'config\.seed' has 63 bits, fewer than 64"):
                seal_release(run.release, withheld, run.root / "withheld.tar")
        else:
            assert seal_release(run.release, withheld, run.root / "withheld.tar").public_files

    @pytest.mark.parametrize("configured", [False, True])
    @pytest.mark.parametrize(
        ("where", "added"),
        [
            ("simulator_metadata.orchestration.population.seed", {"population": {"seed": 7}}),
            ("simulator_metadata.orchestration.signal.segment_seed", {"signal": {"segment_seed": 7}}),
            ("simulator_metadata.orchestration.noise.stream_seed", {"noise": {"stream_seed": 7}}),
            (r"simulator_metadata.orchestration.segment_seeds\.1", {"segment_seeds": [2**62, 7]}),
            ("simulator_metadata.orchestration.random-seed", {"random-seed": "7"}),
            ("simulator_metadata.orchestration.randomseed", {"randomseed": 7}),
            ("simulator_metadata.orchestration.noiseSeeds", {"noiseSeeds": 7}),
            (r"simulator_metadata.orchestration.seeds\.bbh", {"seeds": {"bbh": 7}}),
            (r"simulator_metadata.orchestration.seeds\.0\.0", {"seeds": [["7"]]}),
        ],
    )
    def test_every_seed_in_a_record_is_checked(self, run, configured, where, added):
        run.records["noise"]["simulator_metadata"] = {"orchestration": added}
        (run.metadata / "noise.metadata.json").write_text(json.dumps(run.records["noise"]))
        run.configure()
        withheld = [run.metadata, *([run.config] if configured else [])]
        needed = 32 if "segment_seed" in where else 56
        with pytest.raises(SealError, match=rf"noise\.metadata\.json: '{where}' has 3 bits, fewer than {needed}"):
            seal_release(run.release, withheld, run.root / "withheld.tar")

    def test_a_master_seed_that_equals_a_derived_seed_is_still_refused(self, run):
        from gwmock.simulator.seeds import derive_seed

        document = run.configure(**_WHOLE)
        master = derive_seed(_MASTER, "sources", "bbh")
        run.records["noise"]["config"] = {**document, "seed": master}
        (run.metadata / "noise.metadata.json").write_text(json.dumps(run.records["noise"]))
        with pytest.raises(SealError, match=r"'config\.seed' has \d+ bits, fewer than 64"):
            run.seal()

    @pytest.mark.parametrize("layout", ["networks", "streams", "record"])
    @pytest.mark.parametrize("used", ["population", "noise/stream", "duty-cycle"])
    @pytest.mark.parametrize("short", ["population", "noise/stream", "duty-cycle"])
    def test_a_short_seed_is_refused_only_if_the_run_draws_from_it(self, run, layout, used, short):
        """gwmock derives and records seeds that nothing draws from; one in 32,768 is short."""
        from gwmock.cli.seal_checks import WithheldRun
        from gwmock.simulator.seeds import derive_seed

        labels = {name: tuple(name.split("/")) for name in ("population", "noise/stream", "duty-cycle")}

        def bits(seed):
            return {name: derive_seed(seed, *label).bit_length() for name, label in labels.items()}

        def only_short(seed):
            found = bits(seed)
            return found.pop(short) < 48 and min(found.values()) >= 48

        # A network's noise draws from no population, and a source from no noise.
        component = ("sources", "bbh") if used == "population" else ("networks", "one", "noise")
        if layout == "networks" and used != "duty-cycle":
            master = next(m for m in range(2**127, 2**127 + 10**6) if only_short(derive_seed(m, *component)))
            network = {"sources": ["bbh"]} if used == "population" else {"noise": {"arguments": {"psd-file": "x"}}}
            sources = {"sources": _WHOLE["sources"]} if used == "population" else {}
            document = {"seed": master, "networks": {"one": {"detectors": ["E1"], **network}}, **sources}
        else:
            seed = next(s for s in range(2**62, 2**62 + 10**6) if only_short(s))
            sections = {"population": {"population": {"backend": "file"}, "signal": {}}}
            sections["noise/stream"] = {"noise": {"arguments": {"psd-file": "x"}}}
            sections["duty-cycle"] = {"population": None, "duty-cycle": {}, "signal": {"detectors": ["E1"]}}
            config = {"globals": {"simulator-arguments": {"seed": seed}}, "orchestration": sections[used]}
            document = {"streams": {"a": config}}
            if layout == "record":
                stream_seed = {"noise": {"stream_seed": derive_seed(seed, "noise", "stream")}}
                document = {"config": config, "config_sha256": "x", "seed": seed, "simulator_metadata": stream_seed}
        run.config.write_text(yaml.safe_dump(document))
        found = WithheldRun([run.config]).guessable
        assert [line.split("derived '")[1].split("'")[0] for line in found] == ([short] if short == used else [])

    @pytest.mark.parametrize(("bits", "refused"), [(31, True), (32, False), (52, False)])
    @pytest.mark.parametrize("key", ["segment_seed", "segment_seeds", "segment-seeds"])
    def test_the_seed_of_a_segment_needs_32_bits(self, run, key, bits, refused):
        """One in 128 has fewer than 56. Which segment it is of is not always recorded, so it cannot be derived here."""
        value = 2 ** (bits - 1)
        run.records["noise"]["simulator_metadata"] = {key: [value] if key.endswith("s") else value}
        (run.metadata / "noise.metadata.json").write_text(json.dumps(run.records["noise"]))
        if not refused:
            assert run.seal().public_files
            return
        with pytest.raises(SealError, match=rf"{key}.* has 31 bits, fewer than 32"):
            run.seal()

    @pytest.mark.parametrize("inside", [None, "seeds", "component_seeds", "signal"])
    @pytest.mark.parametrize(
        ("key", "needed"),
        [
            *(
                (key, 32)
                for key in ("segment_seed", "segment-seeds", "segmentSeed", "segmentseeds", "firstSegmentSeed")
            ),
            *((key, 56) for key in ("seed", "seeds", "random-seed", "noiseSeed", "MYSEEDS", "random seed")),
        ],
    )
    def test_the_limit_of_a_seed_does_not_depend_on_the_spelling_or_place_of_its_key(self, run, key, needed, inside):
        from gwmock.cli.seal_checks import WithheldRun

        for bits in (needed - 1, needed):
            entry = {key: 2 ** (bits - 1)}
            run.records["noise"]["simulator_metadata"] = {inside: entry} if inside else entry
            record = run.metadata / "noise.metadata.json"
            record.write_text(json.dumps(run.records["noise"]))
            found = WithheldRun([record]).guessable
            assert len(found) == (bits < needed)
            assert all(f"has {bits} bits, fewer than {needed}" in message for message in found)

    @pytest.mark.parametrize("key", ["seed", "segment_seed"])
    def test_what_is_within_a_master_seed_needs_as_many_bits(self, run, key):
        from gwmock.cli.seal_checks import WithheldRun

        run.records["noise"]["config"] = {**_WHOLE, "seed": {key: 2**62}}
        record = run.metadata / "noise.metadata.json"
        record.write_text(json.dumps(run.records["noise"]))
        assert any("has 63 bits, fewer than 64" in message for message in WithheldRun([record]).guessable)

    @pytest.mark.parametrize("seed", [7, "7", "+7", " 7 ", 7.0, True])
    def test_a_seed_is_read_as_gwmock_reads_it(self, run, seed):
        run.configure(sources={"bbh": {"seed": seed, "population": {"backend": "file"}}})
        with pytest.raises(SealError, match=r"'sources\.bbh\.seed' has [13] bits?, fewer than 56"):
            run.seal()

    @pytest.mark.parametrize("value", [True, False, None, "drawn", float("nan"), float("inf")])
    def test_what_is_no_seed_is_accepted(self, run, value):
        run.records["noise"]["simulator_metadata"] = {"draw_seed": value}
        (run.metadata / "noise.metadata.yaml").write_text(yaml.safe_dump(run.records["noise"]))
        assert run.seal().public_files

    def test_a_run_without_a_seed_derives_none(self, run):
        """The noise's null is kept beside a shared seed, so nothing is derived from the shared one."""
        from gwmock.cli.seal_checks import WithheldRun
        from gwmock.simulator.seeds import derive_seed

        shared = next(s for s in range(2**62, 2**62 + 10**6) if derive_seed(s, "noise", "stream").bit_length() < 48)
        arguments = {"psd-file": "x", "seed": None}
        config = {"globals": {"simulator-arguments": {"seed": shared}}}
        run.config.write_text(yaml.safe_dump({**config, "orchestration": {"noise": {"arguments": arguments}}}))
        assert WithheldRun([run.config]).guessable == []
        del arguments["seed"]
        run.config.write_text(yaml.safe_dump({**config, "orchestration": {"noise": {"arguments": arguments}}}))
        assert len(WithheldRun([run.config]).guessable) == 1

    @pytest.mark.parametrize(("bits", "refused"), [(47, True), (48, False), (54, False)])
    def test_a_record_with_the_whole_configuration_derives_its_seeds(self, run, bits, refused):
        from gwmock.simulator.seeds import derive_seed

        masters = range(2**127, 2**127 + 10**6)
        master = next(m for m in masters if derive_seed(m, "sources", "bbh").bit_length() == bits)
        seed = derive_seed(master, "sources", "bbh")
        document = run.configure(**{**_WHOLE, "seed": master})
        run.records["noise"].update(config=document, seed=seed, globals_config={"simulator-arguments": {"seed": seed}})
        (run.metadata / "noise.metadata.json").write_text(json.dumps(run.records["noise"]))
        withheld, archive = [run.metadata], run.root / "withheld.tar"
        if not refused:
            assert seal_release(run.release, withheld, archive).public_files
            return
        with pytest.raises(SealError, match=r"noise\.metadata\.json: the seed derived for 'sources/bbh' has 47 bits"):
            seal_release(run.release, withheld, archive)

    def test_every_seed_that_a_run_records_is_given_or_derived(self, tmp_path, monkeypatch):
        """Were one not recognised, one run in 128 or so would be refused, after all its jobs."""
        from gwmock.cli.seal_checks import WithheldRun

        monkeypatch.chdir(tmp_path)
        frame = {"sampling-frequency": 256, "duration": 8, "total-duration": 16, "start-time": 1_000_000_000}
        component = {"family": {"burst_model": "sine_gaussian", "frequency": 36.0, "quality_factor": 9.0}}
        population = {"energy": 1e-6, "components": [{**component, "rate_density": 3e13, "max_distance": 5.0}]}
        backend = "gwmock_pop.simulators:StandardCandleBurstPopulation"
        document = {
            "seed": _MASTER,
            "globals": {"simulator-arguments": frame},
            "output": {
                "file_name": "E-{{ detectors }}_{{ component }}-{{ start_time }}-{{ duration }}.hdf5",
                "arguments": {"channel": "{{ detectors }}:RAW"},
            },
            "sources": {
                "burst": {
                    "population": {"backend": backend, "arguments": population},
                    "signal": {"backend": "burst", "minimum-frequency": 10},
                }
            },
            "networks": {
                "one": {
                    "detectors": ["H1"],
                    "noise": {"arguments": {"psd_file": "ET_10_full_cryo_psd"}},
                    "sources": ["burst"],
                }
            },
        }
        config = tmp_path / "mdc.yaml"
        config.write_text(yaml.safe_dump(document))
        result = CliRunner().invoke(app, ["simulate", str(config)])
        assert result.exit_code == 0, result.output
        records = sorted(Path("metadata").rglob("*.metadata.json"))
        assert len(records) == 4  # two streams, two segments
        # With a limit that no seed meets, only those that are given or that nothing derives are named.
        monkeypatch.setattr("gwmock.cli.seal_checks.MASTER_SEED_BITS", 65)
        monkeypatch.setattr("gwmock.cli.seal_checks.SEED_BITS", 64)
        monkeypatch.setattr("gwmock.cli.seal_checks.DERIVED_SEED_BITS", 0)
        assert WithheldRun([config, *records]).guessable == []
        named = {line.split("'")[1] for line in WithheldRun(records).guessable}
        assert named == {"config.orchestration.noise.arguments.seed", "config.globals.simulator-arguments.seed"}

    def test_a_short_seed_is_accepted_only_if_the_configuration_derives_it(self, run, monkeypatch):
        from gwmock.simulator.seeds import derive_seed

        masters = range(2**127, 2**127 + 10_000)
        master, short = next((m, s) for m in masters if 48 <= (s := derive_seed(m, "sources", "bbh")).bit_length() < 56)
        run.records["noise"]["seed"] = short
        (run.metadata / "noise.metadata.json").write_text(json.dumps(run.records["noise"]))
        run.configure(seed=master, **_WHOLE)
        assert run.seal().public_files
        (run.root / "withheld.tar").unlink()
        (run.release / "SHA256SUMS").unlink()
        monkeypatch.setattr("gwmock.cli.seal_checks.DERIVED_SEED_BITS", 56)
        with pytest.raises(
            SealError, match=r"mdc\.yaml: the seed derived for 'sources/bbh' has \d+ bits, fewer than 56"
        ):
            run.seal()
        monkeypatch.undo()
        run.configure(seed=2**127 + 20_000, **_WHOLE)  # a configuration that does not derive it
        with pytest.raises(SealError, match=r"noise\.metadata\.json: 'seed' has \d+ bits, fewer than 56"):
            run.seal()

    @pytest.mark.parametrize(
        "text",
        [
            "seed: 7\nnetworks: {one: {detectors: [H1], noise: {}}}\nsources: &a {self: *a}\n",
            "- {seed: 7, networks: {one: {detectors: [H1], noise: {}}}}\n",
            "a: 1\n---\nseed: 7\nnetworks: {one: {detectors: [H1], noise: {}}}\n",
        ],
        ids=["refers to itself", "in a list", "second document"],
    )
    def test_the_seed_of_a_configuration_in_another_form_is_found(self, run, text):
        (run.metadata / "mdc.yaml").write_text(text)
        with pytest.raises(SealError, match=r"mdc\.yaml: 'seed' has 3 bits"):
            run.seal()

    def test_a_merged_record_that_is_its_own_source_is_checked(self, run):
        (run.metadata / "loop.yaml").write_text("&r\ntype: merged\nseed: 7\nsource_files: {self: *r}\n")
        with pytest.raises(SealError, match=r"loop\.yaml: 'seed' has 3 bits"):
            run.seal()

    def test_a_withheld_file_is_checked_whatever_its_size(self, run, monkeypatch):
        run.configure(seed=7)
        monkeypatch.setattr("gwmock.cli.seal_checks.SCAN_LIMIT_BYTES", 10)
        monkeypatch.setattr("gwmock.cli.seal.unchecked_text_reason", lambda _: None)
        with pytest.raises(SealError, match=r"mdc\.yaml: 'seed' has 3 bits"):
            run.seal()

    @pytest.mark.parametrize("draw", [0, 2**62 - 1])
    def test_every_seed_drawn_as_advised_is_accepted(self, run, draw, monkeypatch, capsys):
        import secrets

        from gwmock.cli.seal_checks import DRAW_SEED

        monkeypatch.setattr(secrets, "randbits", lambda _: draw)
        exec(DRAW_SEED.split('"')[1])  # noqa: S102
        seed = int(capsys.readouterr().out)
        assert seed < 2**63  # the most every backend takes
        run.configure(sources={"bbh": {"seed": seed, "population": {"backend": "file"}}})
        assert run.seal().public_files

    def test_the_seed_itself_is_not_shown(self, run):
        run.configure(seed=20250101)
        with pytest.raises(SealError) as error:
            run.seal()
        assert "20250101" not in str(error.value)


def test_the_overrides_reach_the_command(run):
    """Each check can be turned off on the command line, by the option its message names."""
    run.configure(seed=7)
    shutil.copy(run.streams["noise"], run.release / "noise.hdf5")
    (run.release / "x.gz").write_bytes(gzip.compress(b"x"))
    command = ["seal", str(run.release), "--withhold", str(run.config), "--withhold", str(run.metadata)]
    command += ["--archive", str(run.root / "withheld.tar")]
    runner = CliRunner()
    for option in ("--allow-stream-output", "--allow-unchecked", "--allow-guessable-seed"):
        refused = runner.invoke(app, command)
        assert refused.exit_code == 1
        assert option in refused.output
        command.append(option)
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
