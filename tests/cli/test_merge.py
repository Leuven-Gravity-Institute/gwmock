"""``gwmock merge``: combining per-detector frame files into one, and vouching for the inputs.

The command had no test at all. What it promises is worth pinning: it refuses to merge files it
cannot verify against their metadata, it refuses to add series that do not describe the same
stretch of time, the sum it writes is the sum of its inputs, and the merged file appears whole or
not at all.
"""

from __future__ import annotations

import getpass
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

try:
    from gwpy.timeseries import TimeSeries
except ModuleNotFoundError as exc:  # Python 3.15: GWpy does not install yet; its tests are skipped
    if exc.name != "gwpy":
        raise
    TimeSeries = None

from gwmock.cli.merge import merge_command
from gwmock.cli.utils.hash import compute_file_hash
from gwmock.strain_schema import (
    STRAIN_SCHEMA_VERSION,
    read_run_metadata,
    read_strain_schema,
    require_strain_schema,
)

pytestmark = pytest.mark.unit

CHANNEL = "STRAIN"
START = 1000000000
RATE = 16


def _frame(path: Path, values, *, start: float = START, rate: float = RATE) -> Path:
    """Write one frame file holding *values* on ``CHANNEL``."""
    series = TimeSeries(np.asarray(values, dtype=float), sample_rate=rate, t0=start, channel=CHANNEL, name=CHANNEL)
    series.write(path)
    return path


def _metadata_for(path: Path, metadata_path: Path, *, digest: str | None = None) -> Path:
    """Write the metadata file the command validates *path* against."""
    hashes = {} if digest == "" else {path.name: digest or compute_file_hash(path)}
    metadata_path.write_text(yaml.safe_dump({"file_hashes": hashes}))
    return metadata_path


@pytest.fixture
def two_frames(tmp_path: Path):
    first = _frame(tmp_path / "a.gwf", np.ones(RATE))
    second = _frame(tmp_path / "b.gwf", 2 * np.ones(RATE))
    return first, second


class TestTheInputsAreVouchedFor:
    @pytest.mark.requires_gwpy
    def test_merging_without_metadata_is_refused(self, tmp_path: Path, two_frames) -> None:
        """The default is to refuse: a merged frame with no provenance is what ``--force`` is for."""
        with pytest.raises(ValueError, match="Metadata files must be provided unless --force is used"):
            merge_command(list(two_frames), output=str(tmp_path / "merged.gwf"))

    @pytest.mark.requires_gwpy
    def test_a_metadata_file_per_frame_or_one_for_all_is_required(self, tmp_path: Path, two_frames) -> None:
        first, _ = two_frames
        record = str(_metadata_for(first, tmp_path / "a.yaml"))
        with pytest.raises(ValueError, match="number of metadata files must match"):
            merge_command(list(two_frames), output=str(tmp_path / "merged.gwf"), metadata=[record] * 3)

    @pytest.mark.requires_gwpy
    def test_one_record_may_vouch_for_every_file(self, tmp_path: Path, two_frames) -> None:
        """A run writes one record for signal and noise together; it should not be given twice."""
        record = tmp_path / "run.yaml"
        record.write_text(yaml.safe_dump({"file_hashes": {path.name: compute_file_hash(path) for path in two_frames}}))
        output = tmp_path / "merged.gwf"

        merge_command(list(two_frames), output=str(output), metadata=[str(record)])

        np.testing.assert_allclose(TimeSeries.read(output, CHANNEL).value, 3 * np.ones(RATE), rtol=0.0, atol=0.0)

    @pytest.mark.requires_gwpy
    def test_one_record_must_still_hold_every_files_hash(self, tmp_path: Path, two_frames) -> None:
        first, _ = two_frames
        with pytest.raises(ValueError, match=r"No hash found in metadata for file b\.gwf"):
            merge_command(
                list(two_frames),
                output=str(tmp_path / "merged.gwf"),
                metadata=[str(_metadata_for(first, tmp_path / "a.yaml"))],
            )

    @pytest.mark.requires_gwpy
    def test_a_frame_absent_from_its_metadata_is_refused(self, tmp_path: Path, two_frames) -> None:
        first, second = two_frames
        metadata = [
            str(_metadata_for(first, tmp_path / "a.yaml", digest="")),
            str(_metadata_for(second, tmp_path / "b.yaml")),
        ]
        with pytest.raises(ValueError, match=r"No hash found in metadata for file a\.gwf"):
            merge_command(list(two_frames), output=str(tmp_path / "merged.gwf"), metadata=metadata)

    @pytest.mark.requires_gwpy
    def test_a_frame_that_does_not_match_its_recorded_hash_is_refused(self, tmp_path: Path, two_frames) -> None:
        """The point of the check: a file edited or regenerated since the run that recorded it must
        not be merged as if it were the original."""
        first, second = two_frames
        metadata = [
            str(_metadata_for(first, tmp_path / "a.yaml", digest="sha256:" + "0" * 64)),
            str(_metadata_for(second, tmp_path / "b.yaml")),
        ]
        with pytest.raises(ValueError, match=r"Hash mismatch for file a\.gwf"):
            merge_command(list(two_frames), output=str(tmp_path / "merged.gwf"), metadata=metadata)

    @pytest.mark.requires_gwpy
    def test_nothing_is_written_when_a_frame_fails_verification(self, tmp_path: Path, two_frames) -> None:
        first, second = two_frames
        output = tmp_path / "merged.gwf"
        metadata = [
            str(_metadata_for(first, tmp_path / "a.yaml", digest="sha256:" + "0" * 64)),
            str(_metadata_for(second, tmp_path / "b.yaml")),
        ]
        with pytest.raises(ValueError, match="Hash mismatch"):
            merge_command(list(two_frames), output=str(output), metadata=metadata)
        assert not output.exists()

    @pytest.mark.requires_gwpy
    def test_force_merges_without_any_metadata(self, tmp_path: Path, two_frames) -> None:
        output = tmp_path / "merged.gwf"
        merge_command(list(two_frames), output=str(output), force=True)
        assert output.exists()

    @pytest.mark.requires_gwpy
    def test_force_skips_the_hash_check_it_would_otherwise_fail(self, tmp_path: Path, two_frames) -> None:
        """``--force`` is documented as bypassing the metadata requirement, so a wrong hash must not
        stop it either -- otherwise the flag cannot rescue a run whose metadata was lost."""
        first, second = two_frames
        metadata = [
            str(_metadata_for(first, tmp_path / "a.yaml", digest="sha256:" + "0" * 64)),
            str(_metadata_for(second, tmp_path / "b.yaml")),
        ]
        output = tmp_path / "merged.gwf"
        merge_command(list(two_frames), output=str(output), metadata=metadata, force=True)
        assert output.exists()


class TestTheSeriesMustLineUp:
    @pytest.mark.requires_gwpy
    def test_a_different_start_time_is_refused(self, tmp_path: Path) -> None:
        """Injecting a series that starts elsewhere would silently pad or shift the data."""
        first = _frame(tmp_path / "a.gwf", np.ones(RATE))
        second = _frame(tmp_path / "b.gwf", np.ones(RATE), start=START + 8)
        with pytest.raises(ValueError, match="Start time mismatch"):
            merge_command([first, second], output=str(tmp_path / "merged.gwf"), force=True)

    @pytest.mark.requires_gwpy
    def test_a_different_duration_is_refused(self, tmp_path: Path) -> None:
        first = _frame(tmp_path / "a.gwf", np.ones(RATE))
        second = _frame(tmp_path / "b.gwf", np.ones(RATE // 2))
        with pytest.raises(ValueError, match="Duration mismatch"):
            merge_command([first, second], output=str(tmp_path / "merged.gwf"), force=True)

    @pytest.mark.requires_gwpy
    def test_a_different_sampling_frequency_is_refused(self, tmp_path: Path) -> None:
        first = _frame(tmp_path / "a.gwf", np.ones(RATE))
        second = _frame(tmp_path / "b.gwf", np.ones(2 * RATE), rate=2 * RATE)
        with pytest.raises(ValueError, match="Sampling frequency mismatch"):
            merge_command([first, second], output=str(tmp_path / "merged.gwf"), force=True)

    @pytest.mark.requires_gwpy
    def test_the_first_file_sets_what_the_others_are_checked_against(self, tmp_path: Path) -> None:
        """Three files, and it is the third that disagrees: the loop has to keep comparing against
        the first rather than against its predecessor."""
        first = _frame(tmp_path / "a.gwf", np.ones(RATE))
        second = _frame(tmp_path / "b.gwf", np.ones(RATE))
        third = _frame(tmp_path / "c.gwf", np.ones(RATE), start=START + 8)
        with pytest.raises(ValueError, match="Start time mismatch"):
            merge_command([first, second, third], output=str(tmp_path / "merged.gwf"), force=True)


class TestWhatComesOut:
    @pytest.mark.requires_gwpy
    def test_the_merged_series_is_the_sum_of_the_inputs(self, tmp_path: Path, two_frames) -> None:
        output = tmp_path / "merged.gwf"
        merge_command(list(two_frames), output=str(output), force=True)
        merged = TimeSeries.read(output, CHANNEL)
        assert np.allclose(merged.value, 3.0, atol=0.0)

    @pytest.mark.requires_gwpy
    def test_three_files_are_all_added(self, tmp_path: Path) -> None:
        files = [
            _frame(tmp_path / "a.gwf", np.ones(RATE)),
            _frame(tmp_path / "b.gwf", 2 * np.ones(RATE)),
            _frame(tmp_path / "c.gwf", 4 * np.ones(RATE)),
        ]
        output = tmp_path / "merged.gwf"
        merge_command(files, output=str(output), force=True)
        assert np.allclose(TimeSeries.read(output, CHANNEL).value, 7.0, atol=0.0)

    @pytest.mark.requires_gwpy
    def test_a_single_file_is_copied_through_unchanged(self, tmp_path: Path) -> None:
        first = _frame(tmp_path / "a.gwf", np.arange(RATE))
        output = tmp_path / "merged.gwf"
        merge_command([first], output=str(output), force=True)
        assert np.allclose(TimeSeries.read(output, CHANNEL).value, np.arange(RATE), atol=0.0)

    @pytest.mark.requires_gwpy
    def test_the_time_axis_is_preserved(self, tmp_path: Path, two_frames) -> None:
        output = tmp_path / "merged.gwf"
        merge_command(list(two_frames), output=str(output), force=True)
        merged = TimeSeries.read(output, CHANNEL)
        assert merged.epoch.value == START
        assert merged.sample_rate.value == RATE

    @pytest.mark.requires_gwpy
    def test_the_output_channel_can_be_renamed(self, tmp_path: Path, two_frames) -> None:
        """A merged network stream is not the single-detector channel it came from."""
        output = tmp_path / "merged.gwf"
        merge_command(list(two_frames), output=str(output), output_channel="NETWORK_STRAIN", force=True)
        assert TimeSeries.read(output, "NETWORK_STRAIN") is not None

    @pytest.mark.requires_gwpy
    def test_the_channel_is_left_alone_by_default(self, tmp_path: Path, two_frames) -> None:
        output = tmp_path / "merged.gwf"
        merge_command(list(two_frames), output=str(output), force=True)
        assert TimeSeries.read(output, CHANNEL) is not None

    @pytest.mark.requires_gwpy
    def test_no_temporary_file_is_left_behind(self, tmp_path: Path, two_frames) -> None:
        """Written to ``merged.tmp.gwf`` and renamed, so a crash mid-write cannot leave a file that
        looks like a finished merge."""
        output = tmp_path / "merged.gwf"
        merge_command(list(two_frames), output=str(output), force=True)
        assert not (tmp_path / "merged.tmp.gwf").exists()
        assert sorted(p.name for p in tmp_path.glob("merged*")) == ["merged.gwf"]

    @pytest.mark.requires_gwpy
    def test_the_named_channel_is_the_one_that_is_read(self, tmp_path: Path) -> None:
        """Two channels in one file: the merge must take the one it was asked for."""
        path = tmp_path / "a.gwf"
        wanted = TimeSeries(np.ones(RATE), sample_rate=RATE, t0=START, channel="WANTED", name="WANTED")
        other = TimeSeries(9 * np.ones(RATE), sample_rate=RATE, t0=START, channel="OTHER", name="OTHER")
        from gwpy.timeseries import TimeSeriesDict

        TimeSeriesDict({"WANTED": wanted, "OTHER": other}).write(path)

        output = tmp_path / "merged.gwf"
        merge_command([path], channel="WANTED", output=str(output), force=True)
        assert np.allclose(TimeSeries.read(output, "WANTED").value, 1.0, atol=0.0)


class TestTheStrainSchemaIsDeclared:
    """A merged file is the artifact gwmock most often hands to another pipeline, so it says what it is.

    The declaration rides in the file itself rather than only in the metadata sidecar, because a merge
    can be forced past metadata entirely and the merged frame then travels alone.
    """

    @staticmethod
    def _hdf5(path: Path, values) -> Path:
        series = TimeSeries(np.asarray(values, dtype=float), sample_rate=RATE, t0=START, channel=CHANNEL, name=CHANNEL)
        series.write(path)
        return path

    @pytest.mark.requires_gwpy
    def test_an_hdf5_merge_declares_the_schema(self, tmp_path: Path) -> None:
        inputs = [self._hdf5(tmp_path / "a.hdf5", np.ones(RATE)), self._hdf5(tmp_path / "b.hdf5", 2 * np.ones(RATE))]
        output = tmp_path / "merged.hdf5"

        merge_command(inputs, output=str(output), force=True)

        assert require_strain_schema(output).version == STRAIN_SCHEMA_VERSION

    @pytest.mark.requires_gwpy
    def test_the_merged_file_is_still_readable(self, tmp_path: Path) -> None:
        """Declaring the schema must not cost the consumer the standard reader."""
        inputs = [self._hdf5(tmp_path / "a.hdf5", np.ones(RATE)), self._hdf5(tmp_path / "b.hdf5", 2 * np.ones(RATE))]
        output = tmp_path / "merged.hdf5"

        merge_command(inputs, output=str(output), force=True)

        assert np.allclose(TimeSeries.read(output, CHANNEL).value, 3.0, atol=0.0)

    @pytest.mark.requires_gwpy
    def test_the_declaration_is_in_place_before_the_file_appears(self, tmp_path: Path) -> None:
        """Stamped on the temporary file, so the merged path never exists in an undeclared state -- the
        same reason the samples are written to a temporary file and renamed."""
        inputs = [self._hdf5(tmp_path / "a.hdf5", np.ones(RATE))]
        output = tmp_path / "merged.hdf5"

        merge_command(inputs, output=str(output), force=True)

        assert not (tmp_path / "merged.tmp.hdf5").exists()
        assert require_strain_schema(output) is not None

    @pytest.mark.requires_gwpy
    def test_a_gwf_merge_is_written_without_one(self, tmp_path: Path, two_frames) -> None:
        """A frame has no attribute space for the declaration, so the merge must simply not attempt it."""
        output = tmp_path / "merged.gwf"

        merge_command(list(two_frames), output=str(output), force=True)

        assert output.exists()
        assert read_strain_schema(output) is None


class TestTheMergedMetadata:
    @staticmethod
    def _merge_with_metadata(tmp_path: Path, frames) -> Path:
        metadata = [str(_metadata_for(path, tmp_path / f"{path.stem}.yaml")) for path in frames]
        output = tmp_path / "merged.gwf"
        merge_command(list(frames), output=str(output), metadata=metadata)
        return output

    @pytest.mark.requires_gwpy
    def test_a_metadata_file_is_written_beside_the_merged_frame(self, tmp_path: Path, two_frames) -> None:
        self._merge_with_metadata(tmp_path, two_frames)
        assert (tmp_path / "merged.metadata.yaml").exists()

    @pytest.mark.requires_gwpy
    def test_it_records_every_source_file(self, tmp_path: Path, two_frames) -> None:
        self._merge_with_metadata(tmp_path, two_frames)
        record = yaml.safe_load((tmp_path / "merged.metadata.yaml").read_text())
        assert record["type"] == "merged"
        assert sorted(Path(name).name for name in record["source_files"]) == ["a.gwf", "b.gwf"]

    @pytest.mark.requires_gwpy
    def test_it_records_the_hash_of_what_it_wrote(self, tmp_path: Path, two_frames) -> None:
        """The merged file's own digest, so the next consumer can verify it the way this command
        verified its inputs."""
        output = self._merge_with_metadata(tmp_path, two_frames)
        record = yaml.safe_load((tmp_path / "merged.metadata.yaml").read_text())
        # Shareable by default: the output outside the current directory is named by its file name,
        # which is also what the next merge looks the hash up by.
        assert record["output_files"] == [output.name]
        assert record["file_hashes"][output.name] == compute_file_hash(output)

    @pytest.mark.requires_gwpy
    def test_a_combined_record_keeps_the_output_as_given(self, tmp_path: Path, two_frames) -> None:
        """With the split turned off the merged record is the layout it always was."""
        metadata = [str(_metadata_for(path, tmp_path / f"{path.stem}.yaml")) for path in two_frames]
        output = tmp_path / "merged.gwf"
        merge_command(list(two_frames), output=str(output), metadata=metadata, split_metadata=False)
        record = yaml.safe_load((tmp_path / "merged.metadata.yaml").read_text())
        assert record["output_files"] == [str(output)]
        assert record["file_hashes"][str(output)] == compute_file_hash(output)
        assert record["author"] == getpass.getuser()
        assert not (tmp_path / "merged.private.yaml").exists()

    @pytest.mark.requires_gwpy
    def test_it_records_the_merging_hosts_processor_and_keeps_its_name_private(
        self, tmp_path: Path, two_frames, monkeypatch
    ) -> None:
        """The processor model is needed to reproduce a merge bit for bit; the host name names a machine."""
        from gwmock.cli.utils.environment import cpu_model

        monkeypatch.setattr("socket.gethostname", lambda: "merge-host-canary")
        self._merge_with_metadata(tmp_path, two_frames)
        record_text = (tmp_path / "merged.metadata.yaml").read_text()
        record = yaml.safe_load(record_text)
        private = yaml.safe_load((tmp_path / "merged.private.yaml").read_text())

        assert "cpu_model" in record["host"]
        assert record["host"]["cpu_model"] == cpu_model()
        assert "merge-host-canary" not in record_text
        assert private["hostname"] == "merge-host-canary"
        assert private["values"]["/host"]["hostname"] == "merge-host-canary"

    @pytest.mark.requires_gwpy
    def test_a_combined_record_carries_the_merging_host_whole(self, tmp_path: Path, two_frames, monkeypatch) -> None:
        from gwmock.cli.utils.environment import cpu_model

        monkeypatch.setattr("socket.gethostname", lambda: "merge-host-canary")
        metadata = [str(_metadata_for(path, tmp_path / f"{path.stem}.yaml")) for path in two_frames]
        merge_command(list(two_frames), output=str(tmp_path / "merged.gwf"), metadata=metadata, split_metadata=False)
        record = yaml.safe_load((tmp_path / "merged.metadata.yaml").read_text())

        assert record["host"]["hostname"] == "merge-host-canary"
        assert record["host"]["cpu_model"] == cpu_model()

    @pytest.mark.requires_gwpy
    def test_a_source_records_processor_model_stays_in_the_shareable_record(self, tmp_path: Path, two_frames) -> None:
        """The generating machine's model is what reproducing a source file needs, merge or not."""
        metadata = []
        for path in two_frames:
            record_path = tmp_path / f"{path.stem}.yaml"
            record_path.write_text(
                yaml.safe_dump(
                    {
                        "file_hashes": {path.name: compute_file_hash(path)},
                        "host": {"cpu": "x86_64", "cpu_model": "Some CPU 9000", "hostname": "source-host-canary"},
                    }
                )
            )
            metadata.append(str(record_path))
        merge_command(list(two_frames), output=str(tmp_path / "merged.gwf"), metadata=metadata)
        record_text = (tmp_path / "merged.metadata.yaml").read_text()
        record = yaml.safe_load(record_text)

        for source in record["source_files"].values():
            assert source["host"]["cpu_model"] == "Some CPU 9000"
        assert "source-host-canary" not in record_text

    @pytest.mark.requires_gwpy
    def test_the_author_defaults_to_the_user_running_it(self, tmp_path: Path, two_frames) -> None:
        self._merge_with_metadata(tmp_path, two_frames)
        record = yaml.safe_load((tmp_path / "merged.metadata.yaml").read_text())
        private = yaml.safe_load((tmp_path / "merged.private.yaml").read_text())
        assert "author" not in record, "the shareable record names no one"
        assert private["author"] == getpass.getuser()

    @pytest.mark.requires_gwpy
    def test_a_given_author_and_email_are_recorded(self, tmp_path: Path, two_frames) -> None:
        metadata = [str(_metadata_for(path, tmp_path / f"{path.stem}.yaml")) for path in two_frames]
        output = tmp_path / "merged.gwf"
        merge_command(
            list(two_frames),
            output=str(output),
            metadata=metadata,
            author="A Person",
            email="person@example.invalid",
        )
        record = yaml.safe_load((tmp_path / "merged.metadata.yaml").read_text())
        private = yaml.safe_load((tmp_path / "merged.private.yaml").read_text())
        assert "author" not in record
        assert "email" not in record
        assert private["author"] == "A Person"
        assert private["email"] == "person@example.invalid"

    @pytest.mark.requires_gwpy
    def test_it_records_when_and_with_what_versions(self, tmp_path: Path, two_frames) -> None:
        self._merge_with_metadata(tmp_path, two_frames)
        record = yaml.safe_load((tmp_path / "merged.metadata.yaml").read_text())
        assert record["timestamp"].endswith("+00:00"), "the timestamp has to carry its time zone"
        assert record["versions"], "the dependency versions are what make the merge reproducible"

    @pytest.mark.requires_gwpy
    def test_no_metadata_file_is_written_for_a_forced_merge(self, tmp_path: Path, two_frames) -> None:
        merge_command(list(two_frames), output=str(tmp_path / "merged.gwf"), force=True)
        assert not (tmp_path / "merged.metadata.yaml").exists()

    @pytest.mark.requires_gwpy
    def test_no_temporary_metadata_file_is_left_behind(self, tmp_path: Path, two_frames) -> None:
        self._merge_with_metadata(tmp_path, two_frames)
        assert not (tmp_path / "merged.metadata.tmp").exists()


class TestTheRecordInsideTheMergedFile:
    """A merge is the artifact gwmock hands on, so it carries the record -- minus the answer key.

    The sources' metadata files are copied into the merged record whole, and a run's sidecar always
    records its injection parameters whatever it embedded in its own outputs. So a merge that wrote
    the assembled record into the file would re-publish, in one file, exactly what every run in the
    merge had withheld from its own. It goes through the same withholding, with the same default.
    """

    CANARY_MASS = 41.2468

    @staticmethod
    def _hdf5(path: Path, values) -> Path:
        series = TimeSeries(np.asarray(values, dtype=float), sample_rate=RATE, t0=START, channel=CHANNEL, name=CHANNEL)
        series.write(path)
        return path

    @classmethod
    def _source_metadata(cls, source: Path, metadata_path: Path) -> Path:
        """Write a source record shaped like a run's: hashes to verify, and injections to protect."""
        metadata_path.write_text(
            yaml.safe_dump(
                {
                    "file_hashes": {source.name: compute_file_hash(source)},
                    "signal": {
                        "injections": [{"event_id": 0, "parameters": {"detector_frame_mass_1": cls.CANARY_MASS}}],
                    },
                }
            )
        )
        return metadata_path

    def _merge(self, tmp_path: Path, **kwargs) -> Path:
        sources = [self._hdf5(tmp_path / "a.hdf5", np.ones(RATE)), self._hdf5(tmp_path / "b.hdf5", 2 * np.ones(RATE))]
        metadata = [str(self._source_metadata(path, tmp_path / f"{path.stem}.yaml")) for path in sources]
        output = tmp_path / "merged.hdf5"
        merge_command(sources, output=str(output), metadata=metadata, **kwargs)
        return output

    @pytest.mark.requires_gwpy
    def test_the_merged_file_carries_the_merged_record(self, tmp_path: Path) -> None:
        output = self._merge(tmp_path)

        embedded = read_run_metadata(output)

        assert embedded is not None
        assert embedded["type"] == "merged"
        assert sorted(Path(name).name for name in embedded["source_files"]) == ["a.hdf5", "b.hdf5"]

    @pytest.mark.requires_gwpy
    def test_a_source_run_that_embeds_no_record_keeps_it_out_of_later_merges(self, tmp_path: Path) -> None:
        """One such source is enough, also through an earlier merge."""
        record = tmp_path / "blind.yaml"
        blind = self._hdf5(tmp_path / "blind.hdf5", np.ones(RATE))
        content = yaml.safe_load(self._source_metadata(blind, record).read_text())
        content["config"] = {"globals": {"metadata": {"embed": False}}}
        record.write_text(yaml.safe_dump(content))
        other = self._hdf5(tmp_path / "other.hdf5", np.ones(RATE))
        files, records = [blind, other], [str(record), str(self._source_metadata(other, tmp_path / "other.yaml"))]
        first = tmp_path / "first.hdf5"
        merge_command(files, output=str(first), metadata=records)
        second = tmp_path / "second.hdf5"
        merge_command(
            [first, other], output=str(second), metadata=[str(first.with_suffix(".metadata.yaml")), records[1]]
        )
        asked = tmp_path / "asked.hdf5"
        merge_command(files, output=str(asked), metadata=records, embed_metadata=True)

        assert [read_run_metadata(path) is not None for path in (first, second, asked)] == [False, False, True]

    @pytest.mark.requires_gwpy
    def test_it_withholds_the_injection_parameters_by_default(self, tmp_path: Path) -> None:
        output = self._merge(tmp_path)

        embedded = read_run_metadata(output)

        assert embedded is not None, "nothing was embedded, so this assertion proves nothing"
        assert str(self.CANARY_MASS) not in json.dumps(embedded)

    @pytest.mark.requires_gwpy
    def test_it_keeps_them_when_the_merge_asks_for_them(self, tmp_path: Path) -> None:
        output = self._merge(tmp_path, include_injection_parameters=True)

        embedded = read_run_metadata(output)

        assert embedded is not None
        source = embedded["source_files"]["a.hdf5"]
        assert source["signal"]["injections"][0]["parameters"]["detector_frame_mass_1"] == self.CANARY_MASS

    @pytest.mark.requires_gwpy
    def test_the_sidecar_keeps_them_either_way(self, tmp_path: Path) -> None:
        """The producer's copy is untouched: only what goes inside the released file is trimmed."""
        self._merge(tmp_path)

        record = yaml.safe_load((tmp_path / "merged.metadata.yaml").read_text())

        source = record["source_files"]["a.hdf5"]
        assert source["signal"]["injections"][0]["parameters"]["detector_frame_mass_1"] == self.CANARY_MASS

    @pytest.mark.requires_gwpy
    def test_the_recorded_hash_is_of_the_file_that_carries_the_record(self, tmp_path: Path) -> None:
        """Embedding changes the container bytes, so it happens before the digest is taken."""
        output = self._merge(tmp_path)

        record = yaml.safe_load((tmp_path / "merged.metadata.yaml").read_text())

        assert record["file_hashes"][output.name] == compute_file_hash(output)

    @pytest.mark.requires_gwpy
    def test_no_record_is_embedded_when_asked_not_to(self, tmp_path: Path) -> None:
        """``--no-embed-metadata``: the merged file carries no record; the record is still written beside it."""
        output = self._merge(tmp_path, embed_metadata=False)

        assert read_run_metadata(output) is None
        record = yaml.safe_load((tmp_path / "merged.metadata.yaml").read_text())
        assert record["file_hashes"][output.name] == compute_file_hash(output)

    @pytest.mark.requires_gwpy
    def test_a_forced_merge_embeds_nothing(self, tmp_path: Path) -> None:
        """With no source metadata there is no record to carry, and none is invented."""
        sources = [self._hdf5(tmp_path / "a.hdf5", np.ones(RATE))]
        output = tmp_path / "merged.hdf5"

        merge_command(sources, output=str(output), force=True)

        assert read_run_metadata(output) is None


class TestMergingAWholeSegment:
    """With no files named, a run's record is enough to merge every detector's signal and noise.

    A run that writes signal and noise together records all of its files, and their channels, in one
    record. Merging them used to take one call per detector, with that record passed once per file.
    """

    DETECTORS = ("H1", "L1")

    @staticmethod
    def _write(path: Path, channel: str, values) -> None:
        from gwmock_data import TimeSeries as ChannelSeries
        from gwmock_signal import DetectorStrainStack

        path.parent.mkdir(parents=True, exist_ok=True)
        DetectorStrainStack.from_mapping(
            [channel], {channel: ChannelSeries(np.asarray(values, dtype=float), t0=START, sample_rate=RATE)}
        ).write(path, format="hdf5")

    def _run(self, working_directory: Path) -> tuple[Path, dict[str, np.ndarray]]:
        """Write a run's signal and noise files and its record; return the record and the sums."""
        rng = np.random.default_rng(1)
        outputs, hashes, expected = [], {}, {}
        for detector in self.DETECTORS:
            channel = f"{detector}:STRAIN"
            parts = {kind: rng.normal(size=RATE) * 1e-21 for kind in ("signal", "noise")}
            for kind, values in parts.items():
                relative = f"output/{kind}/{detector}_STRAIN_{kind.upper()}-{START}-1.hdf5"
                self._write(working_directory / relative, channel, values)
                hashes[Path(relative).name] = compute_file_hash(working_directory / relative)
                outputs.append({"kind": kind, "path": relative, "channels": [channel], "t0": START, "duration": 1})
            expected[detector] = parts["signal"] + parts["noise"]
        record = working_directory / "metadata" / "orchestration-0.metadata.json"
        record.parent.mkdir(parents=True)
        record.write_text(
            json.dumps(
                {
                    "config": {"globals": {"working-directory": str(working_directory)}},
                    "outputs": outputs,
                    "file_hashes": hashes,
                }
            )
        )
        return record, expected

    @pytest.mark.requires_gwpy
    def test_every_detector_is_merged_from_the_record_alone(self, tmp_path: Path) -> None:
        record, expected = self._run(tmp_path / "run")
        output_dir = tmp_path / "merged"

        merge_command(None, metadata=[str(record)], output_dir=output_dir)

        for detector, total in expected.items():
            merged = output_dir / f"{detector}_STRAIN-{START}-1.hdf5"
            assert merged.is_file(), sorted(path.name for path in output_dir.iterdir())
            data = TimeSeries.read(merged, path=f"{detector}:STRAIN")
            np.testing.assert_allclose(data.value, total, rtol=0.0, atol=0.0)
            assert (output_dir / f"{detector}_STRAIN-{START}-1.metadata.yaml").is_file()

    @pytest.mark.requires_gwpy
    def test_a_tampered_file_is_still_refused(self, tmp_path: Path) -> None:
        record, _ = self._run(tmp_path / "run")
        self._write(tmp_path / "run" / f"output/noise/L1_STRAIN_NOISE-{START}-1.hdf5", "L1:STRAIN", np.zeros(RATE))

        with pytest.raises(ValueError, match="Hash mismatch"):
            merge_command(None, metadata=[str(record)], output_dir=tmp_path / "merged")

    def test_a_single_output_name_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="one file per channel"):
            merge_command(None, metadata=["record.json"], output="merged.hdf5", output_dir=tmp_path)

    def test_neither_files_nor_a_record_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Give the files to merge"):
            merge_command(None, output_dir=tmp_path)

    def test_a_record_with_nothing_to_merge_is_refused(self, tmp_path: Path) -> None:
        record = tmp_path / "noise-only.json"
        record.write_text(
            json.dumps(
                {
                    "outputs": [
                        {"kind": "noise", "path": "n.hdf5", "channels": ["H1:STRAIN"], "t0": START, "duration": 1}
                    ]
                }
            )
        )
        with pytest.raises(ValueError, match="nothing to merge"):
            merge_command(None, metadata=[str(record)], output_dir=tmp_path / "merged")


class TestAChannelWithNothingToMergeWith:
    """A detector written to one file only must not silently drop out of a whole-segment merge."""

    @staticmethod
    def _with_a_signal_only_detector(working_directory: Path) -> Path:
        record_path, _ = TestMergingAWholeSegment()._run(working_directory)
        record = json.loads(record_path.read_text())
        relative = f"output/signal/V1_STRAIN_SIGNAL-{START}-1.hdf5"
        TestMergingAWholeSegment._write(working_directory / relative, "V1:STRAIN", np.ones(RATE))
        record["outputs"].append(
            {"kind": "signal", "path": relative, "channels": ["V1:STRAIN"], "t0": START, "duration": 1}
        )
        record["file_hashes"][Path(relative).name] = compute_file_hash(working_directory / relative)
        record_path.write_text(json.dumps(record))
        return record_path

    @pytest.mark.requires_gwpy
    def test_it_is_refused_before_anything_is_written(self, tmp_path: Path) -> None:
        record = self._with_a_signal_only_detector(tmp_path / "run")
        output_dir = tmp_path / "merged"

        with pytest.raises(ValueError, match=r"V1:STRAIN \(only in output/signal/V1_STRAIN_SIGNAL"):
            merge_command(None, metadata=[str(record)], output_dir=output_dir)
        assert not output_dir.exists() or list(output_dir.iterdir()) == []

    @pytest.mark.requires_gwpy
    def test_skipping_it_merges_the_rest_and_names_it(self, tmp_path: Path, caplog) -> None:
        record = self._with_a_signal_only_detector(tmp_path / "run")
        output_dir = tmp_path / "merged"

        with caplog.at_level("WARNING", logger="gwmock"):
            merge_command(None, metadata=[str(record)], output_dir=output_dir, skip_unmatched=True)

        assert (output_dir / f"H1_STRAIN-{START}-1.hdf5").is_file()
        assert (output_dir / f"L1_STRAIN-{START}-1.hdf5").is_file()
        assert not (output_dir / f"V1_STRAIN-{START}-1.hdf5").exists()
        assert "V1:STRAIN" in caplog.text


class TestCopiedChannels:
    """``--copy-channel`` carries a channel, such as a state vector, into the merged file unchanged.

    The summed channel is what it would be without it; the copied channel keeps its values, type and
    rate; and a copied channel must come from exactly one named file and cover the merged span.
    """

    STATE = "STATE_VECTOR"

    @classmethod
    def _state(cls, path: Path, *, start: float = START, seconds: int = 1) -> Path:
        values = np.arange(16 * seconds, dtype=np.uint32) % 4
        TimeSeries(values, sample_rate=16, t0=start, channel=cls.STATE, name=cls.STATE).write(path)
        return path

    @pytest.mark.requires_gwpy
    @pytest.mark.parametrize("suffix", [".gwf", ".hdf5"])
    def test_the_copied_channel_rides_along_unchanged(self, tmp_path: Path, suffix: str) -> None:
        signal = _frame(tmp_path / f"signal{suffix}", np.ones(RATE))
        noise = _frame(tmp_path / f"noise{suffix}", 2 * np.ones(RATE))
        state = self._state(tmp_path / f"state{suffix}")
        output = tmp_path / f"merged{suffix}"

        merge_command([signal, noise, state], output=str(output), force=True, copy_channel=[self.STATE])

        np.testing.assert_array_equal(TimeSeries.read(str(output), CHANNEL).value, 3 * np.ones(RATE))
        copied = TimeSeries.read(str(output), self.STATE)
        source = TimeSeries.read(str(state), self.STATE)
        assert copied.dtype == np.uint32
        assert copied.sample_rate == source.sample_rate
        assert copied.t0 == source.t0
        np.testing.assert_array_equal(copied.value, source.value)

    @pytest.mark.requires_gwpy
    def test_a_copied_channel_no_file_holds_is_refused(self, tmp_path: Path, two_frames) -> None:
        with pytest.raises(ValueError, match="held by none of them"):
            merge_command(list(two_frames), output=str(tmp_path / "m.gwf"), force=True, copy_channel=[self.STATE])

    @pytest.mark.requires_gwpy
    def test_a_copied_channel_two_files_hold_is_refused(self, tmp_path: Path, two_frames) -> None:
        states = [self._state(tmp_path / "s1.gwf"), self._state(tmp_path / "s2.gwf")]
        with pytest.raises(ValueError, match="exactly one named file"):
            merge_command([*two_frames, *states], output=str(tmp_path / "m.gwf"), force=True, copy_channel=[self.STATE])

    @pytest.mark.requires_gwpy
    def test_a_file_with_neither_channel_is_refused(self, tmp_path: Path, two_frames) -> None:
        stray = TimeSeries(np.zeros(RATE), sample_rate=RATE, t0=START, channel="OTHER", name="OTHER")
        stray.write(tmp_path / "stray.gwf")
        state = self._state(tmp_path / "state.gwf")
        with pytest.raises(ValueError, match="hold neither"):
            merge_command(
                [*two_frames, state, tmp_path / "stray.gwf"],
                output=str(tmp_path / "m.gwf"),
                force=True,
                copy_channel=[self.STATE],
            )

    @pytest.mark.requires_gwpy
    def test_copying_the_merged_channel_is_refused(self, tmp_path: Path, two_frames) -> None:
        with pytest.raises(ValueError, match="is the channel being merged"):
            merge_command(list(two_frames), output=str(tmp_path / "m.gwf"), force=True, copy_channel=[CHANNEL])

    @pytest.mark.requires_gwpy
    def test_only_a_state_file_is_refused(self, tmp_path: Path) -> None:
        state = self._state(tmp_path / "state.gwf")
        with pytest.raises(ValueError, match="No named file holds"):
            merge_command([state], output=str(tmp_path / "m.gwf"), force=True, copy_channel=[self.STATE])

    @pytest.mark.requires_gwpy
    @pytest.mark.parametrize(("start", "seconds"), [(START + 1, 1), (START, 2)])
    def test_a_copied_channel_over_another_span_is_refused(
        self, tmp_path: Path, two_frames, start: float, seconds: int
    ) -> None:
        state = self._state(tmp_path / "state.gwf", start=start, seconds=seconds)
        output = tmp_path / "m.gwf"
        with pytest.raises(ValueError, match="not the merged channel's"):
            merge_command([*two_frames, state], output=str(output), force=True, copy_channel=[self.STATE])
        assert not output.exists()

    def test_a_whole_segment_merge_takes_no_copied_channel(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="name the files to merge"):
            merge_command(None, output_dir=tmp_path, metadata=["run.json"], copy_channel=[self.STATE])

    @pytest.mark.requires_gwpy
    def test_an_output_channel_named_like_a_copied_channel_is_refused(self, tmp_path: Path, two_frames) -> None:
        """Otherwise the copied channel would replace the merged one under the shared name."""
        state = self._state(tmp_path / "state.gwf")
        output = tmp_path / "m.gwf"
        with pytest.raises(ValueError, match="is also a --copy-channel"):
            merge_command(
                [*two_frames, state],
                output=str(output),
                force=True,
                output_channel=self.STATE,
                copy_channel=[self.STATE],
            )
        assert not output.exists()

    @pytest.mark.requires_gwpy
    @pytest.mark.parametrize("suffix", [".gwf", ".hdf5"])
    def test_a_state_vector_at_its_own_rate_rides_along(self, tmp_path: Path, suffix: str) -> None:
        """The real case: strain at kHz, state vector at 16 Hz, in one file."""
        strain_rate = 4096
        signal = _frame(tmp_path / f"signal{suffix}", np.ones(strain_rate), rate=strain_rate)
        noise = _frame(tmp_path / f"noise{suffix}", 2 * np.ones(strain_rate), rate=strain_rate)
        state = self._state(tmp_path / f"state{suffix}")
        output = tmp_path / f"merged{suffix}"

        merge_command([signal, noise, state], output=str(output), force=True, copy_channel=[self.STATE])

        merged = TimeSeries.read(str(output), CHANNEL)
        assert merged.sample_rate.value == strain_rate
        np.testing.assert_array_equal(merged.value, 3 * np.ones(strain_rate))
        copied = TimeSeries.read(str(output), self.STATE)
        assert copied.sample_rate.value == 16
        assert copied.dtype == np.uint32
        np.testing.assert_array_equal(copied.value, TimeSeries.read(str(state), self.STATE).value)
