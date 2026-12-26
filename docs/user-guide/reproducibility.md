# Reproducibility

`gwmock` writes one versioned JSON provenance record per generated batch as
`*.metadata.json`. By default that record is the **shareable** one -- no user
name, no host name, no absolute path -- and the details it leaves out are kept
in a private file beside it; see
[Shareable and private metadata](metadata.md#shareable-and-private-metadata).

## Schema

Each record is validated at write time and uses schema version `1.13.0`.
Consumers must reject unknown major versions.

```json
{
    "schema_version": "1.13.0",
    "gwmock_version": "x.y.z",
    "subpackage_versions": {
        "gwmock_signal": "x.y.z",
        "gwmock_noise": "x.y.z",
        "gwmock_pop": "x.y.z"
    },
    "config": {},
    "resolved_config": {},
    "replayable": true,
    "config_sha256": "...",
    "seed": 42,
    "segment_seeds": [123456789, 987654321],
    "population": {
        "backend": "module:Class",
        "source_type": "bbh",
        "n_events": 128,
        "events_sha256": "sha256:...",
        "parameter_names": [],
        "metadata": {},
        "part": null
    },
    "signal": {
        "backend": "module:Class",
        "waveform_model": "IMRPhenomXPHM",
        "detector_network": ["ET1_SARD", "ET2_SARD", "ET3_SARD"],
        "injections": [
            {
                "event_id": 0,
                "parameters": { "mass_1": 30.0, "coa_time": 1577491218.5 }
            }
        ],
        "metadata": {}
    },
    "noise": {
        "backend": "module:Class",
        "psd": "ET_10_full_cryo_psd",
        "glitch_injections": [
            {
                "event_id": "ET1_SARD-0-3",
                "detector": "ET1_SARD",
                "model_index": 0,
                "kind": "deepextractor",
                "glitch_class": "Koi_Fish",
                "gps_start_time": 1577491261.5,
                "gps_peak_time": 1577491262.47,
                "duration_seconds": 2.0,
                "n_samples": 8192,
                "segment_index": 10,
                "sample_index": 1638,
                "target_snr": 8.0,
                "realized_snr": 8.0,
                "amplitude": 1.0
            }
        ],
        "metadata": {}
    },
    "outputs": [
        {
            "kind": "signal",
            "path": "output/signal/E-ET1_SARD_STRAIN_BBH-1577491218-1024.hdf5",
            "channels": ["ET1_SARD:STRAIN"],
            "t0": 1577491218,
            "duration": 1024,
            "sha256": "..."
        }
    ],
    "host": {
        "platform": "Linux-x86_64",
        "os": "Linux",
        "architecture": "x86_64",
        "python": "3.12.x",
        "cpu": "x86_64",
        "cpu_model": "AMD EPYC 7763 64-Core Processor",
        "git_sha": "..."
    },
    "private_metadata": {
        "file": "orchestration-0.private.json",
        "sha256": "..."
    },
    "environment": {
        "python": "3.12.5",
        "python_implementation": "CPython",
        "packages": { "numpy": "2.0.0", "gwmock": "x.y.z", "...": "..." }
    }
}
```

`config` stores the input configuration snapshot for that run (template
variables expanded). `resolved_config` stores the same config with every
runtime-resolved external value folded in — for example a `DeepExtractorGlitch`
whose dataset was downloaded at the repository default is recorded here pinned
to the concrete Hugging Face commit it actually used. It is `null` when nothing
needed resolving (a purely parametric run). **Replay prefers `resolved_config`
over `config`**, so a run that did not explicitly pin its external inputs still
reproduces the exact resources it used.

`replayable` is `true` unless a declared external-mutable input could not be
pinned to an immutable version (e.g. an offline dataset with no local cache); a
`false` run is not bit-for-bit reproducible from its metadata, and replaying it
emits a warning.

`segment_seeds` stores the deterministic per-segment seeds that `gwmock` derives
locally. Adapter-backed noise now consumes one shared
`gwmock_noise.open_stream(...)` iterator per run, so the top-level `seed` is
recorded once and noise continuation no longer appears as one derived seed per
batch. The subpackage `metadata` objects are preserved as JSON objects without
gwmock rewriting their internal structure; in the shareable record, the absolute
paths among their values are made relative like every other path.

`signal.injections` records the source parameters of the signals attributed to
that batch's frame(s), in injection order. Each entry is
`{"event_id": <index in the population>, "parameters": {...}}`. A signal is
listed against **every frame its samples reach**, so a long inspiral crossing a
segment boundary appears in each frame it spans, and a continuous wave appears
in all of them. This changed in schema 1.5.0: a signal used to be listed only
under the frame it was generated for, which for a 48 s inspiral across 32 s
segments meant one frame out of three -- and not the one holding the merger. The
frame a signal is _generated_ for is the one its waveform **starts** in (schema
1.4.0; before that, the one its `coa_time` fell in). `event_id` is the event's
index in the population as ordered for the run (by `coa_time` under the default
ordering), so it is stable for a fixed configuration. Stationary/SGWB segments
have no discrete events and record an empty list.

`signal.gap_excluded_injections` and `signal.gap_discarded_injections` record
what a run's segment gaps cost the injected signals — respectively, catalogue
events lying wholly inside a gap and so written to no frame at all, and the
content a gap swallowed from a signal that crosses it. Both are empty for a
contiguous run, and both are withheld from an embedded copy alongside
`signal.injections`, because they carry the same source parameters.
`simulator_metadata.orchestration.segment_layout` records the layout each
batch's epoch comes from, including the run's span and its analysed livetime,
which differ once gaps exist. All three arrived in schema 1.7.0; a record
written by an older gwmock lacks them, which is not the same fact as a
contiguous run. See
[Gapped segments](generating-data.md#gapped-segments-discontiguous-data).

`host` describes a kind of machine rather than a machine: the operating system,
the architecture, the Python version, the git SHA of the gwmock that ran and the
processor model (`null` when the platform does not report one), all read on the
machine that wrote the record. The processor model is there for bit-for-bit
reproduction: two processor models of one architecture can differ in the last
bit of some samples. Its `platform` is reduced to `<os>-<architecture>`; the
full string, which names the exact kernel build, is in the private details file,
with the host name. A record written with the split turned off
(`globals.metadata.split: false`) carries the full `platform`, the processor
model `cpu_model` and the host name `hostname`, and no `os` or `architecture`.
Schema 1.9.0 added `cpu_model` and `hostname` to the record a run or a merge
writes, and a `host` block, for the machine that merged, to a merged record; an
older record has neither, and only `schema_version` says why.

Schema 1.10.0 added `simulator_metadata.orchestration.duty_cycle`: the model,
seed, interferometers, span and state-vector rate of the run's duty cycle, and
whether the run wrote NaN in the strain where it does not observe (see
[Duty cycle](configuration.md#duty-cycle)), or `null` for a run without one. A
run with a duty cycle also adds `observing` to each injection with a merger time
and to each glitch, and records two more output kinds: `duty-cycle`, a frame's
state-vector file, and `duty-cycle-segments`, the run's segment files, recorded
by the batch that wrote them. An older record has no `duty_cycle` key, which is
not the same fact as a run without a duty cycle.

Schema 1.11.0 added `population.part`, `null` for a run that is not split. For
[one part of a split signal stream](cluster.md#split-a-signal-stream-into-parts)
it gives the part's `index` and `count`, how many events it generates
(`n_events`), the frame this record describes (`segment`, counted in the whole
run), the first frame the part writes, whether this is its `last`, and
`population_sha256`, a digest of the whole population that is the same in every
part, and `file_name`, the output name as configured.

Schema 1.12.0 added `population.events_sha256`, a digest of the run's event
list. It is equal for two streams that inject the same events, such as one
source in two networks. An older record has no such key.

Schema 1.13.0 added `population.part.split_sha256`, a digest of which events
each part generates. It is the same in every part, and `gwmock merge` refuses
parts whose digests differ. An older record has no such key.

`private_metadata` names the private details file written beside the record and
the SHA-256 of its bytes. It is absent from a record written with the split
turned off. Schema 1.8.0 introduced the split: a 1.8.0 record has no `author` or
`email`, and its paths -- `config.globals.working-directory` reads `.` -- are
relative to the run's working directory, or reduced to a file name for a path
outside it.

`environment` is a full freeze of the environment that produced the run — the
Python version and the version of every installed distribution (direct and
transitive) — recorded so the run can be reproduced against exactly those
dependencies. It is `null` for records written before this field existed.

Unless the run sets `globals.metadata.embed: false`, a copy of the record is
written into each HDF5 output as well, at the file root, so a data file that
reaches a consumer without its sidecar still describes the run. The copy is of
the shareable record -- never of the private details -- with three omissions:
the file hashes (a file cannot carry its own digest), `pre_batch_state` (stored
as separate `.npy` files an embedded copy could not point at), and the injection
truth -- `signal.injections`, `noise.glitch_injections`,
`signal.gap_excluded_injections` and `signal.gap_discarded_injections` -- unless
the run set `orchestration.include-injection-parameters: true`. The sidecar
described above always keeps all three. With the switch off, the outputs carry
no record and the sidecar is the only one.

Where it is embedded, that copy carries a timestamp, the host and the
environment freeze, so **two identical runs no longer write byte-identical HDF5
files** even though they hold identical samples. What "reproducible" is measured
against here is the _content_ hash — the decoded samples plus their timing,
recorded as `content_sha256` and checked by `gwmock validate` separately from
the byte hash — which the embedded record does not affect. GWF output has never
been byte-reproducible, for the same kind of reason: a frame records its write
time.

For the config shape that feeds this record, see
[Orchestration](orchestration.md) and [Protocol Contracts](protocols.md).

## Exact-dependency reproduction (`--isolate`)

By default, reproducing from metadata runs in your current environment and warns
if the recorded package versions differ. For bit-for-bit reproduction against
the exact dependencies of the original run, add `--isolate`:

```bash
gwmock simulate metadata/ --isolate
```

This reads the recorded `environment` freeze, builds a cached, isolated
[uv](https://docs.astral.sh/uv/) virtualenv pinned to those versions (matching
the recorded Python `major.minor`), and re-runs the reproduction inside it. If
the current environment already matches, it runs in place; if no environment was
recorded (older metadata), it warns and runs in place.

Requirements and limits:

- `uv` must be installed, and the recorded package versions must be resolvable
  from your package index — a run made with editable/dev installs (versions not
  published to an index) cannot be recreated this way and will fail loudly
  rather than run in the wrong environment.
- Environments are cached under `~/.cache/gwmock/reproduction-envs` (override
  with `GWMOCK_ENV_CACHE`) and keyed by the version set, so repeated
  reproductions of the same run skip reinstalling.
- **Earth-orientation data has a shelf life, and it is not pinned by a package
  version.** Anything using sidereal time — every projection — depends on the
  IERS table Astropy loads. Pinning `astropy-iers-data` recreates the table
  _bundled_ with that release, but Astropy's `iers.conf.auto_download` is `True`
  by default and its `auto_max_age` is 30 days: once the pinned release is older
  than that, Astropy fetches the current table from the IERS server instead, and
  no recorded package version captures which one it got. A run reproduced within
  a month of its dependencies' release matches; reproduced a year later, the
  sidereal time can differ.

    To pin it properly, set `iers.conf.auto_download = False` before simulating,
    so the packaged table is used regardless of age — at the cost of using
    Earth-orientation data as old as the pinned release. Measured scale: one
    weekly table release moved a strain peak by 1.6e-06 relative.

- **The solar-system ephemeris is pinned by its content.** The projection's
  solar-system delays (`effects.roemer-delay`, `einstein-delay`,
  `shapiro-delay`) read LALPulsar's DE405 Earth and Sun tables, downloaded once
  into gwmock-signal's cache (`GWMOCK_SIGNAL_CACHE_DIR` moves it). gwmock-signal
  checks each default table, looked up by its standard name, against its
  recorded SHA-256, so a reproduction uses the same tables or stops; on a
  machine without network access, copy them into the cache first. A table given
  by a path with a directory (for instance a continuous wave's `earth_ephemeris`
  or `sun_ephemeris`) is used as it is, without that check: keep and verify such
  a table yourself. See
  [Choosing the projection effects](configuration.md#choosing-the-projection-effects).

- **Dates past the tables are extrapolated, and the `gwmock` command does not
  warn about it.** For a date beyond the leap-second table, or beyond the
  measured Earth-orientation data — the examples' 2030 epoch is both — Astropy
  and ERFA extrapolate and warn on every conversion: ERFA's `dubious year` and
  Astropy's `Tried to get polar motions for times after IERS data is valid`. A
  run would print them a dozen times or more, and for simulated data at a future
  date there is no measured value to use instead, so the command line filters
  exactly these two messages. Every other Astropy or ERFA warning is still
  shown, and code calling gwmock from Python sees them all.

## Finding which frame contains a signal

Alongside the per-file `index.yaml`, a run writes `signal_index.yaml` mapping
each signal's `event_id` to the frame file(s) that contain it. The entry records
one contribution per batch, because a signal reaching several segments is
written by several batches; `find-signal` flattens them, and reports `metadata`
as a **list** of batch metadata files on both lookup paths. An index written
before schema 1.5.0 is still read. Use `gwmock find-signal` to resolve a signal
to its frame:

```bash
# By id (fast path via signal_index.yaml)
gwmock find-signal --metadata-dir metadata/ --id 42

# By parameter filters (scans the recorded injections); combine with AND
gwmock find-signal --metadata-dir metadata/ --param mass_1>=30 --param coa_time<1577491300

# Machine-readable
gwmock find-signal --metadata-dir metadata/ --id 42 --json
```

Filters accept `==`, `!=`, `>`, `<`, `>=`, `<=`; numeric values are compared
numerically. The command exits non-zero when no signal matches.

## Finding which frame contains a glitch

Injected glitches get the same treatment as signals. Each batch's metadata
records `noise.glitch_injections`, one row per glitch the batch injected, and a
run writes `glitch_index.yaml` mapping each glitch's `event_id` — such as
`H1-0-3`, being the detector, the model's position in the configured list, and
the event's ordinal — to the noise frame for the batch where it **starts**. That
is not the same as every frame holding its samples: a glitch crossing a segment
boundary is indexed once, against the frame it begins in, and `duration_seconds`
on its catalogue row is what tells you how far it spills into the next one.

```bash
# By id (fast path via glitch_index.yaml)
gwmock find-glitch --metadata-dir metadata/ --id H1-0-3

# By catalogue column; combine with AND
gwmock find-glitch --metadata-dir metadata/ --param glitch_class==Koi_Fish --param realized_snr>=8

# Machine-readable
gwmock find-glitch --metadata-dir metadata/ --id H1-0-3 --json
```

A glitch row is flat, so a `--param` filter names a catalogue column directly:
`detector`, `kind`, `glitch_class`, `target_snr`, `realized_snr`, `amplitude`,
`gps_start_time`, `gps_peak_time`, `duration_seconds`, `n_samples`.

**`gps_start_time` is where the waveform starts, not where it peaks.** The
producer's Poisson process draws the time of the waveform's first sample, so for
a 2 s glitch reconstruction the visible transient sits about a second later;
`gps_peak_time` is that instant. A window cut around the wrong one of the two
misses the glitch. The row's own schema says which is which, under
`noise.metadata.glitch_catalogue`.

Unlike a signal, a glitch is recorded against the batch it _starts_ in and no
other, so its `metadata` list holds one file even when its samples run into the
next frame — `duration_seconds` is what says how far. Counting rows across a run
therefore gives the number of glitches injected.

The rows are injection truth, so they are withheld from any metadata embedded
**inside** a data file exactly as the signal parameters are: which transients a
released file holds is as much an answer to a blind challenge as the parameters
of the signals in it. Set `include-injection-parameters: true` for a run whose
data is not blind. The sidecar metadata always carries them.

A run whose installed `gwmock-noise` predates the truth catalogue records no
rows and no `glitch_catalogue` description; an absent description beside an
empty row list is how that is told apart from a run that injected no glitches.

## Rebuilding the signal and glitch indexes

`signal_index.yaml` and `glitch_index.yaml` are caches. The `*.metadata.json`
files are the source of truth — they record every injection and every frame the
batch wrote — so either index can always be derived again from them:

```bash
gwmock reindex --metadata-dir metadata/
```

One command rebuilds both, and neither index is replaced until the sources of
both have been checked — a metadata file that one index can read and the other
cannot stops the command with both files untouched rather than half way through.
A write that fails part-way, such as a full disk, cannot be made atomic across
two files; it is reported naming the index that was replaced, so it is clear
which half of the pair is current. Re-running after fixing the cause is safe: a
rebuild is idempotent.

Reach for it when an id fast path disagrees with the frames: `find-signal --id`
or `find-glitch --id` reports nothing (or too little) for an event whose samples
are in the data, or a run refuses to write the index because it "is not the one
last committed". Both are symptoms of a lost or hand-edited index, and neither
needs the simulation rerunning. A directory whose runs injected no glitches
rebuilds to an empty glitch index; a directory holding no batch metadata files
at all is refused, because that means the wrong path.

Updates to the index are serialised by an exclusive lock on a sidecar file, so
concurrent runs sharing one metadata directory on one host do not overwrite each
other. Two cases fall outside that and are what this command is for:

- **A filesystem without working advisory locks.** Where `flock` is unavailable
  or rejected, gwmock warns once and writes unsynchronised — the behaviour that
  loses one writer's entries.
- **Writers on different hosts.** Taking the lock revalidates the sidecar, not
  the index, so a client with a cached view can hold the lock and still read a
  stale index. gwmock refuses that write rather than letting it discard entries,
  which keeps the index correct at the cost of stopping the run.

On **Windows**, renaming the new index into place is refused while another
process holds `signal_index.yaml` open — and a reader is enough, so a
`gwmock find-signal` lookup running alongside a simulation is the ordinary way
to meet it. gwmock retries the rename on a bounded backoff, a few tenths of a
second in total, which covers a lookup that opens and closes the file. A
consumer that keeps the index open for longer than that is not waited out: the
update fails, saying so, with the previous index and its recorded digest
untouched and nothing to repair — close the consumer and run the batch again.

A **local POSIX filesystem** permits the rename while readers hold the
destination open, so a lookup running alongside a simulation never reaches the
retry there. Two POSIX cases do reach it: a metadata directory on a CIFS/SMB
mount, where the server's sharing semantics travel to the client, and a rename
refused for an ordinary reason such as the directory's permissions — which is
now reported after the bounded backoff has been spent rather than immediately.

Rebuilding takes the same lock a running batch does and re-records the digest
beside the index, so a directory that was refusing writes accepts them again
afterwards — there is no need to delete the sidecar by hand.

Two things it will not do. It refuses a directory holding no `*.metadata.json`
files, rather than replacing a good index with an empty one on a mistyped path;
and it refuses if any batch metadata file cannot be used — unreadable, not valid
JSON, or valid JSON that is not a batch metadata record — rather than writing an
index that silently omits that batch's events. On a shared filesystem, stop
writers on other hosts before rebuilding: the rebuild indexes the metadata files
it can list, and a client may not yet be listing a file another host has just
written.

## Reproducing a run

For deterministic reproduction, pin `gwmock`, `gwmock-signal`, `gwmock-noise`,
and `gwmock-pop` to the same versions used originally, then rerun the same
config file. The seed is stored in the config itself:

```bash
gwmock simulate config.yaml
```

In batch reproduction workflows, pass the generated `*.metadata.json` files
directly to `gwmock simulate`. Each metadata file carries the exact config
snapshot and per-segment seeds needed to reproduce that batch independently.
Because replay reads `resolved_config`, any downloaded dataset (e.g. a
DeepExtractor glitch dataset) is refetched at the exact version the original run
used, even if the config never pinned it and the upstream dataset has since
moved:

```bash
# Reproduce specific batches from their metadata files
gwmock simulate metadata/orchestration-0.metadata.json metadata/orchestration-1.metadata.json

# Or reproduce everything from a metadata directory
gwmock simulate metadata/
```

Replay reads the shareable record, and uses its private details when they are
beside it. On the machine that wrote the run the private file is there, its
SHA-256 matches the one the record names, and replay uses the original absolute
paths -- the same behaviour as a record written with the split turned off.
Anywhere else -- a data set received without its private files -- the shareable
record is replayed as it stands: the working directory reads `.`, so the replay
writes under the directory it is started in, and an input that lay outside the
original working directory (a population file, a PSD file) is expected there by
its file name. Run the replay from a directory holding those inputs, or edit the
paths in the record's `config`.
