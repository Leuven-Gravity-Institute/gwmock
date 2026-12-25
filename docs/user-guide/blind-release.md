# Releasing Blind Data

A blind mock data challenge publishes its data files and withholds everything
that says what is in them until the truths are revealed: the configurations, the
metadata records, the saved random-number state and the truth indexes.
Participants still need a way to check, after the reveal, that what they are
given is what the producer had when the data were released.

`gwmock seal` gives them one. It packs every withheld file into a single tar
archive and writes a `SHA256SUMS` file listing the SHA-256 of every published
data file and of that archive. The producer publishes the data with `SHA256SUMS`
and keeps the archive back. At the reveal the archive is published too, and
anyone can check it with `sha256sum -c` and open it with `gwmock unseal`.

## Why the archive carries a salt

Publishing a plain SHA-256 of each withheld file would leak more than it
protects. The withheld files follow from the configuration and its seeds, and
most of a configuration is usually described publicly. Whoever can guess a seed
(a small integer, a date, a run number) can rebuild a configuration, a metadata
record or a saved generator state, hash it, and compare the result with the
published digest: a match confirms the guess, and the seed regenerates the
injections.

The first member of every sealed archive is a file named `SALT` holding 256
random bits, drawn afresh by each `gwmock seal` call. The published digest is of
the whole archive, salt included, so rebuilding every withheld file exactly
still does not reproduce it, and the salt is only published with the archive.
The salt protects the digest only. The seeds need to be unguessable themselves:
see the next section.

## The procedure

### 1. Draw the master seed at random

Every injection follows from the seeds, and the software and the catalogues are
public. Someone who measures one loud merger can redraw the events for every
seed they can think of and keep the seed that has a merger at that time. Trying
one seed takes about 20 microseconds: a date or a small number falls at once,
and all 32-bit seeds in about a day on one core.

Draw 128 random bits, and keep them private until the reveal:

```bash
python -c "import secrets; print(secrets.randbits(128))"
```

Use the result as the master seed, `seed` at the top level of a configuration
with `sources` and `networks` (see [Configuration](configuration.md)), and leave
the components' own seeds out, so that they are derived from it. Without a
master seed, draw each seed with the command below. It gives a number of exactly
63 bits, the most every backend takes. Changing a seed later means generating
the data again.

```bash
python -c "import secrets; print(2**62 + secrets.randbits(62))"
```

### 2. Generate the data without a record inside the files

An HDF5 output normally carries its run's metadata record, which holds the
configuration and the seeds. Turn that off for a blind release:

```yaml
globals:
    metadata:
        embed: false
```

`gwmock merge` then writes no record into the merged file either, unless it is
given `--embed-metadata`. GWF frames never carry a record. See
[Metadata Files](metadata.md).

### 3. Put the files to publish in a directory of their own

Copy the data files, and only them, into a release directory. Keep the
configurations, the metadata directory and anything else that describes the run
outside it.

### 4. Seal

```bash
gwmock seal release/ \
  --withhold config.yaml \
  --withhold metadata/ \
  --archive withheld.tar
```

This writes `withheld.tar` (readable by its owner only) and
`release/SHA256SUMS`. A directory given to `--withhold` keeps its name and
layout inside the archive (`metadata/...`). Members carry no user or group name
and no modification time.

Sealing looks for files that would give the answers away by mistake, and writes
nothing when it finds one. It goes by what a file holds as well as by its name,
and [cannot recognise everything](#what-the-checks-miss). Withhold the metadata
records of every stream and of the merged files: the stream outputs are
recognised by the digests in them, also under other file and channel names. A
file of more than four channels, as many as a stream's file has, is refused
unless the record of its merge is withheld.

| Refused in the release directory                                                                                                                                                                                | Override                  |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| a file that describes the run: a configuration, a metadata record, a run log, a truth or output index, saved generator state, a private file, a checkpoint, a lock file, the resource-usage summary             | `--allow-bookkeeping`     |
| a file with the same bytes as a withheld one, or an archive written by `gwmock seal`                                                                                                                            | `--allow-bookkeeping`     |
| one stream's own output, or a merge without noise or without signal, by the digests in the withheld records                                                                                                     | `--allow-stream-output`   |
| a file whose contents cannot be checked: a data file that cannot be read, compressed or archived (gzip, zip, tar and others), or binary in a format other than HDF5, GWF, NumPy `.npy`, FITS, PNG, JPEG and PDF | `--allow-unchecked`       |
| a text file over 16 MiB, too large to check for a configuration                                                                                                                                                 | `--allow-large-text`      |
| an HDF5 file that carries its run's record, or cannot be read to check for one                                                                                                                                  | `--allow-embedded-record` |

Some layouts are refused whatever the options:

- nothing to publish, or nothing to withhold;
- a withheld path that overlaps the release directory, or an archive written
  inside it;
- a symbolic link in the release directory or among the withheld files;
- a file name holding a newline or a backslash, which a checksum file cannot
  list;
- an archive name already taken in the release directory (a file, a directory or
  `SHA256SUMS`);
- withheld names `gwmock unseal` could not extract: anything named or under
  `SALT`, a name holding a backslash, a file named like a withheld directory.

A withheld seed that can be found by trying is refused too, unless
`--allow-guessable-seed` is given: a master seed of fewer than 64 bits, or any
other seed of fewer than 56. That is every number in a withheld configuration or
metadata record that is under a key ending in `seed` or `seeds`.

Two kinds of seed can be shorter:

- The seeds that gwmock derives from these to draw data need 48 bits: nobody
  chose them, and one in 128 comes out shorter than 56. If one has fewer than
  48, which happens to one in 32,768, draw another master seed. The check covers
  every stream of a withheld configuration, also one you did not run. It needs
  the configuration that the seeds are derived from, so withhold that with the
  records.
- The derived seed of a single segment, under a key ending in `segment_seed` or
  `segment_seeds` in any spelling, needs 32 bits, as it tells nothing about any
  other segment.

Private details files (`*.private.*`: the author, the host name and absolute
paths) found among the withheld files are left out of the archive, since it is
published at the reveal; pass `--include-private` to pack them. The shareable
metadata records need none of them.

#### What the checks miss

Look at the release directory before publishing it. The checks do not catch:

- a population or a list of events in a format of its own, such as
  `bbh_population.csv`, or an array or HDF5 file with such values;
- a stream's output whose samples were changed: rescaled, resampled, cut, or put
  with other data; and any stream's output whose record is not withheld, or does
  not list the channels when those were renamed;
- a merge that leaves out one source but has noise and signal;
- a description of the run that is not JSON or YAML as a whole, such as a
  configuration quoted in a text page, or one so cut down that nothing of a
  configuration, a record or a truth index is left;
- log lines that name neither gwmock nor `simulate.py`, `merge.py` or a gwmock
  module with a name of several words, such as `time_series.py`. Another
  program's log that names one of these is refused, and needs
  `--allow-bookkeeping`;
- anything put into an image, a PDF, a FITS file or a data file: of these, only
  the record gwmock itself writes into an HDF5 file is looked for.

### 5. Publish

Publish the release directory, `SHA256SUMS` included. Keep `withheld.tar` back.
Participants can check the data at once; `--ignore-missing` skips the archive
they do not have yet:

```bash
(cd release/ && sha256sum --check --ignore-missing SHA256SUMS)
```

### 6. Reveal

Publish `withheld.tar` beside the data, under the same name. Anyone can then
check every file, the archive included:

```bash
(cd release/ && sha256sum --check SHA256SUMS)
```

and open the archive:

```bash
gwmock unseal release/withheld.tar --sums release/SHA256SUMS --output revealed/
```

`gwmock unseal` checks the archive's SHA-256 against `SHA256SUMS` before
extracting anything, refuses an archive whose first member is not a 256-bit
salt, and refuses any member that is not a regular file or a directory, or whose
name is absolute or climbs out of the output directory with `..`. It extracts
only into a new or empty directory.

### 7. Check the data against the revealed records

The revealed metadata records hold the SHA-256 of every data file the run wrote,
so the data can be checked against the run that produced them. The records name
the files where the run wrote them; each data file given on the command line is
checked against the record of the same name:

```bash
gwmock validate release/*.hdf5 --metadata-paths revealed/metadata
```

See [Validating Output Files](validate.md).

## Random offsets hide where nothing was added

Adding a signal to the noise changes the last bits of a sample even where the
signal is far too weak to see. Where every signal and glitch is exactly zero,
the noise keeps the pattern of last bits that its generator gave it, and the
published strain alone would show when the last signal ends.

A merge of a configuration's networks, by `gwmock run` or
`gwmock merge --config`, therefore adds a random offset to every sample of a
network with noise. The offset is at most $5 \times 10^{-14}$ of the strain's
rms in that frame. It is drawn from the noise's seed, so merging again gives the
same strain; without the seed it cannot be removed. The record of the merge
gives its size as `relative_offset`.

A merge of files named on the command line adds the files and nothing else. Do
not publish its result as blind data.

## What sealing cannot hide

Sealing keeps the answers out of the published files. The data themselves can
still say more than a search of the analysis band would:

- **Public catalogues.** When a population is drawn from a published catalogue,
  a well measured event singles out the few rows it can be, and with a row come
  all its parameters. Say publicly which catalogue is used only if that is
  acceptable, or draw the events from a distribution.
- **The same events in two networks.** Networks that consume one source receive
  the same events. If the data of both are published, an event found in one is
  known in the other. Give each network's source a name of its own to have
  different events.
- **A band without noise.** Noise is generated between its cutoffs only. Outside
  them the faint tails of signals and glitches are the loudest thing in the
  data, and a filter there shows the times of weak events. Set
  `fill_below_cutoff: true` in the noise's `arguments`: the noise then reaches
  down to 0 Hz. A configuration with a `seal` section is refused if neither
  `true` nor `false` is given. Leave `high_frequency_cutoff` out, so that the
  noise reaches the Nyquist frequency; nothing checks this.
