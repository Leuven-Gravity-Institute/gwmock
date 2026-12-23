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
The seeds themselves can be chosen however the production team decides.

## The procedure

### 1. Generate the data without a record inside the files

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

### 2. Put the files to publish in a directory of their own

Copy the data files, and only them, into a release directory. Keep the
configurations, the metadata directory and anything else that describes the run
outside it.

### 3. Seal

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

Sealing refuses a release that would give the answers away by mistake, and
writes nothing when it does:

| Refused                                                                                                                                                                                   | Override                  |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| gwmock metadata records, private files, saved generator state (`*_state_*.npy`), truth and output indexes, checkpoints, lock files or the resource-usage summary in the release directory | `--allow-bookkeeping`     |
| a gwmock configuration in the release directory, whatever its name                                                                                                                        | `--allow-bookkeeping`     |
| a text file in the release directory over 16 MiB, too large to check for a configuration                                                                                                  | `--allow-large-text`      |
| an HDF5 file in the release directory that carries its run's record                                                                                                                       | `--allow-embedded-record` |
| a withheld path that overlaps the release directory, or an archive written inside it                                                                                                      | --                        |
| an empty release directory or nothing to withhold                                                                                                                                         | --                        |
| a symbolic link in the release directory or among the withheld files                                                                                                                      | --                        |
| an HDF5 file in the release directory that cannot be read to check for a run record                                                                                                       | `--allow-embedded-record` |
| a file name holding a newline or a backslash, which a checksum file cannot list                                                                                                           | --                        |
| an archive name already taken in the release directory (a file, a directory or `SHA256SUMS`)                                                                                              | --                        |
| withheld names `gwmock unseal` could not extract: anything named or under `SALT`, a name holding a backslash, a file named like a withheld directory                                      | --                        |

Private details files (`*.private.*`: the author, the host name and absolute
paths) found among the withheld files are left out of the archive, since it is
published at the reveal; pass `--include-private` to pack them. The shareable
metadata records need none of them.

Two things no check can catch: a file the producer named freely (a population
file such as `bbh_population.csv`, or separate signal-only frames) placed in the
release directory, and a value typed into a data file by hand. Look at the
release directory before publishing it.

### 4. Publish

Publish the release directory, `SHA256SUMS` included. Keep `withheld.tar` back.
Participants can check the data at once; `--ignore-missing` skips the archive
they do not have yet:

```bash
(cd release/ && sha256sum --check --ignore-missing SHA256SUMS)
```

### 5. Reveal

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

### 6. Check the data against the revealed records

The revealed metadata records hold the SHA-256 of every data file the run wrote,
so the data can be checked against the run that produced them. The records name
the files where the run wrote them; each data file given on the command line is
checked against the record of the same name:

```bash
gwmock validate release/*.hdf5 --metadata-paths revealed/metadata
```

See [Validating Output Files](validate.md).
