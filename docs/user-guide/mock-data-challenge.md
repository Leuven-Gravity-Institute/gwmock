# Generating a Mock Data Challenge

This guide takes a mock data challenge (MDC) from one configuration file to
finished strain frames, using a cluster. It follows the bundled example
[`mdc/et_triangle_and_2l`](https://github.com/Leuven-Gravity-Institute/gwmock/tree/main/examples/mdc/et_triangle_and_2l):
one month of data for the Einstein Telescope, for a 10 km triangle and for two
15 km L-shaped detectors.

| Step                                                           | Command                            |
| -------------------------------------------------------------- | ---------------------------------- |
| [1. Prepare the configuration](#1-prepare-the-configuration)   | `gwmock config --get`              |
| [2. Check it on a short span](#2-check-it-on-a-short-span)     | `gwmock simulate`                  |
| [3. Describe the jobs](#3-describe-the-jobs)                   | edit the `batch` section           |
| [4. Choose the number of parts](#4-choose-the-number-of-parts) | `gwmock simulate --part`           |
| [5. Submit](#5-submit)                                         | `gwmock batch --submit`            |
| [6. Merge the parts](#6-merge-the-parts)                       | `gwmock merge --parts`             |
| [7. Validate](#7-validate)                                     | `gwmock validate`                  |
| [8. Combine the streams](#8-combine-the-streams)               | `gwmock merge`                     |
| [9. Release](#9-release)                                       | `gwmock seal`, `gwmock repository` |

Run every command from one working directory, on a file system that all the jobs
can reach.

## 1. Prepare the configuration

Install gwmock with the extras the example uses, in an environment of its own,
and copy the example. Name the Python version: `uv` may otherwise pick 3.15, for
which h5py has no ready-made package yet, and the installation fails with
`libhdf5.so: cannot open shared object file`.

```bash
uv venv --python 3.13 ~/venvs/gwmock
source ~/venvs/gwmock/bin/activate
uv pip install "gwmock[gwpy,jax,deepextractor]"
gwmock config --get mdc/et_triangle_and_2l --output mdc.yaml
```

The file declares twelve
[streams](configuration.md#several-streams-in-one-file), six for each detector
design:

| Stream                         | Content                            |
| ------------------------------ | ---------------------------------- |
| `triangle-noise`, `2l-noise`   | Gaussian noise                     |
| `triangle-glitch`, `2l-glitch` | Glitches                           |
| `triangle-bns`, `2l-bns`       | Binary neutron stars               |
| `triangle-bbh`, `2l-bbh`       | Binary black holes                 |
| `triangle-nsbh`, `2l-nsbh`     | Neutron star + black hole binaries |
| `triangle-burst`, `2l-burst`   | Sine-Gaussian bursts               |

The parts of the file you are most likely to change:

- **Span and sampling.** `sampling-frequency`, `duration` (the length of a
  frame), `total-duration` and `start-time`, under the shared `globals`. The
  populations have a span of their own, `start_time` and `end_time`: keep it
  equal to the span of the data. In the example these are written once, at the
  markers `&start` and `&end`.
- **Detectors and sensitivity.** `detectors` in every stream, and `psd_file` in
  the noise and glitch streams.
- **Sources.** The `catalogues` of each population, named by Zenodo DOI, file
  and SHA-256. gwmock downloads and checks them, so there are no population
  files to prepare. See the
  [gwmock-pop documentation](https://leuven-gravity-institute.github.io/gwmock-pop/user_guide/published_populations/#in-a-gwmock-configuration).
- **Signals.** `waveform-model`, `minimum-frequency` and `effects`. A lower
  `minimum-frequency` makes the signals longer and the run more expensive.
- **Seeds.** The seeds in the example are public, so anyone can work out its
  sources. For a challenge whose answer must stay unknown, choose your own and
  keep them private. The binary streams must share one seed, one span and one
  list of catalogues, because each keeps its own classes from the same draw.

## 2. Check it on a short span

Check that the whole file is valid. This generates nothing:

```bash
gwmock simulate mdc.yaml --dry-run
```

Then generate two frames. Copy `mdc.yaml` to `short.yaml` and change:

- `total-duration` to `4096`
- the value at `&end` to `1419728914`, the start time plus 4096 s
- the `arguments` of the binary populations: add `rate_multiplier: 0.05`, so
  that there are only a few sources
- `minimum-frequency` to `20` in the binary streams, so that their signals are
  short

```bash
mkdir short && cd short
gwmock simulate ../short.yaml --stream triangle-noise --stream triangle-bbh
```

The first run downloads what a stream needs: the source catalogues for the
binary streams, and a 2.3 GB glitch dataset for the glitch streams. The files
are kept in a cache in your home directory. **Run one binary stream and one
glitch stream here before you submit**, so that the jobs find the files there.
Compute nodes often have no network access.

## 3. Describe the jobs

Add a `batch` section at the top level of `mdc.yaml`, above `streams`. It
applies to every stream:

=== "Slurm"

    ```yaml
    batch: &batch
        scheduler: slurm
        job-name: mdc
        resources:
            cpus-per-task: 1
            mem: 16GB
        submit:
            account: my_account
            time: '72:00:00' # keep the quotes: YAML reads 72:00:00 as a number
        extra_lines:
            - source ~/venvs/gwmock/bin/activate
    ```

=== "HTCondor"

    ```yaml
    batch: &batch
        scheduler: htcondor
        job-name: mdc
        resources:
            request_cpus: 1
            request_memory: 16GB
            request_disk: 4GB
        extra_lines:
            - source ~/venvs/gwmock/bin/activate
    ```

This gives one job per stream. The binary streams hold most of the work, and one
job is too slow for them. Split each of the six into parts, which run as a job
array:

```yaml
streams:
    triangle-bns:
        batch:
            <<: *batch
            chunks:
                enabled: true
                n-chunks: 400
        # globals and orchestration as before
```

A stream's own `batch` section replaces the shared one, so `<<: *batch` copies
the shared settings into it. The parts share the stream's _events_: part 3 of
400 generates the third block of consecutive events, over all the frames they
reach.

Noise, glitch and burst streams each run as one job. Noise and glitches cannot
be split, because the noise continues from one frame to the next. See
[Split a signal stream into parts](cluster.md#split-a-signal-stream-into-parts)
for the details.

## 4. Choose the number of parts

Time one part on a compute node before submitting hundreds. Write it to a
separate directory:

```bash
gwmock simulate mdc.yaml --stream triangle-bns --part 200/400 \
    --output-dir trial/output --metadata-dir trial/metadata
```

`trial/metadata/parts/0200-of-0400/resource_usage_summary.json` then holds the
wall time and the peak memory. Choose `n-chunks` so that a part fits well within
the time limit, because some parts take longer than others, and set the memory
request above the peak. Do this for each class of binary: a binary neutron star
is in band much longer than a binary black hole.

Settle `n-chunks` before you submit. Parts of different splits cannot be merged.
Delete `trial` afterwards.

## 5. Submit

Write the submit files first and look at them:

```bash
gwmock batch mdc.yaml
```

They are in `slurm/submit/` or `htcondor/submit/`, one for each stream, such as
`mdc-triangle-bns.submit`. Then submit all of them:

```bash
gwmock batch mdc.yaml --overwrite --submit
```

The jobs do not depend on each other and can run at the same time. Their logs
are in `slurm/output/` and `slurm/error/`.

**If a job fails or runs out of time**, submit it again. It resumes after its
last finished frame. For one part of an array, name the part:

```bash
sbatch slurm/submit/mdc-triangle-noise.submit
sbatch --array=17 slurm/submit/mdc-triangle-bns.submit
```

**Do not edit `mdc.yaml` or upgrade gwmock until every job has finished.** A run
stopped before the change is refused when it resumes. See
[Checkpointing](configuration.md#checkpointing).

## 6. Merge the parts

When every part of a stream has finished, add them up:

```bash
gwmock merge --parts metadata/triangle-emr/bns
```

Do this for each of the six split streams. The command is refused, before it
writes anything, if a part is missing or unfinished. The merged frames are the
ones the stream would have written as one job, in the same place.

Each design now has these frames:

```text
output/triangle-emr/noise/E-ET1_EMR_STRAIN_NOISE-1419724818-2048.gwf
output/triangle-emr/glitch/E-ET1_EMR_STRAIN_GLITCH-1419724818-2048.gwf
output/triangle-emr/signal-bns/E-ET1_EMR_STRAIN_BNS-1419724818-2048.gwf
...
```

## 7. Validate

Check each stream's files against the hashes in its records:

```bash
gwmock validate output/triangle-emr/noise --metadata-paths metadata/triangle-emr/noise
gwmock validate output/triangle-emr/signal-bns --metadata-paths metadata/triangle-emr/bns
```

After that, the `parts` directories of the split streams can be deleted.

## 8. Combine the streams

gwmock keeps the streams apart, so that each can be released or studied alone.
The strain a detector records is their sum. This script adds the six streams of
the triangle for one frame, and `gwmock merge` checks every input file against
its record. Save it as `combine.sh`:

```bash
#!/bin/bash
# Usage: bash combine.sh <frame index, from 0>
set -euo pipefail
index=$1
start=1419724818 # start-time
duration=2048    # duration
output=output/triangle-emr
metadata=metadata/triangle-emr

t0=$((start + index * duration))
mkdir -p strain
for detector in ET1_EMR ET2_EMR ET3_EMR; do
    files=()
    records=()
    for directory in noise glitch signal-bns signal-bbh signal-nsbh signal-burst; do
        file=$(ls "$output/$directory/E-${detector}_STRAIN_"*"-$t0-$duration.gwf")
        record="${file%.gwf}.metadata.yaml" # a split stream, after 'gwmock merge --parts'
        if [ ! -e "$record" ]; then
            record="$metadata/${directory#signal-}/orchestration-$index.metadata.json"
        fi
        files+=("$file")
        records+=(--metadata "$record")
    done
    gwmock merge "${files[@]}" "${records[@]}" \
        --channel "$detector:RAW_STRAIN" \
        --output "strain/E-${detector}_STRAIN-$t0-$duration.gwf"
done
```

Run it for the 1300 frames, eight at a time, in a job of its own:

```bash
seq 0 1299 | xargs -P 8 -n 1 bash combine.sh
```

The combined frames are in `strain/`, each with a record that names its sources.
For the other design, change the paths to `2l-misaligned`, the detectors to
those of its frames, and `strain` to another directory.

## 9. Release

- **A blind challenge:** put only the frames to publish in a release directory,
  and seal the configuration, the seeds and the records until the reveal. See
  [Releasing Blind Data](blind-release.md). The names of the separate signal
  frames, and the frames themselves, give the answer away: publish the combined
  strain only.
- **Publishing:** upload the release to Zenodo with
  [`gwmock repository`](repository.md).

## Disk space

A frame of 2048 s at 8192 Hz takes up to 0.13 GB for each detector. The example
has 1300 frames, five detectors and six streams, so allow:

| Data                          | Up to                                       |
| ----------------------------- | ------------------------------------------- |
| All twelve streams            | 5.2 TB                                      |
| Parts, until they are deleted | 2.6 TB and about one signal length per part |
| Combined strain               | 0.9 TB                                      |
