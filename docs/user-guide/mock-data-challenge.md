# Generating a Mock Data Challenge

This guide takes a mock data challenge (MDC) from one configuration file to
finished strain frames, using a cluster. It follows the bundled example
[`mdc/et_triangle_and_2l`](https://github.com/Leuven-Gravity-Institute/gwmock/tree/main/examples/mdc/et_triangle_and_2l):
one month of data for the Einstein Telescope, for a 10 km triangle and for two
15 km L-shaped detectors.

| Step                                                         | What you do                          |
| ------------------------------------------------------------ | ------------------------------------ |
| [1. Prepare the configuration](#1-prepare-the-configuration) | `gwmock config --get`, set your seed |
| [2. Check it on a short span](#2-check-it-on-a-short-span)   | `gwmock run short.yaml --local`      |
| [3. Fit it to your cluster](#3-fit-it-to-your-cluster)       | on Slurm, switch the `batch` lines   |
| [4. Run it](#4-run-it)                                       | `gwmock run mdc.yaml`                |
| [5. Release](#5-release)                                     | publish `release/`                   |

Run every command from one working directory, on a file system that all the jobs
can reach. It needs about 10 TB for the month: see [Disk space](#disk-space).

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

**The one thing to set is the master seed**, at the top of the file. Every other
seed is derived from it, so whoever has it knows every source. Draw one, put it
in `mdc.yaml` and keep the file private:

```bash
python -c "import secrets; print(secrets.randbits(128))"
chmod 600 mdc.yaml
```

`gwmock run` refuses the seed that the example comes with, because it is public.

Everything else is filled in: the jobs of an HTCondor cluster, the sealing of a
blind release, the sources and the networks. On a Slurm cluster, also follow
[step 3](#3-fit-it-to-your-cluster).

```yaml
seed: 20250101 # yours goes here

batch: { ... } # the cluster jobs
seal: { ... } # what is published, and what is withheld

sources:
    bns: # also bbh, nsbh and burst
        population: { ... }
        signal: { ... }

networks:
    triangle: # also 2l
        detectors: [ET-Triangle-EMR]
        noise: { ... }
        glitches: { ... }
        sources: [bns, bbh, nsbh, burst]
```

gwmock generates one stream of frames for each network's noise, glitches and
sources, such as `triangle-noise`, `triangle-glitch` and `triangle-bns`: twelve
in this file. Both networks see the same events. See
[Sources and networks](configuration.md#sources-and-networks) for every setting.

For another challenge than this one, change:

- **Span and sampling.** `start-time`, `total-duration`, `duration` (the length
  of a frame) and `sampling-frequency`. The populations follow the span.
- **Networks.** `detectors`, and the `psd_file` of the noise and glitches. To
  leave a source out of a network, take it off the network's list.
- **Sources.** The `catalogues` of each population, named by Zenodo DOI, file
  and SHA-256. The `bbh` source holds three: Pop I/II, Pop III and primordial
  black holes. gwmock downloads and checks them, so there are no population
  files to prepare. See the
  [gwmock-pop documentation](https://leuven-gravity-institute.github.io/gwmock-pop/user_guide/published_populations/#in-a-gwmock-configuration).
- **Signals.** `waveform-model` and `minimum-frequency`. A lower
  `minimum-frequency` makes the signals longer and the run more expensive.
- **Sealing.** Without the `seal` section, nothing is withheld.

## 2. Check it on a short span

Check the whole file. This generates no data:

```bash
gwmock simulate mdc.yaml --dry-run
```

It lists every component with its seed and, for a source, its number of events:

```text
sources/bns: seed 8595575583320765875 (derived), 29496 events, for triangle-bns, 2l-bns
```

Then take two frames through the whole pipeline on one machine. Copy `mdc.yaml`
to `short.yaml` and change:

- `total-duration` to `4096`
- the `arguments` of the binary populations: add `rate_multiplier: 0.05`, so
  that there are only a few sources
- `minimum-frequency` to `20` in the binary sources, so that their signals are
  short

```bash
mkdir short && cd short
gwmock run ../short.yaml --local
```

This samples the events, generates all twelve streams, adds them up and seals
the result. The strain is in `output/triangle/strain/` and `output/2l/strain/`,
and the release in `release/`. Go back to `mdc.yaml` for the next steps:

```bash
cd ..
```

The first run downloads the source catalogues and a 2.3 GB glitch dataset into a
cache in your home directory. The full run finds them there.

## 3. Fit it to your cluster

The file is ready for HTCondor. **For Slurm**, comment out the lines marked
`# HTCondor` and remove the comment sign of those marked `# Slurm`. They are in
the `batch` section at the top and in those of `bns`, `bbh` and `nsbh`. Set your
account, and leave the quotes around the time: YAML reads `72:00:00` as a
number.

| Jobs                         | For each network                | Memory of a job | Time of a job  |
| ---------------------------- | ------------------------------- | --------------- | -------------- |
| `bns`                        | 200 parts, at most 50 at once   | 12 GB           | 5 to 9 hours   |
| `bbh`                        | 200 parts, at most 50 at once   | 12 GB           | 12 to 25 hours |
| `nsbh`                       | 100 parts, at most 50 at once   | 16 GB           | about an hour  |
| noise                        | one job                         | 8 GB            | about 37 hours |
| glitches and bursts          | one job each                    | 8 GB            | about 12 hours |
| merging                      | 50 tasks                        | 8 GB            |                |
| sampling the events, sealing | one job each for the whole file | 8 GB            |                |

The times are for one core of an AMD EPYC processor (7352 or 7413 for the
binaries, 7401P for the rest). For `bns` and `bbh` they come from complete runs
of the part with the most signal and of the first and last parts, for `nsbh`
from the part with the most signal, and for the others from 12 frames. With room
for all the running jobs, the month should take about three days.

The jobs use the gwmock you submit with, so its environment must be in a
directory the compute nodes can read. If your cluster needs more set-up, such as
loading modules, put those commands under `extra_lines`
([Submitting to a Cluster](cluster.md)).

You may want to change:

- **`max-running`**, the number of parts of one stream that run at once. A
  higher number finishes sooner, but a running `bbh` part needs up to 20 GB of
  [temporary files](#disk-space). It can change between two submissions.
- **`n-chunks`**, the number of parts. More parts are shorter, for a cluster
  with a short time limit. A stream has at most as many parts as frames, 1300
  here. Settle it before you submit: it cannot change once a stream has begun.
- **Memory.** If a job is stopped for using too much, raise the request of its
  source and submit again.

These numbers fit the example. After a change to the span, the sampling
frequency or a signal, time one part first, in a directory of its own, and
delete it afterwards:

```bash
gwmock simulate mdc.yaml --stream triangle-bns --part 100/200 \
    --output-dir trial/output --metadata-dir trial/metadata
```

`trial/metadata/parts/0100-of-0200/resource_usage_summary.json` then holds the
wall time and the peak memory.

Each part writes its own block of consecutive frames. The blocks hold about the
same total length of signal, so the parts take similar times. Noise and glitches
cannot be split, because the noise continues from one frame to the next. See
[Split a signal stream into parts](cluster.md#split-a-signal-stream-into-parts).

## 4. Run it

Show the jobs and their order. This writes the scripts to `pipeline/dry-run/`
and submits nothing:

```bash
gwmock run mdc.yaml --dry-run
```

Then submit everything:

```bash
gwmock run mdc.yaml
```

The jobs wait for one another. Sampling draws the events of every source once
and downloads what the run needs. The streams are generated next, then the parts
and streams of each network are added up, and the result is sealed. Every file
is checked against its record before it is added.

If your compute nodes have no network access, run the sampling on the login node
first with `gwmock run mdc.yaml --task sample`.

**If a job fails or runs out of time**, wait until the others have ended and
give the same command again. It submits only what has not finished, and a
stopped stream resumes after its last finished frame. The logs are in
`pipeline/jobs/0001/`. You may change the `batch` settings in between, such as
the time limit.

**Do not change the rest of `mdc.yaml` or upgrade gwmock until the pipeline has
finished.** A changed configuration is refused.

When all is done, the command says so. The working directory then holds:

| Path                         | Content                                                   |
| ---------------------------- | --------------------------------------------------------- |
| `output/<network>/strain/`   | The strain each detector records, with a record per frame |
| `output/<network>/<stream>/` | The noise, glitches and each source on their own          |
| `metadata/`                  | How every frame was made                                  |
| `pipeline/`                  | The event lists, job scripts and logs                     |
| `release/`                   | The strain and checksums, ready to publish                |
| `withheld.tar`               | The configuration, event lists and records                |

See
[A whole data challenge with one command](cluster.md#a-whole-data-challenge-with-one-command)
for the details.

## 5. Release

- **A blind challenge:** publish the content of `release/`, and nothing else.
  Everything outside it gives the answer away, so keep the working directory and
  `withheld.tar` private until the reveal. See
  [Releasing Blind Data](blind-release.md).
- **Publishing:** upload the release to Zenodo with
  [`gwmock repository`](repository.md).

## Disk space

A frame of 2048 s at 8192 Hz takes up to 0.13 GB for each detector. The example
has 1300 frames, five detectors and six streams, so allow:

| Data                       | Up to                                     |
| -------------------------- | ----------------------------------------- |
| Parts of the split streams | 2.6 TB                                    |
| All twelve streams         | 5.2 TB                                    |
| Combined strain            | 0.9 TB                                    |
| Sealed release             | 0.9 TB, or none where links to files work |

While they run, the parts also keep temporary files: up to 20 GB for each `bbh`
part, 5 GB for `bns` and 7 GB for `nsbh`, or 3.2 TB with 50 parts of every
stream. Each part deletes its own when it finishes, before the combined strain
is written, so they fit in the 10 TB.

The `parts` directories are not deleted. You can delete them once the whole run
has finished.
