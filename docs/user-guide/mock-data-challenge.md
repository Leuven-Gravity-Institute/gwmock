# Generating a Mock Data Challenge

This guide takes a mock data challenge (MDC) from one configuration file to
finished strain frames, using a cluster. It follows the bundled example
[`mdc/et_triangle_and_2l`](https://github.com/Leuven-Gravity-Institute/gwmock/tree/main/examples/mdc/et_triangle_and_2l):
one month of data for the Einstein Telescope, for a 10 km triangle and for two
15 km L-shaped detectors.

| Step                                                           | Command                  |
| -------------------------------------------------------------- | ------------------------ |
| [1. Prepare the configuration](#1-prepare-the-configuration)   | `gwmock config --get`    |
| [2. Check it on a short span](#2-check-it-on-a-short-span)     | `gwmock run short.yaml`  |
| [3. Describe the jobs](#3-describe-the-jobs)                   | edit the `batch` section |
| [4. Choose the number of parts](#4-choose-the-number-of-parts) | `gwmock simulate --part` |
| [5. Run it](#5-run-it)                                         | `gwmock run mdc.yaml`    |
| [6. Release](#6-release)                                       | `gwmock repository`      |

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

The file has three parts to edit:

- **The run:** one master `seed`, and the span, frame length and sampling
  frequency under `globals`.
- **`sources`:** each class of source once, with its population and its signals.
- **`networks`:** each detector network, with its noise, its glitches and the
  sources it consumes.

```yaml
seed: 20250101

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

What you are most likely to change:

- **Seed.** Every other seed is derived from the master seed. The one in the
  example is public, so anyone can work out its sources. For a challenge whose
  answer must stay unknown, draw your own and keep it private:

    ```bash
    python -c "import secrets; print(secrets.randbits(128))"
    ```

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

This samples the events, generates all twelve streams and adds them up. The
strain is in `output/triangle/strain/` and `output/2l/strain/`.

To run the short file on the cluster instead, add the `batch` section of
[step 3](#3-describe-the-jobs) and leave out `--local`. Leave out the `chunks`
too: parts beyond the number of events do nothing, but still wait in the queue.

The first run downloads the source catalogues and a 2.3 GB glitch dataset into a
cache in your home directory. The full run finds them there.

## 3. Describe the jobs

Add a `batch` section at the top level of `mdc.yaml`. It applies to every
stream:

=== "Slurm"

    ```yaml
    batch:
        scheduler: slurm
        job-name: mdc
        resources:
            cpus-per-task: 1
            mem: 16GB
        submit:
            account: my_account
            time: '72:00:00' # keep the quotes: YAML reads 72:00:00 as a number
    ```

=== "HTCondor"

    ```yaml
    batch:
        scheduler: htcondor
        job-name: mdc
        resources:
            request_cpus: 1
            request_memory: 16GB
            request_disk: 4GB
    ```

The jobs use the gwmock you submit with, so its environment must be in a
directory the compute nodes can read. If your cluster needs more set-up, such as
loading modules, put those commands under `extra_lines`
([Submitting to a Cluster](cluster.md)).

This gives one job per stream, and one more for sampling the events, for merging
each network and for sealing. The binary sources hold most of the work, and one
job is too slow for them. Split `bns`, `bbh` and `nsbh` into parts, which run as
a job array:

```yaml
sources:
    bns:
        batch:
            chunks:
                enabled: true
                n-chunks: 400
        # population and signal as before
```

A source's `batch` section is merged over the shared one and applies in every
network. The parts share the source's _events_: part 3 of 400 generates the
third block of consecutive events, over all the frames they reach.

Merging needs less time than the binaries, and can be split as well. Give it
settings of its own in `batch.stages`:

```yaml
batch:
    # as before
    stages:
        merge:
            chunks:
                enabled: true
                n-chunks: 50 # for each network
```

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

Settle `n-chunks` before you submit: it cannot change once a stream has begun.
Delete `trial` afterwards.

## 5. Run it

For a blind challenge, first add a `seal` section at the top level:

```yaml
seal:
    directory: release
    archive: withheld.tar
```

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
| `release/`                   | With `seal`: the strain and checksums, ready to publish   |
| `withheld.tar`               | With `seal`: the configuration, event lists and records   |

See
[A whole data challenge with one command](cluster.md#a-whole-data-challenge-with-one-command)
for the details.

## 6. Release

- **A blind challenge:** publish the content of `release/`, and nothing else.
  Everything outside it gives the answer away, so keep the working directory and
  `withheld.tar` private until the reveal. See
  [Releasing Blind Data](blind-release.md).
- **Publishing:** upload the release to Zenodo with
  [`gwmock repository`](repository.md).

## Disk space

A frame of 2048 s at 8192 Hz takes up to 0.13 GB for each detector. The example
has 1300 frames, five detectors and six streams, so allow:

| Data                       | Up to                                       |
| -------------------------- | ------------------------------------------- |
| All twelve streams         | 5.2 TB                                      |
| Parts of the split streams | 2.6 TB and about one signal length per part |
| Combined strain            | 0.9 TB                                      |
| Sealed release             | 0.9 TB, or none where links to files work   |
