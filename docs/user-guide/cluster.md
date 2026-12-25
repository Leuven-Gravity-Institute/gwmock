# Running Simulations on a Cluster

The `gwmock batch` command allows you to build and submit gwmock simulations as
batch jobs on a cluster running either **Slurm** or **HTCondor**. For a complete
worked case, see [Generating a Mock Data Challenge](mock-data-challenge.md).

## A whole data challenge with one command

`gwmock run` takes a configuration with
[sources and networks](configuration.md#sources-and-networks) from its events to
merged strain, and seals it for a blind release if the file asks for that:

```bash
gwmock run mdc.yaml --dry-run # show the jobs, and write their scripts
gwmock run mdc.yaml
```

| Stage      | Jobs                                   | What it does                                                                                   |
| ---------- | -------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `sample`   | one                                    | Draws the events of every source once, and downloads catalogues and glitch data into the cache |
| `generate` | one per stream, split as `chunks` says | Generates the frames, after checking that the events are the sampled ones                      |
| `merge`    | one per network                        | Adds up the parts, then the network's streams, after checking every file against its record    |
| `seal`     | one, with a `seal` section             | Fills the release directory and writes the archive to withhold                                 |

With a `batch` section, the stages are submitted together as jobs that wait for
the ones they need: Slurm jobs with dependencies, or an HTCondor DAG. Without
one, or with `--local`, they run one after another on this machine.

**To go on after a failure, give the same command again.** It submits only the
tasks that have not finished, and a stopped stream resumes after its last
finished frame. The command is refused while jobs it submitted are still waiting
or running, also with `--task`. When a job fails, the jobs that need it do not
start.

The configuration cannot change once the first task has finished, except for its
`batch` settings: a longer time limit, for example. `n-chunks` of a stream can
change until the stream has begun.

`n-chunks` is the largest number of parts. If a source has fewer events, its
events are split into one part each, and the other tasks end at once without
writing anything. They still wait in the queue, so choose a number that suits
the span. `chunks` is refused where it would have no effect: without `n-chunks`
or `enabled`, with an unknown setting, or for noise, glitches, the sampling or
the seal.

### Settings for the other stages

A stream's job settings are the shared `batch` section and that of its source or
network. The other stages use the shared section with their own part of
`batch.stages` merged over it:

```yaml
batch:
    scheduler: slurm
    job-name: mdc
    resources: { mem: 16GB, cpus-per-task: 1 }
    submit: { time: '72:00:00' }
    stages:
        sample:
            submit: { time: '2:00:00' }
        merge:
            chunks: { enabled: true, n-chunks: 50 } # 50 tasks for each network
            submit: { time: '4:00:00' }
```

Where one login serves several Slurm clusters, name one with `clusters` in the
shared `submit` settings. All jobs must run on it, because Slurm jobs cannot
wait for jobs on another cluster.

HTCondor needs a working directory without spaces, quotes or `$` in its path.

The `channel` under `output` needs the detector before the colon, as in
`{{ detectors }}:STRAIN`, or the streams could not be merged. This is checked
before the first job.

The jobs use the gwmock that submitted them, so its environment must be in a
directory the compute nodes can read. You need `extra_lines` only for other
set-up, such as loading modules. If these lines bring another gwmock than the
node had before them, such as that of an environment they activate, the jobs use
that one.

### Sealing a blind release

Add a `seal` section:

```yaml
seal:
    directory: release # the default
    archive: withheld.tar # the default
```

The directory then holds the merged strain, in one folder for each network, and
`SHA256SUMS`. The archive holds the configuration, the event lists and all
records; keep it back until the reveal. See
[Releasing Blind Data](blind-release.md).

The settings are checked before the first job. Refused are:

- a master seed that can be guessed
- a network without noise, whose strain would show its signals
- an archive inside the release directory or the other way round, and one named
  like a network or the checksum file
- names of merged files or networks that the seal does not take
- a release directory that is not empty, and an archive that exists already
- a release directory or an archive that cannot be written, or that overlaps
  what the pipeline reads or writes, including `pipeline/`

The seal then checks the files themselves, at the end.

### Files

Everything is under `pipeline/` in the working directory: `events/` has the
event list of each source, `done/` a marker for each finished task, and
`jobs/0001/` the scripts and logs of the first submission. The event lists give
the answer to a blind challenge, so keep the directory private. To generate a
finished stream again, delete its marker, frames and records.

Every job takes its events from these lists, so all networks and parts hold the
same ones, whatever processors the nodes have. Each job also draws the events
itself and stops if they differ from the list, which means that the catalogue or
a package changed after the sampling. Differences of up to a part in $10^9$ of a
parameter's largest value count as rounding: up to 1 s for a GPS time. They do
not reach the data, which use the numbers in the list.

### Compute nodes without a network connection

Run the first stage yourself on the login node. The jobs then find its files in
the cache, and `gwmock run` starts with the second stage:

```bash
gwmock run mdc.yaml --task sample
gwmock run mdc.yaml
```

Let the task finish first: a job that finds its task running already fails, and
the jobs that need it do not start.

Every node must see the working directory and your home directory, where the
cache is.

## A whole data challenge with one command

`gwmock run` takes a configuration with
[sources and networks](configuration.md#sources-and-networks) from its events to
merged strain, and seals it for a blind release if the file asks for that:

```bash
gwmock run mdc.yaml --dry-run # show the jobs, and write their scripts
gwmock run mdc.yaml
```

| Stage      | Jobs                                   | What it does                                                                                 |
| ---------- | -------------------------------------- | -------------------------------------------------------------------------------------------- |
| `sample`   | one                                    | Draws the events of every source once, and downloads catalogues, glitch data and ephemerides |
| `generate` | one per stream, split as `chunks` says | Generates the frames, after checking that the events are the sampled ones                    |
| `merge`    | one per network                        | Adds up the parts, then the network's streams, after checking every file against its record  |
| `seal`     | one, with a `seal` section             | Fills the release directory and writes the archive to withhold                               |

With a `batch` section, the stages are submitted together as jobs that wait for
the ones they need: Slurm jobs with dependencies, or an HTCondor DAG. Without
one, or with `--local`, they run one after another on this machine.

**To go on after a failure, give the same command again.** It submits only the
tasks that have not finished, and a stopped stream resumes after its last
finished frame, or starts over if it was still writing its first. It never
writes over files that were there before it began. The command is refused while
jobs it submitted are still waiting or running, also with `--task`. When a job
fails, the jobs that need it do not start.

The configuration cannot change once the first task has finished, except for its
`batch` settings: a longer time limit, for example. `n-chunks` of a stream can
change until the stream has begun.

`n-chunks` is the largest number of parts. If a source has fewer events, its
events are split into one part each, and the other tasks end at once without
writing anything. They still wait in the queue, so choose a number that suits
the span. `chunks` is refused where it would have no effect: without `n-chunks`
or `enabled`, with an unknown setting, or for noise, glitches, the sampling or
the seal.

To limit how many parts run at once, add `max-running` to `chunks`:

```yaml
chunks: { enabled: true, n-chunks: 400, max-running: 50 }
```

It applies to each stream, and to the merge of each network, on its own. A
running part keeps the signals that reach beyond its last frame in
`.gwmock_checkpoints/`. With long signals this takes tens of gigabytes for each
part, so the limit also bounds the disk space. The number can change between two
submissions.

### Settings for the other stages

A stream's job settings are the shared `batch` section and that of its source or
network. The other stages use the shared section with their own part of
`batch.stages` merged over it:

```yaml
batch:
    scheduler: slurm
    job-name: mdc
    resources: { mem: 16GB, cpus-per-task: 1 }
    submit: { time: '72:00:00' }
    stages:
        sample:
            submit: { time: '2:00:00' }
        merge:
            chunks: { enabled: true, n-chunks: 50 } # 50 tasks for each network
            submit: { time: '4:00:00' }
```

Where one login serves several Slurm clusters, name one with `clusters` in the
shared `submit` settings. All jobs must run on it, because Slurm jobs cannot
wait for jobs on another cluster.

HTCondor needs a working directory without spaces, quotes or `$` in its path.

The `channel` under `output` needs the detector before the colon, as in
`{{ detectors }}:STRAIN`, or must be a list with one such name for each
detector, in their order. It must be the same in all streams of a network, so
leave out `{{ component }}`. It takes no template variable but
`{{ detectors }}`. This is checked before the first job.

The jobs use the gwmock that submitted them, so its environment must be in a
directory the compute nodes can read. You need `extra_lines` only for other
set-up, such as loading modules. If these lines bring another gwmock than the
node had before them, such as that of an environment they activate, the jobs use
that one.

### Sealing a blind release

Add a `seal` section:

```yaml
seal:
    directory: release # the default
    archive: withheld.tar # the default
```

The directory then holds the merged strain, in one folder for each network, and
`SHA256SUMS`. The archive holds the configuration, the event lists and all
records; keep it back until the reveal. See
[Releasing Blind Data](blind-release.md).

The settings are checked before the first job. Refused are:

- a master seed that can be guessed
- a network without noise, whose strain would show its signals, and one without
  a source
- an archive inside the release directory or the other way round, and one named
  like a network or the checksum file
- names of merged files or networks that the seal does not take
- a release directory that is not empty, and an archive that exists already
- a release directory or an archive that cannot be written, or that overlaps
  what the pipeline reads or writes, including `pipeline/`

The seal then checks the files themselves, at the end.

### Files

Everything is under `pipeline/` in the working directory: `events/` has the
event list of each source, `done/` a marker for each finished task, `begun/` one
for each task that was stopped or is running, `usage/` the time and memory each
stream took, and `jobs/0001/` the scripts and logs of the first submission. The
event lists give the answer to a blind challenge, so keep the directory private.
To generate a finished stream again, delete its markers, frames and records. Its
network is then merged and sealed again too, so if there is a sealed release
already, move its directory and archive away first.

A task notes the names of its files before it writes them. If a file with one of
these names is there and no note has it, the task stops and names it: move that
file away and give the same command again. What a stopped task left unfinished
is kept, renamed to end in `.interrupted-1`; delete it once you do not need it.
In the release directory it goes to `release.interrupted-1` beside it, so that
it is never published. Only finished files that are made again are replaced, and
only if their content is still the same. All of `pipeline/` is the pipeline's
own, so do not put files there.

Every job takes its events from these lists, so all networks and parts hold the
same ones, whatever processors the nodes have. Each job also draws the events
itself and stops if they differ from the list, which means that the catalogue or
a package changed after the sampling. Differences of up to a part in $10^9$ of a
parameter's largest value count as rounding: up to 1 s for a GPS time. They do
not reach the data, which use the numbers in the list.

### Compute nodes without a network connection

Run the first stage yourself on the login node. The jobs then find its files in
the cache, and `gwmock run` starts with the second stage:

```bash
gwmock run mdc.yaml --task sample
gwmock run mdc.yaml
```

Let the task finish first: a job that finds its task running already fails, and
the jobs that need it do not start.

That stage downloads what the jobs need: catalogues, glitch data and the
ephemeris tables of the [projection effects](configuration.md).

Every node must see the working directory and your home directory, where the
caches are. To keep them elsewhere, set `XDG_CACHE_HOME` to a directory that the
login node and all compute nodes share, and set it in the jobs as well, with
`extra_lines`. The same holds for `GWMOCK_SIGNAL_CACHE_DIR`, if you set it for
the ephemeris tables.

## Overview

The `gwmock batch` command has two mutually exclusive modes:

1. **Create a batch-ready configuration file** from one of the provided
   examples. This mode is triggered by the `--get` option.

2. **Generate a scheduler submit file** (and optionally submit the job) from an
   existing configuration file that already contains a `batch` section. The
   scheduler — `slurm` or `htcondor` — is read from `batch.scheduler`.

## 1. Create a Batch-ready Configuration File

Use this mode when starting from an example configuration file in the
[`examples/`](https://github.com/Leuven-Gravity-Institute/gwmock/tree/main/examples)
directory and you want to prepare a configuration file that includes all
necessary information for batch submission.

```bash
gwmock batch --get <example_label> [options]
```

This command requires the label of the example configuration file to copy, which
can be obtained using the `gwmock config --list` command. It copies
`examples/<example_label>/config.yaml` and adds a complete `batch` section (see
the [Examples](examples.md) page).

Default resources are always added. The keys are **scheduler-native** — they are
emitted verbatim into the submit file — so the defaults differ per scheduler:

=== "Slurm"

    ```yaml
    nodes: 1
    ntasks-per-node: 1
    cpus-per-task: 1
    mem: 16GB
    ```

=== "HTCondor"

    ```yaml
    request_cpus: 1
    request_memory: 16GB
    request_disk: 4GB
    ```

<!-- prettier-ignore -->
!!! note
    gwmock currently does not support multi-threaded execution.
    To modify the memory request, edit the configuration file manually.

### Commonly used options (only allowed with `--get`)

- `--scheduler <scheduler>` Name of the scheduler: `slurm` or `htcondor`.
  Default: `slurm`.

- `--job-name <name>` Job name used in the generated submit file and output file
  names (stored as `batch.job-name`), so it cannot hold a `/`. Default:
  `gwmock_job`.

- `--account <account>` Account/project to charge (stored in `batch.submit`).

- `--cluster <partition>` Cluster or partition to run on (stored in
  `batch.submit`).

- `--time <time>` Wall time limit in `hh:mm:ss` format (stored in
  `batch.submit`).

- `--extra-line '<command>'` Add a custom shell line to run before the
  simulation command (e.g. environment setup, module loads, conda activate). Can
  be repeated multiple times.

- `--output <path>` Destination for the new configuration file. Default:
  `config.yaml` in the current directory.

- `--overwrite` Overwrite the output configuration file if it already exists.

<!-- prettier-ignore -->
!!! warning "Scheduler-native keys in `batch.submit`"
    Entries under `batch.submit` are written verbatim into the submit file:
    as `#SBATCH --<key>=<value>` directives for Slurm, and as `<key> = <value>`
    submit commands for HTCondor. The `--account`, `--cluster`, and `--time`
    convenience options map to Slurm's `sbatch` options; for HTCondor, edit
    `batch.submit` in the configuration file and use native submit commands
    (e.g. `accounting_group`) instead.

### Example

The following command:

```bash
gwmock batch --get default_config \
  --job-name gwmock_test \
  --account my_account \
  --cluster cluster_name \
  --time 02:00:00 \
  --extra-line 'export PATH="/my_account/miniconda3/bin:$PATH"' \
  --extra-line 'eval "$(conda shell.bash hook)"' \
  --extra-line 'conda activate /my_account/miniconda3/envs/my_env'
```

add the following `batch` section to the configuration file:

```yaml
batch:
    scheduler: slurm # Default
    job-name: gwmock_test
    resources:
        nodes: 1 # Default
        ntasks-per-node: 1 # Default
        cpus-per-task: 1 # Default
        mem: 16GB # Default
    submit:
        account: my_account
        cluster: cluster_name
        time: 02:00:00
    extra_lines:
        - export PATH="/my_account/miniconda3/bin:$PATH"
        - eval "$(conda shell.bash hook)"
        - conda activate /my_account/miniconda3/envs/my_env
```

An equivalent HTCondor `batch` section looks like:

```yaml
batch:
    scheduler: htcondor
    job-name: gwmock_test
    resources:
        request_cpus: 1 # Default
        request_memory: 16GB # Default
        request_disk: 4GB # Default
    submit:
        accounting_group: my_account
    extra_lines:
        - export PATH="/my_account/miniconda3/bin:$PATH"
        - eval "$(conda shell.bash hook)"
        - conda activate /my_account/miniconda3/envs/my_env
```

## 2. Generate and Submit a Job

Use this mode when you already have a configuration file that contains a valid
`batch` section.

```bash
gwmock batch <config.yaml> [--submit]
```

This command requires the path to a configuration file that contains a `batch`
section with at least `scheduler` and `job-name` (default resources are
assumed). When executed, the following actions are performed:

1. Directories are created under `<working-directory>/<scheduler>/` (i.e.
   `slurm/` or `htcondor/`):
    - `output/` – stdout files
    - `error/` – stderr files
    - `submit/` – the generated submit file(s)
    - `log/` – HTCondor job event logs (HTCondor only)

2. The scheduler-specific submit file is written to `submit/`:

    === "Slurm"

        A single `sbatch` script `<job-name>.submit` containing:

        - All `#SBATCH` directives from `batch.resources`
        - Any additional `#SBATCH` directives from `batch.submit` (account,
          cluster, time, etc.)
        - All custom lines from `batch.extra_lines` (if present)
        - The command `gwmock simulate <absolute_path_to_config.yaml>`

    === "HTCondor"

        Two files:

        - `<job-name>.sub` — the submit description file (`universe = vanilla`),
          containing the `output`/`error`/`log` paths, all entries from
          `batch.resources` and `batch.submit` as submit commands, and a
          `queue` statement.
        - `<job-name>.sh` — an executable wrapper script that the job runs on
          the execute node. HTCondor submit files cannot carry shell setup, so
          all custom lines from `batch.extra_lines` and the command
          `gwmock simulate <absolute_path_to_config.yaml>` live here.

3. If `--submit` is used, the job is submitted with the scheduler's native
   command: `sbatch` for Slurm, `condor_submit` for HTCondor.

### Multi-stream configurations

A [multi-stream configuration](configuration.md#several-streams-in-one-file)
gets one job per stream, named `<job-name>-<stream>`, and
`gwmock batch mdc.yaml --submit` submits them all. The jobs share one directory
and can run at the same time. The `batch` section at the top of the file applies
to every stream; a stream with a `batch` section of its own uses that one
instead, whole, so repeat the keys it needs. Two streams whose jobs would write
the same submit file or log are refused. Log paths you set yourself under
`batch.submit` are not checked. Put something in them that differs between jobs
and between the tasks of an array, such as `%x-%a` for Slurm or
`$(Cluster).$(Process)` for HTCondor.

In a file with [sources and networks](configuration.md#sources-and-networks), a
`batch` section under a source or network is merged over the shared one instead,
so it holds only what differs.

### Split a signal stream into parts

A stream of many long signals can take more time than one job may run. Its
events can be shared between the tasks of a job array:

```yaml
streams:
    triangle-bns:
        batch:
            scheduler: slurm
            job-name: mdc
            resources: { mem: 16GB, cpus-per-task: 1 }
            submit: { time: '72:00:00' } # quoted: YAML reads 72:00:00 as a number
            chunks:
                enabled: true
                n-chunks: 400
        # globals and orchestration as before
```

`gwmock batch` then writes an array of 400 tasks for this stream (`--array` for
Slurm, `queue 400` for HTCondor). With `parallel: false` under `chunks` it
writes one job for the whole stream instead, without an `array` given under
`batch.submit` or `batch.resources`. Task `k` of the array runs

```bash
gwmock simulate mdc.yaml --stream triangle-bns --part k/400
```

which also works by hand, and without `--stream` for a file with one run. Once
every task has finished, add the parts up:

```bash
gwmock merge --parts metadata/triangle/bns
```

The argument is the stream's metadata directory. The merged frames are written
where the unsplit stream writes them, or to `--output-dir`, each with a metadata
record that names the parts in it. The merge is refused, before it writes
anything, when a part is missing or unfinished, or when parts of different
splits, configurations or populations are mixed.

How the split works:

- **By events.** Every part draws the whole population from the same seed and
  generates its own block of consecutive events, about `1/n` of them. Each event
  is generated once, also when its signal crosses several frames. Splitting the
  run by time, with one `start-time` per job, generates such a signal again in
  every job it reaches.
- **Frames.** A part writes the frames its events reach and no others. The space
  the parts need before they are merged is therefore the whole run once, plus
  about one signal length per part. Choose fewer parts for very long signals: a
  1.4+1.3 solar mass binary from 2.5 Hz lasts about 18 hours, which is 32 frames
  of 2048 s.
- **Files.** Part 3 of 400 writes in `parts/0003-of-0400` inside the stream's
  signal and metadata directories, and keeps its checkpoint in a directory of
  its own. Run a stopped task again and it resumes. Files of a first frame that
  was not finished are kept, renamed to end in `.interrupted-1`. A finished part
  is generated again only with `--overwrite`, which deletes its earlier metadata
  records. Delete the `parts` directories once the merged frames are checked.
- **Accuracy.** The merged frames equal those of the unsplit run to the rounding
  of the additions, about `1e-16` of the strain. With `execution: batched` the
  waveforms themselves depend slightly on which events are generated together,
  so frames shared by two parts differ by more: `5e-4` of the peak strain in a
  test with binary black holes.
- **Format.** The signal output files must end in `.gwf`, `.hdf5` or `.h5`, in
  lower case. `--part` is refused for any other ending, such as `.npy`, since
  the parts could not be merged.
- **Seed.** `globals.simulator-arguments.seed` must be set, so that every part
  draws the same population.

Noise and glitches cannot be split, by events or by time. Noise continues from
one frame to the next, and a job that starts at a later frame would draw the
first frame's noise again. `--part` is refused for a stream that generates them,
and `gwmock batch` writes that stream as one job, as it does a stochastic
background, which has no events. A stream with a
[duty cycle](configuration.md#duty-cycle) is refused too; put the duty cycle in
the noise stream.

<!-- prettier-ignore -->
!!! note "Limits on array size"
    Many Slurm clusters accept array indices only up to 1000. The limit is
    `MaxArraySize` in the output of `scontrol show config`. To limit how many
    tasks run at once, add `max-running: 50` to `chunks`, with either scheduler.
    An `array` under `batch.submit` replaces the generated range.

### Optional

- `--submit` Immediately submit the generated job using `sbatch` or
  `condor_submit`. Without this flag, only the submit file(s) are created.

- `--overwrite` Overwrite an existing submit file (and, for HTCondor, wrapper
  script) if it already exists.

### Example

```bash
# Just generate the submit file(s) in `<working-directory>/<scheduler>/submit`
gwmock batch config.yaml

# Generate and submit immediately
gwmock batch config.yaml --submit
```
