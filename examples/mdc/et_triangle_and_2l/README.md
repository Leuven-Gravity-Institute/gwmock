# An Einstein Telescope mock data challenge in one configuration

`config.yaml` generates every stream of a one-month mock data challenge: 1300
frames of 2048 s (about 31 days) from GPS 1419724818 (2025-01-01 00:00 UTC),
sampled at 8192 Hz, with signals generated from 2.5 Hz.

The file describes each source once, and two detector networks that consume
them. gwmock generates six streams for each network:

| Stream   | `triangle-…` (10 km triangle, `ET-Triangle-EMR`) and `2l-…` (two 15 km L, `ET-2L-Misaligned`)           |
| -------- | ------------------------------------------------------------------------------------------------------- |
| `noise`  | Gaussian noise from the ET2026a curve of the design's arm length, with no correlation between detectors |
| `glitch` | Glitches of seven classes at their measured O3 rates (`deepextractor-o3-v1`)                            |
| `bns`    | Binary neutron stars, `IMRPhenomXP_NRTidalv3`                                                           |
| `bbh`    | Binary black holes from Pop I/II and Pop III stars, and primordial black holes, `IMRPhenomXPHM`         |
| `nsbh`   | Black hole + neutron star binaries, `IMRPhenomNSBH`                                                     |
| `burst`  | Sine-Gaussian bursts of $10^{-6}\,M_\odot c^2$ each                                                     |

Both designs see the same sources. Each stream is written to frames of its own,
in the channel `<detector>:RAW_STRAIN`. The strain a detector would record is
the sum of its six streams.

## Sources

The compact binaries are drawn from published catalogues. Each catalogue is one
year of mergers, and `gwmock simulate config.yaml --dry-run` prints how many
events your seed draws.

| Stream | Population                                                                           | Zenodo record                                   | File                         | Mergers a year |
| ------ | ------------------------------------------------------------------------------------ | ----------------------------------------------- | ---------------------------- | -------------- |
| `bns`  | Binary neutron stars, Dupletsa et al. 2026                                           | [21682194](https://zenodo.org/records/21682194) | `BNSs.hdf5`                  | 351,205        |
| `bbh`  | Pop I/II black holes, Dupletsa et al. 2026                                           | [21682194](https://zenodo.org/records/21682194) | `BBHs.h5`                    | 129,491        |
| `bbh`  | Pop III black holes, Dupletsa et al. 2026                                            | [21682194](https://zenodo.org/records/21682194) | `BBHs_from_POP3.hdf5`        | 3,393          |
| `bbh`  | Primordial black holes (PBHs), Dupletsa et al. 2026 at 0.43 times their rate density | [25008073](https://zenodo.org/records/25008073) | `PBHs_rate_x0.43.h5`         | 825,678        |
| `nsbh` | Neutron star + black hole binaries, Iorio et al. 2023                                | [24127546](https://zenodo.org/records/24127546) | `nsbh_iorio2023_F_alpha1.h5` | 39,027         |

The three black-hole populations share the `bbh` stream and its waveform model.
To leave one out, delete its entry under `catalogues`.

## What you need

- gwmock with its `gwpy`, `jax` and `deepextractor` extras. Installing it also
  installs the versions this file needs: gwmock-signal 0.25.4, gwmock-pop 0.22.0
  and gwmock-noise 0.25.0, or later.
- Network access on the first run, or a filled cache. There are no input files
  to prepare: the source catalogues come from Zenodo
  ([21682194](https://zenodo.org/records/21682194),
  [25008073](https://zenodo.org/records/25008073) and
  [24127546](https://zenodo.org/records/24127546)), and the glitches from a 2.3
  GB dataset on Hugging Face. Each catalogue is checked against the SHA-256 in
  the file, and the glitch population against its digest.

- A cluster with HTCondor or Slurm, where a job can have 16 GB of memory, and
  about 10 TB of disk space.

## Running it

There are about 114,000 binaries, and a binary neutron star is in band for hours
from 2.5 Hz, so the whole challenge is a job for a cluster. The file has the
settings for one. Set the master seed and submit it:

```bash
uv pip install "gwmock[gwpy,jax,deepextractor]"
gwmock config --get mdc/et_triangle_and_2l --output mdc.yaml
python -c "import secrets; print(secrets.randbits(128))" # put this number at 'seed'
gwmock run mdc.yaml
```

The jobs are for HTCondor; for Slurm, switch to the lines marked `# Slurm`. The
command generates every stream, adds them up, and seals the result for a blind
release: `release/` is what to publish, and `withheld.tar` what to keep until
the reveal. The guide
[Generating a Mock Data Challenge](https://leuven-gravity-institute.github.io/gwmock/user-guide/mock-data-challenge/)
goes through it step by step.

To generate a stream on its own, name it. For a part of it, add `--part`:

```bash
gwmock simulate mdc.yaml --stream triangle-noise
gwmock simulate mdc.yaml --stream triangle-bns --part 1/200
```

## Seed

Every seed is derived from the master seed at the top of the file. The one in
the file is public, and so is the data it gives, so `gwmock run` refuses it.
Draw one of your own and keep it private: whoever has it can work out every
source (see
[Releasing Blind Data](https://leuven-gravity-institute.github.io/gwmock/user-guide/blind-release/)).
