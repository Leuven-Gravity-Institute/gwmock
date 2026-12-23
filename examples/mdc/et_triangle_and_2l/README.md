# An Einstein Telescope mock data challenge in one configuration

`config.yaml` generates every stream of a one-month mock data challenge: 1300
frames of 2048 s (about 31 days) from GPS 1419724818 (2025-01-01 00:00 UTC),
sampled at 8192 Hz, with signals generated from 2.5 Hz.

There are two detector designs, each with six streams:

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

## What you need

- gwmock with its `gwpy`, `jax` and `deepextractor` extras.
- Network access on the first run, or a filled cache. There are no input files
  to prepare: the source catalogues come from Zenodo
  ([21682194](https://zenodo.org/records/21682194),
  [25008073](https://zenodo.org/records/25008073) and
  [24127546](https://zenodo.org/records/24127546)), and the glitches from a 2.3
  GB dataset on Hugging Face. Each catalogue is checked against the SHA-256 in
  the file, and the glitch population against its digest.

```bash
uv pip install "gwmock[gwpy,jax,deepextractor]"
gwmock config --get mdc/et_triangle_and_2l --output config.yaml
```

## Running it

The whole challenge is a job for a cluster: there are about 114,000 binaries,
and a binary neutron star is in band for hours from 2.5 Hz. The guide
[Generating a Mock Data Challenge](https://leuven-gravity-institute.github.io/gwmock/user-guide/mock-data-challenge/)
goes through it step by step: a check on a short span, the jobs, merging their
output and adding the streams up.

The frames go to `output/<design>/<stream>/` and the records of how each was
made to `metadata/<design>/<stream>/`. All frames together take up to 5.2 TB.

## Seeds

The seeds in the file are examples, and so is the data they give: anyone with
this file can work out every source. For a challenge whose answer must stay
unknown, choose seeds of your own and keep them private (see
[Blind releases](../../../docs/user-guide/blind-release.md)).

| Seed | Used by                                                             |
| ---- | ------------------------------------------------------------------- |
| 1101 | the binaries, one draw for all three binary streams of both designs |
| 1102 | the bursts of both designs                                          |
| 1103 | `triangle-noise`                                                    |
| 1104 | `triangle-glitch`                                                   |
| 2103 | `2l-noise`                                                          |
| 2104 | `2l-glitch`                                                         |

The binary streams must keep one seed, one span and one list of catalogues
between them: each keeps its own classes from the same draw.
