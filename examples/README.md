# Example configurations

Ready-to-run configuration files for gwmock. Every directory here containing a
`config.yaml` is a **label** you can fetch from the CLI — the label is just the
path:

```bash
gwmock config --list                                    # show every label
gwmock config --get signal/bbh/et_triangle_sardinia --output config.yaml
gwmock simulate config.yaml
```

New to gwmock? Start with **`noise/uncorrelated_gaussian/quick_start`** — one
segment, signal and noise together, a few minutes to run. Its population ships
with gwmock, and `--get` copies it next to the configuration, so it runs offline
from the directory you copied it into. To write a configuration from scratch
instead, start from **`default_config`**, a commented noise-only template.

These examples are sized to be _realistic_, not fast: most generate one day of
data in 4096-second segments. Shorten `total-duration` before running one end to
end.

## Choosing an example

**By what you want to generate**

| Goal                                      | Label                                                                                  |
| ----------------------------------------- | -------------------------------------------------------------------------------------- |
| Detector noise only                       | `noise/uncorrelated_gaussian/<network>`                                                |
| Noise with transient glitches             | `noise/glitches/gengli/<network>/<detector>`, `noise/glitches/deepextractor/<network>` |
| CBC signals only (no noise)               | `signal/bbh/<network>`, `signal/bns/<network>`                                         |
| Signals **and** noise together            | `noise/uncorrelated_gaussian/quick_start`                                              |
| A LIGO network, one PSD per detector      | `signal/bbh/ligo_hl`                                                                   |
| Stochastic background                     | `signal/sgwb/<network>`                                                                |
| Signals from a different waveform library | `signal/waveform_backend/ripple`                                                       |
| Batched generation (the GPU-capable path) | `signal/execution/batched`                                                             |
| Continuous waves from pulsars             | `signal/cw/et_triangle_sardinia`                                                       |
| Discontiguous (gapped) segments           | `noise/gapped_segments`                                                                |
| Every stream of a mock data challenge     | `mdc/et_triangle_and_2l`                                                               |
| A blank starting point                    | `default_config`                                                                       |

**By waveform library** — `signal.waveform-backend` chooses which library
generates the polarizations: `lal` (the default), `pycbc`, `ripple`, or
`gwsignal`. Any signal example accepts it. It names a **library, not a compute
device** — `ripple` alone still generates through the per-event path.

**By execution mode** — `signal.execution` is the separate key that chooses
_how_ a segment's events are computed: `per-event` (the default) or `batched`,
which hands the whole segment to gwmock-signal's batched entry point in one
call. Batched is the GPU-capable path, but whether it _runs_ on a GPU depends on
the installed JAX backend, not on the key: `gwmock[jax]` gives batched on the
CPU, `gwmock[cuda]` gives a GPU. Check with
`python -c "import jax; print(jax.devices())"`.

**Not every preset can use it.** Apart from `signal/execution/batched` itself,
the presets leave `execution` unset and so default to per-event — but if you add
`execution: batched` to one, whether it works depends on its approximant,
because the batched path only ever generates with ripple. A configuration naming
an approximant ripple lacks is refused rather than served with a substitute.

Measured on an RTX 2080 Ti on 2026-08-01, by adding the key to each preset: the
four `signal/bbh/<network>` presets generated (`IMRPhenomXPHM`), while the four
`signal/bns/<network>` presets were refused — `IMRPhenomPv2_NRTidalv2` is
precessing _and_ tidal, a combination ripple does not implement. That
approximant is a deliberate choice, being the standard LAL model for precessing
tidal BNS, so switching these presets to a ripple-supported tidal model to
unlock the device path would drop precession and change the physics they
represent. That run used a shortened 128 s span at 1024 Hz; it shows the
approximant and the ET detector networks are usable on device, **not** that the
shipped 4096 s, 4096 Hz, one-day configurations fit in GPU memory.

`IMRPhenomXPHM` compiled once in ~100 s and then served the other three networks
from cache. That caching holds for a fixed approximant, backend options and
traced shapes; changing the sample rate or segment length can force another
compile.

**By detector network** — every `<network>` above is one of
`et_triangle_sardinia`, `et_triangle_emr`, `et_2l_aligned`, `et_2l_misaligned`.
These differ **only** in the `detectors:` entry, so you can equally take any
example and change that one field. The four are provided as separate files so
each is runnable without editing.

## Every example

| Label                                              | Generates          | Network                        | Notes                                                                                                                                                      |
| -------------------------------------------------- | ------------------ | ------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `default_config`                                   | noise              | Triangle Sardinia              | Commented template; single 4096 s segment                                                                                                                  |
| `noise/uncorrelated_gaussian/quick_start`          | signal + noise     | Triangle Sardinia              | **Start here.** 1024 s, one BBH event                                                                                                                      |
| `noise/uncorrelated_gaussian/et_triangle_sardinia` | noise              | Triangle Sardinia              | 1 day, `ET_10_full_cryo_psd`                                                                                                                               |
| `noise/uncorrelated_gaussian/et_triangle_emr`      | noise              | Triangle EMR                   | 1 day, `ET_10_full_cryo_psd`                                                                                                                               |
| `noise/uncorrelated_gaussian/et_2l_aligned`        | noise              | 2L aligned                     | 1 day, `ET_15_full_cryo_psd`                                                                                                                               |
| `noise/uncorrelated_gaussian/et_2l_misaligned`     | noise              | 2L misaligned                  | 1 day, `ET_15_full_cryo_psd`                                                                                                                               |
| `noise/glitches/gengli/<network>/<e1\|e2\|e3>`     | glitches           | all four                       | One file **per detector**; blip glitches at 1/min. Needs `gengli`                                                                                          |
| `noise/glitches/deepextractor/<network>`           | glitches           | all four                       | One file **per network**; real O3 reconstructions in seven Gravity Spy classes at their O3 rates, written as **GWF**. Needs `gwmock[deepextractor]`        |
| `noise/glitches/deepextractor/et_triangle_and_2l`  | glitches           | Triangle Sardinia + 2L aligned | **Both designs in one file**: two models scoped with `detectors`, each with its own PSD; per-class power-law SNR tails. Needs `gwmock[deepextractor]`      |
| `noise/gapped_segments`                            | noise              | Triangle Sardinia              | Epochs advance by `duration + segment-gap`, so the frames are **discontiguous in GPS**; 32 x 1024 s segments at 256 s gaps, with a drifting `psd_schedule` |
| `signal/bbh/<network>`                             | signal             | all four                       | `IMRPhenomXPHM`, f<sub>min</sub> 10 Hz, every projection effect on                                                                                         |
| `signal/bbh/ligo_hl`                               | signal + noise     | LIGO H1, L1                    | 128 s, one BBH event; a PSD per detector with `psd_files` (O3 H1 and L1)                                                                                   |
| `signal/bns/<network>`                             | signal             | all four                       | `IMRPhenomPv2_NRTidalv2`, f<sub>min</sub> 20 Hz, every projection effect on. Cannot use `execution: batched` — ripple lacks this approximant               |
| `signal/sgwb/<network>`                            | background + noise | Triangle Sardinia, 2L aligned  | 16 s; signal written as **HDF5**, noise as GWF                                                                                                             |
| `signal/waveform_backend/ripple`                   | signal             | Triangle Sardinia              | Waveforms from **ripple** rather than LAL. Needs `gwmock[jax]`                                                                                             |
| `signal/execution/batched`                         | signal             | Triangle Sardinia              | A segment's events generated in one batched call. Needs `gwmock[jax]`; add `gwmock[cuda]` for a GPU                                                        |
| `signal/cw/et_triangle_sardinia`                   | signal             | Triangle Sardinia              | Continuous waves from a pulsar catalogue. Always-on, so every source is in every segment. Needs `gwmock[jax]` and LALPulsar ephemeris tables               |
| `mdc/et_triangle_and_2l`                           | signal + noise     | Triangle EMR + 2L misaligned   | **Twelve streams in one file**: a one-month ET data challenge, a job for a cluster ([README](mdc/et_triangle_and_2l/README.md))                            |

The `gengli` examples are per-detector rather than per-network because each
detector draws from its own glitch population file. The `deepextractor` ones are
per-network: the dataset is shared, so a network preset and one file cover a
whole geometry, and each interferometer still gets its own glitch realisation
from its own RNG stream. One glitch model carries one coloring `psd_file`, so a
file mixing the 10 km triangle and the 15 km 2L needs a model per design, each
scoped with `detectors` to that design's interferometers —
`deepextractor/et_triangle_and_2l` is that file, and it also draws each class's
SNR from its measured O3 power-law tail rather than pinning it to the median.

## The end-to-end test matrix

A **subset** of these examples is the end-to-end matrix: the configs driven
through the real CLI by the `e2e` test suite.

Those tests are excluded from the default run — they generate data — and run in
their own CI job, which installs the `sgwb`, `jax` and `deepextractor` extras.
`cuda` is deliberately left out there: the runner has no GPU, and its wheels are
multi-gigabyte. `deepextractor` is installed but its entry still skips — see
below. To run them yourself:

```bash
uv run pytest -m e2e --no-cov
```

The examples themselves are never edited. A test-time overlay
(`tests/e2e/overlay.py`) shortens each run and repoints its inputs at in-repo
files, so the examples stay realistic while the suite finishes in about two
minutes.

One entry is deliberately not run, and it is worth being clear about why. The
`deepextractor` entry draws from a 2.3 GB HuggingFace dataset, pinned to a
commit by the example's `revision`. The entry works — its overlay was exercised
against the real dataset — but that download dominates a job that otherwise
finishes in about two minutes, so CI skips it. To run it yourself, install the
extra, delete its line from `NOT_HERMETIC` in `tests/e2e/overlay.py`, and
generate its reference:

```bash
uv sync --group dev --extra deepextractor
GWMOCK_WRITE_E2E_REFERENCES=1 uv run pytest -m e2e --no-cov -k deepextractor
```

The dataset is fetched once and cached (`~/.cache/huggingface` by default,
`HF_HOME` to move it), so only the first run pays for it. With the cache warm
the entry runs with no network at all.

> **What is and is not checked.** Each entry is run and its output verified
> against the manifest the run itself records: every declared file present,
> every file decoding to finite samples, the right channels, and signal actually
> present where the span covers a population. Each entry is also run twice in
> separate processes and compared by content hash, so reproducibility is
> established.
>
> Each entry's output is also compared against **stored reference values** in
> `tests/e2e/references/` — an exact content hash per file, so a change of one
> sample fails. A failure is a prompt to look, not a verdict: the message
> reports which files moved, by how much, and whether any dependency version
> changed. If the change is harmless, regenerate and review the diff:
>
> ```bash
> GWMOCK_WRITE_E2E_REFERENCES=1 uv run pytest -m e2e --no-cov
> ```
>
> The exact comparison only applies on the same numerical stack the reference
> was generated on — system, architecture and Python version. On anything else,
> identical bits are not a fair thing to demand, so the recorded statistics are
> compared within a relative tolerance and the test **skips**, naming both
> environments. A skip there means "not exactly validated here", not
> "validated". Dependency versions are deliberately _not_ part of that check: a
> bump that changes a waveform is what these references exist to catch.
>
> The overlay shortens runs, which costs coverage worth naming: sampling
> frequency drops from 4096 Hz to 1024 Hz, moving the Nyquist frequency, and
> spans are cut, reducing segment counts. A defect appearing only at full rate
> or across many segments is out of scope here.

The subset is chosen to cover each distinct **code path** exactly once, not
every configuration. Where two examples differ only in values that flow through
the same code — four detector networks resolved by the same `Network` class, BBH
versus BNS both handled by `CBCSimulator` — one is enough, and unit tests are
what guarantee the others follow. That assumption is the reason the subset is
legitimate; if a change makes two examples take genuinely different paths, the
matrix needs a new entry.

| Label                                               | Code path it is intended to cover                                                                                                                                                                                                    |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `default_config`                                    | The blank template must run unedited; noise-only, single segment                                                                                                                                                                     |
| `noise/uncorrelated_gaussian/quick_start`           | Signal **and** noise in one run; CBC; GWF output                                                                                                                                                                                     |
| `noise/uncorrelated_gaussian/et_triangle_sardinia`  | Noise-only across **many** segments (chunking, per-segment seeds)                                                                                                                                                                    |
| `signal/bbh/et_triangle_sardinia`                   | Signal-only CBC; every projection effect; population loaded from file                                                                                                                                                                |
| `signal/sgwb/et_triangle_sardinia`                  | `StochasticBackgroundSimulator` — a different simulator class; **HDF5** output                                                                                                                                                       |
| `signal/waveform_backend/ripple`                    | A non-default waveform library resolved from config. Needs `ripplegw`                                                                                                                                                                |
| `signal/execution/batched`                          | `execution: batched` — one batched call per segment, converted back to per-event chunks. Needs `ripplegw`                                                                                                                            |
| `signal/bbh/ligo_hl`                                | Detectors resolved from LALSuite's built-in table rather than an ET preset; a separate PSD per detector through `psd_files`                                                                                                          |
| `signal/cw/et_triangle_sardinia`                    | The continuous-wave branch of `_simulate`; multi-segment, since one segment cannot distinguish it                                                                                                                                    |
| `noise/glitches/deepextractor/et_triangle_sardinia` | **Not run** — glitch injection from real reconstructions: Poisson process per interferometer, per-class rate draw, SNR-calibrated coloring, network preset on the noise side. Works, but needs a 2.3 GB dataset CI declines to fetch |
| `noise/glitches/gengli/et_triangle_sardinia/e1`     | **Not run** — glitch injection, blocked on `gengli` and a local glitch fixture                                                                                                                                                       |

Deliberately excluded, with the reason:

- **The other three networks**, for every category — same `Network` code,
  different numbers.
- **BNS**, because `resolve_simulator_backend` returns the same `CBCSimulator`
  for `bbh` and `bns`; they differ in waveform model and tidal parameters, which
  unit tests own. BNS is also the expensive case: its inspiral is roughly 160 s
  at 20 Hz, so it cannot be shortened to a test-sized segment without truncating
  the chirp and simulating something physically wrong.
- **`e2`/`e3` glitch files**, which differ only in the population file they
  read.

The tests will **not** edit these files. Durations, sample counts and input
paths are to be reduced by a test-time overlay, so the examples stay realistic
as examples while the suite stays fast. Changing an example will still change
what the suite runs — that is the point — but shortening one for the tests'
benefit should never be necessary.

Adding a new example is free: the label is derived from the directory path. Add
it to the table above. Add it to the matrix only if it reaches code no listed
entry does.
