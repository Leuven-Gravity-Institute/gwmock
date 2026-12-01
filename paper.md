---
title: 'gwmock: A composable Python ecosystem for gravitational-wave mock data challenges'
tags:
    - gravitational waves
    - mock data challenge
    - Einstein Telescope
    - simulation
    - Python
authors:
    - name: Isaac C. F. Wong
      orcid: 0000-0003-2166-0027
      corresponding: true
      affiliation: [1, 3]
    - name: Francesco Cireddu
      orcid: 0009-0002-7074-4278
      affiliation: [2, 3]
    - name: Robin Chan
      orcid: 0009-0004-1594-7501
      affiliation: [4, 5]
    - name: Hanna Stróżyk
      orcid: 0009-0006-5803-1119
      affiliation: [6]
    - name: Justin Janquart
      orcid: 0000-0003-2888-7152
      affiliation: [4, 7]
affiliations:
    - index: 1
      name: KU Leuven, Department of Electrical Engineering (ESAT), STADIUS Center for Dynamical Systems, Signal Processing and Data Analytics, B-3001 Leuven, Belgium
      ror: 05f950310
    - index: 2
      name: Department of Physics and Astronomy, Laboratory for Semiconductor Physics, KU Leuven, B-3001 Leuven, Belgium
      ror: 05f950310
    - index: 3
      name: Leuven Gravity Institute, KU Leuven, Celestijnenlaan 200D box 2415, 3001 Leuven, Belgium
      ror: 05f950310
    - index: 4
      name: Royal Observatory of Belgium, Avenue Circulaire, 3, 1180 Uccle, Belgium
      ror: 00hjks330
    - index: 5
      name: Department of Physics \& Astronomy, Ghent University, Proeftuinstraat 86, 9000 Ghent, Belgium
      ror: 00cv9y106
    - index: 6
      name: University of Warsaw, Faculty of Physics, Pasteura 5, 02-093 Warsaw, Poland
      ror: 039bjqg32
    - index: 7
      name: Centre for Cosmology, Particle Physics and Phenomenology - CP3, Université Catholique de Louvain, Louvain-La-Neuve, B-1348, Belgium
      ror: 02495e989
date: 21 June 2026
bibliography: paper.bib
---

# Summary

Gravitational-wave (GW) observatories validate their analysis software on _mock data challenges_ (MDCs): synthetic detector data containing a known population of injected signals, used to test detection and inference pipelines before they are applied to real observations. Building an MDC requires three ingredients that are usually maintained by separate tools — a population of astrophysical sources, the detector-frame signals those sources produce, and the instrumental noise they are embedded in — assembled reproducibly across a detector network.

`gwmock` is an open-source Python ecosystem that makes this assembly modular and reproducible. It is not tied to one detector or one data challenge. The current release simulates networks of ground-based detectors, including next-generation observatories such as the Einstein Telescope [@10.1088/0264-9381/27/19/194002; @1912.02622; @2503.12263], where catalogue-scale, multi-detector simulation is a routine requirement; support for space-based detectors such as the Laser Interferometer Space Antenna (LISA) is planned. The ecosystem consists of six packages (\autoref{fig:architecture}). `gwmock-pop` supplies the source population: it draws from published catalogues, loads user files or Zenodo records, converts population-synthesis output, or samples source parameters from user-specified probability distributions. `gwmock-signal` turns compact-binary, burst, continuous-wave, and stochastic-background sources into the strain each detector records, through interchangeable waveform backends, one of which generates many events at once on a graphics processing unit (GPU; see Software design). `gwmock-noise` synthesises colored, correlated instrumental noise with spectral lines and detector glitches. `gwmock` orchestrates these three stages into complete MDC datasets, driven by a single YAML configuration and written as HDF5 files or as frame files in GWF, the frame format that gravitational-wave observatories use to store detector data. `gwmock-data` is the shared data layer that `gwmock` and the three stage packages depend on: the time-series and multi-detector strain types that carry strain data, and their HDF5 input and output. `gwmock-benchmark` is not part of the generation chain but checks it: it tracks how closely the accelerated backends agree with established reference codes, and how fast they run across hardware.

# Statement of need

Preparing for next-generation detectors means simulating far more data, and far more often, than current pipelines were designed for. The Einstein Telescope is expected to observe $\mathcal{O}(10^5)$ compact-binary coalescences per year [@2503.12263], so MDCs must scale from a handful of injections to full catalogues, span a network of detectors, and be regenerated whenever priors, waveform models, or detector configurations change. In practice researchers stitch this together from general-purpose libraries with bespoke scripts, which makes simulation campaigns hard to reproduce and slow to iterate.

The community already has mature components: `LALSuite` [@lalsuite], the reference library for waveforms and detector data analysis; `PyCBC` [@1508.02357], a toolkit for compact-binary searches, parameter estimation, data handling, and signal injection; `bilby` [@1811.02042] for Bayesian inference; `gwpopulation` [@2409.14143] for inferring population properties from observed events; and `GWpy` [@10.1016/j.softx.2021.100657] for detector data handling. What has been missing is a thin, reproducible forward layer that composes these pieces specifically for MDC generation: one that keeps population, signal, and noise as independently swappable stages, exposes a single configuration surface, records rich, serialisable metadata that ties each catalogue to its configuration and software provenance, and can exploit modern accelerators for catalogue-scale runs without locking users into a single waveform implementation. `gwmock` fills that gap with a configuration-driven orchestrator that produces detector-frame datasets for whole networks, a task the inference-oriented stack does not cover, while remaining open to third-party population, signal, and noise backends through public protocols. Its users are GW data analysts and pipeline developers who need reproducible, network-wide, catalogue-scale synthetic data with traceable provenance, such as those preparing the Einstein Telescope MDCs.

# State of the field

`gwmock-signal` does not reimplement waveform physics; it wraps existing generators — `LALSuite` (the default and production reference) [@lalsuite], `PyCBC` [@1508.02357], and `ripple` [@2302.05329] — behind one stable interface, and adds a GPU-batched assembly path for on-device, catalogue-scale generation when `ripple`'s JAX waveforms are selected. This complements those libraries rather than competing with them: the value added is the uniform interface and that JAX-only batched path, validated against the `LALSuite` reference.

`gwmock-pop` is, by design, the forward counterpart to `gwpopulation` [@2409.14143]: where `gwpopulation` infers population hyper-parameters from observed events, `gwmock-pop` provides the source catalogue an MDC injects. It draws from published population catalogues, loads user-supplied catalogues from local files or Zenodo records, and converts population-synthesis output into catalogues; it can also draw synthetic catalogues from configurable priors through a graph-driven sampler that lets users declare arbitrary parameter-dependency structures in YAML/TOML, with presets reflecting recent observed populations [@2508.18083].

# Software design

The ecosystem is layered (\autoref{fig:architecture}): the stages do not require one another, interact only through public interfaces (typed protocols that any implementation can satisfy), and share one data layer, so components can be replaced independently.

![The `gwmock` packages and how data flows between them. A YAML configuration drives `gwmock`, which runs the population, signal, and noise stages, injects the signals into the noise, and writes the dataset. Each box lists the stage's inputs and outputs. `gwmock`, `gwmock-pop`, `gwmock-signal`, and `gwmock-noise` depend on `gwmock-data`; `gwmock-benchmark` measures the `gwmock-signal` backends.\label{fig:architecture}](figures/architecture.png)

- **`gwmock-data`** holds the types the stages exchange — a uniformly sampled time series whose samples may be NumPy or JAX arrays (and stay on the GPU), multi-detector strain stacks, and sampling grids — together with the band-limited resampling kernel used to place and inject signals at sub-sample offsets, and GWpy-compatible HDF5 input and output that needs neither h5py nor GWpy. It was extracted from code previously duplicated across the stages, so each shared operation is defined once and the packages agree on it by construction; the trade-off is a common dependency that every stage must track.
- **`gwmock-pop`** can build a population in four ways. Catalogue loaders read comma-separated values (CSV) or HDF5 population files from a local path, or fetch and cache them from web servers, Amazon S3 storage, or Zenodo, mapping columns to canonical parameters and recording each file's checksum for provenance. Published population products, such as the Einstein Telescope design-comparison catalogues and those of @2607.27311, are pinned by checksum and drawn with a seeded Poisson count per source class. A synthesis module turns population-synthesis runs, such as those of `SEVN` [@2211.11774], into merger-rate densities and catalogues using the convolution of `cosmoRate` [@2004.09533; @2009.03911]. These three yield realistic populations. For controlled studies, a `GraphSimulator` compiles a declarative parameter graph into a topologically ordered sampling pipeline executed with JAX, alongside ready-made simulators for binary black holes, binary neutron stars, and neutron star–black hole binaries, plus mixture and Poisson-rate composition. The design trade-off for the sampler is a declarative graph over free-form Python: it costs some expressiveness but buys validation without execution, serialisable provenance, and reproducibility.
- **`gwmock-signal`** defines a stable simulator boundary (`GWSimulator`) that returns per-detector strain, and a backend abstraction over `LALSuite`/`PyCBC`/`ripple`. Its central trade-off is a serial, full-coverage oracle on the central processing unit (CPU) versus a GPU-batched path covering fewer waveform models: the batched simulator generates many events on a shared frequency grid via `jax.vmap` and projects them with a JAX-native antenna response, while the CPU backend remains the correctness reference. Beyond compact binaries, it simulates burst, continuous-wave, and stochastic-background signals, and its detector projection includes Earth rotation, finite-arm response, and solar-system time delays, which matter for the long-duration signals seen by next-generation detectors.
- **`gwmock-noise`** synthesises detector noise — colored and correlated Gaussian noise drawn from power and cross spectral densities (PSDs and CSDs), spectral lines, Schumann-resonance correlated magnetic noise, non-stationary noise from time-varying PSDs, real detector noise retrieved from the Gravitational Wave Open Science Center (GWOSC) [@2302.03676], and transient glitches, including _blip_ glitches generated by a generative adversarial network via `gengli` [@2203.06494] and real-life glitches based on data from the third LIGO–Virgo–KAGRA observing run (O3) obtained via `DeepExtractor` [@2501.18423] — and ships Einstein Telescope noise-curve presets. A duty-cycle model of lock losses and scheduled maintenance interrupts the data stream the way real observing runs do. It exposes a streaming interface that continues noise statefully across segment boundaries; the trade-off is that stateful streaming complicates naive parallelisation but is what lets long, contiguous MDC runs avoid discontinuities at chunk edges.
- **`gwmock`** binds the stages through adapters that satisfy runtime-checkable protocols (`GWPopSimulator`, `GWSimulator`, `NoiseSimulator`), resolving backends from built-in aliases, entry points, or `module:Class` strings. The trade-off — runtime protocol checking over static typing — admits duck-typed third-party backends at the cost of deferring some errors to load time. It writes HDF5 or GWF output with embedded provenance metadata and detector state vectors from the duty-cycle model, generates Slurm and HTCondor jobs for cluster-scale campaigns, and publishes finished datasets to Zenodo.
- **`gwmock-benchmark`** keeps benchmark tooling, results, and figures out of the scientific packages. Contributors submit tiny, metrics-only JSON records with full hardware/version provenance; a docs pipeline regenerates all figures and tables, and the dataset is republished as a versioned, static JSON data application programming interface (API).

# Research impact statement

The ecosystem's near-term significance rests on concrete, reproducible evidence rather than adoption claims. Its accelerated, GPU-batched generation path is held to the `LALSuite` reference by a recorded consistency suite, keeping catalogue-scale MDC generation trustworthy enough to build analyses on. Rather than freezing such numbers into this paper, `gwmock-benchmark` provides a public platform that records consistency and performance results across backends, hardware, and package versions and republishes them as a versioned static data API, so they remain independently verifiable and reproducible over time. The packages are released on PyPI with archival DOIs on Zenodo, documented user guides, and continuous integration, and are positioned as general simulation infrastructure for mock data challenges, with the Einstein Telescope MDCs as their first application.

# Author contributions

I.C.F.W. designed and implemented the software, including functionality beyond the requirements of the first Einstein Telescope mock data challenge (MDC-1). F.C. contributed the detector model and its configurations, colored and correlated noise generation, the glitch simulator built on `gengli`, the command-line interface, binary neutron star and neutron star–black hole populations, signal-to-noise ratio computation, and fixes across the orchestrator and the stages. R.C. implemented the `DeepExtractor` glitch model in `gwmock-noise`. H.S. helped coordinate the continuous-wave component of the Einstein Telescope MDC, guiding the continuous-wave support in `gwmock`; H.S. also documented continuous-wave signal generation in `gwmock-signal` and contributed performance results to `gwmock-benchmark`. J.J. defined the requirements `gwmock` had to meet for MDC-1.

# AI usage disclosure

Generative AI tools were used in developing the software and in preparing this paper: the agentic coding assistants Claude Code (Anthropic; version 2.1.330) with Claude Opus 5.5 models, and Codex (OpenAI; codex-cli version 0.171.0) with GPT-6.1 Sol models. The tools were updated continuously during development (2025–2026); the versions given are those current at submission. Across the six packages they were used for code generation, refactoring, test scaffolding, and documentation; for this paper they were used for editorial review and revision: suggesting wording, structure, and cuts, and checking references against their sources. All AI-assisted contributions were reviewed by the authors and verified through the project's own safeguards: unit tests enforced on every pull request through GitHub Actions, property-based tests for sampling contracts, slower end-to-end tests that validate complete generation workflows, and — for the accelerated waveform path — quantitative consistency checks against the `LALSuite` reference implementation maintained in `gwmock-benchmark`. Architectural decisions, the protocol design, the scientific validation strategy, and the claims made in this paper are the authors' own.

# Acknowledgements

We thank the chairs of the Einstein Telescope Data Analysis Platform division (Division 10), Filippo Santoliquido, Anuradha Samajdar, and Tito Dal Canton, for motivating this work, and Sumit Kumar, Luca Negri, and Harsh Narola for early contributions to glitch prototyping and population input and output. We thank Chris Van Den Broeck, Tjonnie Li, Soumen Roy, and Milan Wils for discussions of the features this work requires. We thank the Einstein Telescope Collaboration's internal reviewer for a careful reading of the manuscript and comments that improved it. We acknowledge the developers of `LALSuite` [@lalsuite], `PyCBC` [@1508.02357], `GWpy` [@10.1016/j.softx.2021.100657], `ripple` [@2302.05329], `JAX` [@jax], and `gengli` [@2203.06494], on which this ecosystem builds.

I.C.F.W. and F.C. are supported by the Research Foundation Flanders (FWO) research project G086722N and FWO International Research Infrastructure (IRI) projects I002123N and I000725N. R.C. is supported by the Royal Observatory of Belgium, Fonds Wetenschappelijk Onderzoek (FWO) research project G0A5E24N, and FWO International Research Infrastructure (IRI) project I000725N. J.J. acknowledges support from the Fonds de la Recherche Scientifique (FNRS) and the Royal Observatory of Belgium. The funding sources had no involvement in the work beyond financial support.

The authors declare no competing interests.

# References
