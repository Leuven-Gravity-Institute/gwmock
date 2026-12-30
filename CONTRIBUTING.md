# Contributing to gwmock

🎉 Thank you for your interest in contributing to gwmock! 🌌📊 Your ideas,
fixes, and improvements are welcome and appreciated as we work to enhance this
package for generating simulated gravitational-wave (GW) data.

Whether you’re fixing a typo, reporting a bug, suggesting a feature, or
submitting a merge request—this guide will help you get started.

## How to Contribute

<!-- prettier-ignore-start -->

1. Open an Issue

    - Have a question, bug report, or feature suggestion?
    [Open an issue](https://github.com/Leuven-Gravity-Institute/gwmock/issues/new) and describe your idea clearly,
    including its relevance to generating simulated GW data.
    - Check for existing issues before opening a new one.

2. Fork and Clone the Repository

    ```shell
    git clone <GIT URL of your forked repository>
    cd gwmock
    ```

3. Set Up Your Environment

    We recommend using `uv` to manage virtual environments for installing gwmock.

    If you don't have `uv` installed, you can install it with pip. See the project pages for more details:

    - Install via pip: `pip install --upgrade pip && pip install uv`
    - Project pages: [uv on PyPI](https://pypi.org/project/uv/) | [uv on GitHub](https://github.com/astral-sh/uv)
    - Full documentation and usage guide: [uv docs](https://docs.astral.sh/uv/)

    ```shell
    uv venv
    source .venv/bin/activate # on Windows: .venv\Scripts\activate
    uv sync --group dev
    ```

4. Set Up Prek Hooks

    We use **prek** to ensure code quality and consistency.
    After installing Python dependencies, install the Git hooks:

    ```shell
    uv run prek install
    ```

    This ensures automatic checks for code formatting, linting, and hygiene on every commit.

5. Create a New Branch

    Give it a meaningful name like fix-gw-signal-generation or feature-add-noise-model.

6. Make Changes

    - Write clear, concise, and well-documented code, ensuring it aligns with the goal of generating simulated GW data.
    - **Follow PEP 8 style conventions strictly**—linting rules are enforced via prek and in CI/CD.
    - Add or update unit tests, especially for GW signal generation and noise simulation, when applicable.
    - Physics changes should target the relevant subpackage repository (`gwmock-signal`, `gwmock-noise`, or `gwmock-pop`); keep gwmock changes focused on adapters, orchestration, and docs.
    - **Keep changes atomic and focused**: one type of change per commit (e.g., do not mix refactoring with feature addition).

7. Run Tests

    Ensure that all tests pass before opening a merge request:

    ```shell
    uv run pytest
    ```

    Types are checked with [pyright](https://microsoft.github.io/pyright/), in CI for every pull
    request and by a commit hook:

    ```shell
    uv run --isolated --frozen --python 3.13 --extra pycbc pyright
    ```

    The check needs PyCBC installed, or the types that come from it go unchecked, so this command
    gives it an environment of its own with Python 3.13, whichever Python you use. If PyCBC does not
    install on your machine, skip the hook with `SKIP=pyright git commit ...` and leave the check to
    CI.

    Every file must pass pyright's default mode. The files listed under `strict` in `[tool.pyright]`
    (`pyproject.toml`) must also pass its strict mode. Add new files to that list where they can pass
    it; taking a file off the list has to be declared (see `suiteguard (spec)` below).

    The parts of the package are in layers, and each imports only from the layers below its own: the
    command line at the top, the adapters in the middle, `gwmock.utils` near the bottom. The modules
    of `gwmock.cli` and the parts of `gwmock.cli.orchestration` have layers of their own. A commit hook
    checks this with [import-linter](https://import-linter.readthedocs.io/), and pre-commit.ci
    runs it for every pull request:

    ```shell
    uv run prek run import-linter --all-files
    ```

    The layers are under `[tool.importlinter]` in `pyproject.toml`. Move code that two layers need to
    the lower one rather than adding an exception; a changed layer has to be declared (see
    `suiteguard (spec)` below). The check reads import statements, so it does not see a module that is
    loaded by its name, and it says nothing about the order of the modules inside `gwmock.cli.utils`.
    It skips a folder without an `__init__.py` and compiled modules; `tests/test_source_tree.py` fails
    on them.

    Mutation testing checks that the tests actually fail when the code is wrong. It mutates a copy of
    the source under `mutants/` and is much slower than the unit suite, so run it on the code you
    touched rather than the whole package:

    ```shell
    uv run mutmut run                     # whole package
    uv run mutmut results                 # list surviving mutants
    uv run mutmut show <mutant-name>      # diff of one survivor
    uv run mutmut browse                  # interactive results browser

    # `run` also takes mutant-name globs, so a single module can be targeted; names are the
    # dotted module path plus the mutated function, as printed by `mutmut results`.
    uv run mutmut run 'gwmock.cli.main.*'
    ```

    A surviving mutant is a change to the source that no test noticed. Either add the test that
    catches it, or convince yourself the mutant is equivalent to the original.

    Two of the verdicts are weaker than they look, and `tests/conftest.py` has a guard rail for
    each. `timeout` means mutmut's own wall-clock limit expired, so no test asserted anything --
    the limit is derived from the _instrumented_ stats run and can be minutes, and a single mutant
    that never returns holds a worker for all of it. `segfault` covers the `SIGKILL` the kernel
    sends a process that exhausts memory as well as an actual `SIGSEGV`, which is a very different
    diagnosis. So, while a mutant is under test and only then, the suite:

    - fails the running test if it produces no result within ten seconds;
    - caps how much address space the worker may add, so a mutant that allocates without bound
      fails with `MemoryError` rather than being killed by the kernel -- taking whatever else is
      running on the machine with it;
    - appends every firing to `mutants/mutation-guard.log`, so a kill that only happened because
      the code stopped returning stays distinguishable from one an assertion made.

    Both budgets are settable, and `0` switches either off:
    `GWMOCK_MUTATION_TEST_TIMEOUT` (seconds per test) and
    `GWMOCK_MUTATION_MEMORY_HEADROOM_GB`.

    Every test also runs in a working directory of its own. mutmut runs one worker per core and
    they all share `mutants/` as their working directory, so anything the code under test resolves
    against a relative path -- `.gwmock_checkpoints/` for a simulation, the current directory for a
    download -- collides between workers and makes unrelated mutants look caught.

    A fourth thing the harness does needs no verdict of its own, because it removes a failure
    that reaches no test at all. mutmut runs the suite in its own process before it tests
    anything, then `fork()`s one worker per mutant out of that same interpreter; a worker forked
    from a process that has already started a native thread pool inherits its mutexes held by
    threads that no longer exist, and blocks forever on the first one it needs. Neither budget
    above can fire, because the block is inside a lock acquisition rather than in bytecode.
    Disabling tqdm's monitor thread removes one such lock and was measured not to be enough --
    the same mutants still hung with the Eigen, OpenMP and BLAS thread counts all pinned to one.
    So `tests/mutmut_fork_safety.py` gives the worker a process that inherited nothing: it
    `exec`s a fresh interpreter, at a cost of a few seconds of imports per mutant. Set
    `GWMOCK_MUTMUT_FORK_SAFE_WORKERS=0` to go back to mutmut's own in-process workers -- useful
    for measuring the difference, not for a run whose numbers you intend to quote.

    A pull request is also judged by [suiteguard](https://github.com/isaac-cf-wong/suiteguard),
    with the rules and the tests as they are on `main` (`.github/workflows/suiteguard.yml`; settings
    under `[tool.suiteguard]` in `pyproject.toml`). It has three checks:

    - **suiteguard (base-tests)** runs `main`'s copy of `tests/` against the pull request's code,
      plus any test files the pull request adds. Every test that passes on `main` must also pass
      against the pull request; being skipped or not running at all counts as a failure. Editing or
      deleting a test in the pull request therefore does not change the tests that judge it, and a
      `conftest.py` added by the pull request is not used.
    - **suiteguard (coverage)** runs the pull request's own tests and compares each source file's
      line and branch coverage with its entry in `tests/coverage_baseline.json`. The coverage must
      equal the entry: a file whose coverage fell fails, and a file whose coverage rose needs its
      entry raised in the same pull request, so that the gain is kept. A new source file needs at
      least 95% line and branch coverage. A run in which any test fails fails the check. When it
      fails, its log shows the baseline it measured.
    - **suiteguard (spec)** compares the pull request with `main` and lists the ways it finds in which
      it weakens the checks: a removed test or assertion, an added skip, a loosened tolerance, a
      changed checker setting, and so on. Any change to the code of a Python file that is already in
      `tests/e2e/` counts too, since the other two checks do not run the end-to-end tests. Each must
      be declared in the spec-change record (`tests/spec_changes.toml`), in a pull request that
      changes no code. Three kinds of change may come with code once they are
      declared, since they often cannot be split from it: an added suppression comment (such as
      `# noqa`), an added skip, and a changed end-to-end reference
      (`tests/e2e/references/*.json`; `examples/README.md` says how to write them).

    To change behaviour that existing tests pin down, use two pull requests:

    1. A pull request that changes no code under `src/` (comments aside): it loosens or removes the
       assertions or tests that pin the old behaviour, and adds one entry per change, with its
       reason, to the spec-change record. If that lowers the coverage of a source file, lower its
       entry in `tests/coverage_baseline.json` too, and declare that as well.
    2. A pull request that changes the code and adds tests for the new behaviour.

    An entry names the item exactly as the check prints it, and entries already on `main` are never
    edited or removed:

    ```toml
    [[change]]
    item = "assert-removed: tests/test_strain_schema.py::test_name"
    reason = "Why the assertion no longer holds, and which test pins the new rule."
    ```

    The reference of the [spec check](https://isaac-cf-wong.com/suiteguard/api/spec_check/) describes
    every kind of item, how changed calls and their tolerances are compared, and what the check
    cannot see.

    Marking an existing test `integration`, `e2e` or `pipelines` takes it out of the default run, so
    it has to be declared too. The checks do not run the tests with those marks.

    You can run the checks locally, with `main` merged into your branch. These commands put a copy of
    `main` and their results in a new temporary directory:

    ```shell
    work=$(mktemp -d)
    git clone --quiet --branch main https://github.com/Leuven-Gravity-Institute/gwmock.git "$work/main"
    uvx suiteguard@0.5.0 spec --base "$work/main" --head .
    UV_PYTHON=3.13 uvx suiteguard@0.5.0 base-tests --base "$work/main" --head . --work "$work/base-tests"
    UV_PYTHON=3.13 uvx suiteguard@0.5.0 coverage check --base "$work/main" --head . --work "$work/coverage"
    ```

    To write the coverage baseline for your branch, which also adds the entries of new source files:

    ```shell
    UV_PYTHON=3.13 uvx suiteguard@0.5.0 coverage update
    ```

    This measures with the pytest and coverage settings of your branch, while the check uses those of
    `main`. If your branch changes them, take the baseline that the check prints when it fails.

8. Open a Pull Request

    Clearly describe the motivation and scope of your change, especially how it impacts GW data simulation.
    Link it to the relevant issue if applicable. Ensure the title of the pull request follow the guidelines in
    "Commit Message Guidelines" below.

<!-- prettier-ignore-end -->

## Commit Message Guidelines

**Why this matters:** Our changelog is automatically generated from commit
messages using git-cliff. Commit messages must follow the Conventional Commits
format and adhere to strict rules. Since we use squash commits, the pull request
title will automatically become the commit message on the main branch.

### Rules

<!-- prettier-ignore-start -->

1. **One type of change per pull request**

    - Do not mix different types of changes (e.g., bug fixes, features, refactoring) in a single pull request.
    - Example: if you refactor code AND add a feature, make two separate pull requests.

2. **Descriptive and meaningful messages**

    - Describe _what_ changed and _why_, not just _what_ was edited.
    - Avoid vague messages like "fix bug" or "update code"; instead use "fix: prevent signal saturation in noise
    simulation" or "feat: add support for multi-detector frame merging".

3. **Follow Conventional Commits format**

    - All pull request titles must follow the [Conventional Commits](https://www.conventionalcommits.org/) standard.
    - Format: `<type>(<scope>): <subject>`
    - Allowed types:
        - build: Changes that affect the build system or external dependencies
        - ci: Changes to our CI configuration files and scripts
        - docs: Documentation only changes
        - feat: A new feature
        - fix: A bug fix
        - perf: A code change that improves performance
        - refactor: A code change that neither fixes a bug nor adds a feature
        - style: Changes that do not affect the meaning of the code (white-space, formatting, missing semi-colons, etc.)
        - test: Adding missing tests or correcting existing tests
    - Example:

        ```text
        feat(signal): add BBH waveform generation for aligned-spin systems

        This commit introduces support for aligned-spin binary black hole
        waveforms using PyCBC, enabling more realistic simulations.
        ```

    - Semantic pull request will validate your message format automatically.

<!-- prettier-ignore-end -->

### Examples

✅ **Good pull request titles:**

```text
feat(noise): Implement colored noise with PSD shaping
fix(cli): Resolve frame file path resolution on Windows
docs(metadata): Clarify metadata JSON schema in README
test(validate): Add edge case tests for boundary conditions
refactor(simulator): Simplify noise factory registration
```

❌ **Bad pull request titles:**

```text
fixed stuff
wip: many changes
update code
more fixes (no type/scope)
```

## 💡 Tips

- Be kind and constructive in your communication.
- Keep PRs focused and atomic—smaller changes are easier to review.
- Document new features and update existing docs, especially for new GW
  simulation parameters or methods.
- Tag your PR with relevant labels if you can (e.g., `bug`, `enhancement`,
  `documentation`).

## Licensing

By contributing, you agree that your contributions will be licensed under the
same terms as the project: **GPL-3.0-or-later** (see the repository `LICENSE`
file).

---

Thanks again for being part of the gwmock community and helping advance
gravitational-wave research!

---
