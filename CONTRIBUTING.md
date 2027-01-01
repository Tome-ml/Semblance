# Contributing to Semblance

To report a bug, [open an issue](https://github.com/Tome-ml/Semblance/issues) with your
Semblance version and a small example that reproduces the problem. Describe what you
expected and what happened. Report suspected vulnerabilities [privately](SECURITY.md).

Before starting a large change to a public API or saved state, discuss it in an issue.
A sample call or a save from an earlier release helps reviewers check compatibility.

## Local setup

Use a Python 3.12+ virtual environment with pip 25.1 or later. Install the development
tools from the repository root.

```sh
python -m pip install -e . --group dev
```

Native builds require CMake 3.22+ and a C++20 compiler. The
[Godot guide](integrations/godot/README.md#building-from-source) covers building the addon.
Use the [existing benchmarks](benchmarks/README.md) to measure performance changes.

## Finding the implementation

Start with the [design guide](DESIGN.md) for the model assumptions and save formats.

In [`src/semblance/`](src/semblance/), `__init__.py` selects the public exports.
Keep standalone learners in `learning/`. Use `agent.py` for host-defined state and
`ranking.py` for host utilities.

[`Character`](src/semblance/character.py) applies experiences. `appraisal.py` interprets
them using personality and prior evidence. For action scoring, `actions.py` uses the
tendencies from `decisions.py`. `batch.py` evaluates requests across characters.

Keep [the SDK header](native/include/semblance/semblance.hpp) stable for
`Semblance::semblance` consumers. Private headers belong in `native/src/`. Handle
Python object ownership in `native/python/`. Keep engine code and export fixtures in
[`integrations/godot/`](integrations/godot/).

Standalone learning must work without importing character modules. Before moving a
Python type, check historical pickles and imports under `evaluation/`. For example,
existing saves refer to `ActionScore` through `semblance.decisions`.

## Changes and regression tests

Match the surrounding code. Indent Python and C++ with four spaces and CMake and YAML
with two. Limit lines to 100 columns. Use `PascalCase` for types and `snake_case` for
functions and variables. Run `clang-format -i` on native files you change.

Include a regression test that reproduces the bug you're fixing. If the change affects
both backends, cover it in `tests/python/` and `tests/native/`. When both backends must
reach the same decision, add a case to `tests/parity/` and compare numeric results using
the existing tolerances.

If you change snapshots, load an earlier save and compare the next update in both
backends. Preserve field order in public C++ aggregates for positional callers.

## Checks

Run the Python formatter and linter in check mode before the regression suite.

```sh
ruff format --check .
ruff check .
python -m unittest discover -s tests/python
```

If you changed native code or shared behavior, build both wheels and test the SDK after relocation.

```sh
python -I scripts/build.py --test --bindings
```

On Windows, pass your installed Visual Studio generator to `--generator` if it differs
from the bindings' default of `Visual Studio 17 2022`.

Set the package version only in the root [`pyproject.toml`](pyproject.toml).
For release changes, simulate publication locally with `python -I tests/packaging/test_release.py`.

You can check an installed SDK without rebuilding it. Point the standalone consumer at the
SDK's installation prefix. Rebuild the consumer whenever you change toolchains or SDK versions.

```sh
cmake -S tests/consumer -B build/consumer -DCMAKE_PREFIX_PATH=/path/sdk -DCMAKE_BUILD_TYPE=Release
cmake --build build/consumer --config Release
ctest --test-dir build/consumer -C Release --output-on-failure
```

For research changes, install the dependencies with `python -m pip install --group research`.
Set `PYTHONPATH=src` and `OPENBLAS_NUM_THREADS=1` before running
`python -m unittest discover -s tests/research`. Check that the suite passes without skips.

Keep raw data out of Git. A source hash mismatch means the checkout differs from
the recorded evaluation. Compare the files with the revision that produced the report.
Preserve the [dataset provenance](evaluation/provenance.json) and frozen protocols.
Regenerate reports through the evaluation scripts without editing recorded hashes.

## Pull requests

Target `main` and keep each pull request focused on one change. Use an imperative commit
subject without a trailing period, such as `Preserve action order when scores tie`.

Explain what changes for users and link any related issue. List the checks you ran and
flag any compatibility risks for existing integrations or saved characters.
