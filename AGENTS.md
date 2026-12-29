# Repository Guidelines

## Project Structure

Semblance simulates game characters in Python and C++20. Keep `Character` as the main API.
The game chooses which action to execute and when to supply feedback.

- `src/semblance/` contains the dependency-free Python runtime, snapshot codecs and online
  learners in `learning/`.
- `native/include/semblance/semblance.hpp` is the public SDK header. Implement behavior in
  `native/src/` and keep Python conversions and ownership handling in `native/python/`.
- `evaluation/` holds research studies, frozen protocols and generated reports.
- `examples/` and `tests/consumer/` demonstrate Python and SDK usage. Performance benchmarks
  live in `benchmarks/` and README images in `.github/assets/`.

## Build and Run

Run commands from the repository root in a Python 3.12+ virtual environment. Use pip 25.1+
for dependency groups. Native builds require CMake 3.22+ on your PATH and a C++20 compiler.

- `python -m pip install -e . --group dev` installs the editable package and development tools.
- `python examples/harbor.py` replays the harbor scenario. Add `--play` for interactive input.
- `python -I scripts/build.py --test --bindings` builds and tests both wheels, runs CTest,
  compares Python and C++ results and checks the relocated SDK.

## Coding Style

Use four spaces for Python and C++, two for YAML and CMake. Keep lines within 100 columns.
Use `PascalCase` for types and `snake_case` for functions and variables. Run `ruff format` and
`ruff check` on Python files. Format C++ sources and headers with `clang-format -i`.

## Testing and Research

Name Python test files `test_*.py` and test methods `test_*`.
Run `python -m unittest discover -s tests/python` for runtime tests. Cover shared behavior in
`tests/native/` and `tests/parity/` too. Check that invalid input leaves state unchanged,
tied actions retain input order and historical snapshots still restore.

Install research dependencies with `python -m pip install --group research`. Set `PYTHONPATH=src`
and `OPENBLAS_NUM_THREADS=1`, then run `python -m unittest discover -s tests/research` with zero
skips. Keep raw data outside the repository. Regenerate affected reports through the evaluation
pipelines. Never edit recorded hashes manually.

## Commits and Pull Requests

Use an imperative subject without a trailing period, such as `Add persistent character goals`.
Target `main`. Explain the behavior change, link related issues and list the checks you ran.
Flag snapshot or API compatibility changes. Keep the version in the root `pyproject.toml`.
For release changes, run
`python -I tests/packaging/test_release.py` to simulate publication locally.
