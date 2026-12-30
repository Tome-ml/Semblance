# Repository guidelines

## Project structure

Keep `Character` as the main API for character simulation. Both backends must honor the same
public contracts. The host game controls gameplay and decides when to update each character.

- The Python runtime in `src/semblance/` includes the snapshot codecs and must work without
  external dependencies. Put online learners in `src/semblance/learning/`.
- `native/include/semblance/semblance.hpp` is the public SDK header. Implement simulation
  behavior in `native/src/`. Handle Python conversions and object ownership in `native/python/`.
- Keep the native runtime independent of game engines. Confine optional engine dependencies
  to `integrations/<engine>/` and call the public SDK to avoid duplicating simulation logic.
- Godot resources store configuration. Each character owns its live state. Install the addon
  under `addons/semblance/` so Godot can find it in a clean checkout. Exclude generated project
  caches from source control.
- Store research studies and their frozen protocols in `evaluation/` along with generated reports.
- Use `examples/court.py` and `tests/consumer/` for executable examples. Reproduce output
  before quoting it. Keep brand assets in `.github/assets/`.

## Documentation ownership

- [README.md](README.md) introduces Semblance and explains how to install it and use the main API.
- Document each engine in `integrations/<engine>/README.md`. Follow the
  [Godot guide](integrations/godot/README.md) when adding an integration.
- Record workloads and measurements in [benchmarks/README.md](benchmarks/README.md) with commands
  to reproduce them. Distinguish traced Python allocations from process memory.
- [CONTRIBUTING.md](CONTRIBUTING.md) covers prerequisites and the contributor workflow.
- [SECURITY.md](SECURITY.md) explains how to report vulnerabilities privately.
- `AGENTS.md` gives coding agents their engineering instructions.
- Keep research documentation and provenance in `evaluation/`.

Update the relevant document and link to it wherever readers need those instructions.
Add a file only if it serves a different audience or needs separate maintenance.

## Build and run

Run commands from the repository root in a Python 3.12+ virtual environment. Use pip 25.1+
for dependency groups. Native builds require CMake 3.22+ on your PATH and a C++20 compiler.

Install the editable package and development tools with `python -m pip install -e . --group dev`.
Run `python examples/court.py` to replay the council meeting or add `--play` to cast a vote.

To build and test both wheels, run `python -I scripts/build.py --test --bindings`.
The script uses CTest to compare Python and C++ results and checks that the SDK works
after relocation.

## Coding style

Indent Python and C++ with four spaces and YAML and CMake with two. Limit lines to 100 columns.
Use `PascalCase` for types and `snake_case` for functions and variables. Run `ruff format` and
`ruff check` on Python files. Format C++ sources and headers with `clang-format -i`.

Use short comments to explain non-obvious constraints. Omit trailing periods in comments.
Extend existing modules where practical and leave generated binaries and build output untracked.

## Testing and research

Name Python test files `test_*.py` and test methods `test_*`. Run the runtime suite with
`python -m unittest discover -s tests/python`. For behavior shared by Python and C++, cover
both `tests/native/` and `tests/parity/`.

Check that invalid input leaves state unchanged and that tied actions retain input order.
Restore historical snapshots to verify backward compatibility.

Install research dependencies with `python -m pip install --group research`. Set `PYTHONPATH=src`
and `OPENBLAS_NUM_THREADS=1`, then run `python -m unittest discover -s tests/research`.
The suite must pass without skips. Keep raw data outside the repository.

Keep frozen protocols and historical results intact. Regenerate affected reports through the
evaluation pipelines. Never edit recorded hashes manually.

## Commits and pull requests

Use an imperative commit subject without a trailing period, such as
`Add persistent character goals`. Target `main` in pull requests. Explain the behavior change
and link related issues. List the checks you ran and flag any change to snapshot or API
compatibility.

The root `pyproject.toml` defines the version. Simulate publication locally with
`python -I tests/packaging/test_release.py`. Test the same addon ZIP in debug and release
exports on both Linux and Windows. Publish that ZIP alongside the wheel and Windows SDK.
