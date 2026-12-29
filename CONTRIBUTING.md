# Contributing to Semblance

For a bug report, include the Semblance version and a small example that shows what
happened. Explain what you expected instead. If the bug could affect security, follow
the [private reporting instructions](SECURITY.md).

For a new public API or a change to saved character state, start with an
[issue](https://github.com/Tome-ml/Semblance/issues) so we can discuss compatibility.

## Local setup

From the repository root, use a Python 3.12+ virtual environment with pip 25.1 or later.

```sh
python -m pip install -e . --group dev
python examples/harbor.py
```

The example replays a checkpoint encounter. Add `--play` to choose each shipment yourself.

## Making changes

Keep `Character` as the main entry point. The host game controls when characters update
and how actions play out. Keep engine-specific code in `integrations/<engine>/`.

When changing shared behavior, add coverage for both runtimes in `tests/python/` and
`tests/native/`. Use `tests/parity/` to check that they agree. For snapshot changes,
verify that characters saved by earlier versions still load.

## Checks

Run the checks that apply to your change. For Python work, use:

```sh
ruff format --check .
ruff check .
python -m unittest discover -s tests/python
```

For native or shared runtime changes, install CMake 3.22+ and a C++20 compiler, then run:

```sh
python -I scripts/build.py --test --bindings
```

See the [repository guidelines](AGENTS.md) for research and packaging checks.
Keep raw datasets out of Git and regenerate affected reports through the evaluation scripts.

## Pull requests

Target `main` and keep each pull request focused on one change. Use an imperative commit
subject without a trailing period, such as `Preserve action order when scores tie`.

Describe the behavior change and link any related issue. List the checks you ran and
flag anything that could break an existing integration or saved character.
