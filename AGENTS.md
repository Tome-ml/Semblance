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
- Keep the executable [court replay](examples/court.py) and [SDK consumer](tests/consumer/)
  in sync with public behavior. Reproduce output before quoting it.

## Documentation ownership

Use the [README](README.md) for installation and the main API. Keep engine-specific
setup and exports in the [integration guide](integrations/godot/README.md). Preserve
[benchmark](benchmarks/README.md) workloads and measurement conditions. Distinguish
traced allocations from process memory.

Consolidate changes in the existing guide. Leave accurate passages alone. An empty diff
is fine. Avoid implementation summaries and duplicate release histories. A new guide
needs a distinct audience or maintenance requirement.

## Verification and compatibility

Follow [contributor setup](CONTRIBUTING.md#local-setup) and the
[checks for each affected interface](CONTRIBUTING.md#checks). Preserve the comment
style for non-obvious constraints. Keep generated binaries and build output untracked.

Test that invalid input leaves state unchanged and tied actions retain input order.
Check shared behavior in both backends and `tests/parity/`. Restore historical snapshots
to verify backward compatibility.

Keep raw data outside the repository. Preserve [dataset provenance](evaluation/provenance.json)
and frozen protocols with historical results in `evaluation/`. Regenerate reports through the
evaluation pipelines. Never edit recorded hashes manually. Research tests must pass
without skips.

Use the [pull request conventions](CONTRIBUTING.md#pull-requests). Only the root
`pyproject.toml` sets the version. For releases, simulate publication locally and test
the same addon ZIP in debug and release exports on Linux and Windows. Keep that ZIP
with the wheel and Windows SDK for publication.
