# Semblance for Godot

## Installation

Download `Semblance-<version>-Godot.zip` from [Releases](https://github.com/Tome-ml/Semblance/releases/latest).
Close the editor and extract the ZIP beside `project.godot`. Open the project in Godot.
You should see `SemblanceProfile` in the Create New Resource dialog.

Commit the whole `addons/semblance/` directory, including both libraries in `bin/`.
Check your ignore rules for `*.dll` and `*.so`. Leave `.godot/` out of source control.
Close Godot before replacing the addon. Hot reload is disabled.

## Compatibility

Use standard single-precision Godot 4.7.x on x86_64 Linux or Windows. The bindings target
the 4.7 API. The export checks use Godot 4.7.2 with matching templates. Windows requires
the x64 Visual C++ 2015–2022 Redistributable. The Linux release is built on Ubuntu 24.04
with glibc 2.39. Older Linux distributions are unverified.

## Creating a character

Create a `SemblanceProfile` resource in the inspector or in code. The character copies its
settings. You can reuse a profile without sharing memories or goals.

```gdscript
var guard := SemblanceCharacter.new()
var profile := SemblanceProfile.new()
profile.caution = 0.7
profile.memory_limit = 64
if not guard.configure("guard", profile):
    push_error(guard.get_last_error())
    return
```

## Evaluating actions

```gdscript
var response := guard.respond({"time": 2.0, "label": "bell", "arousal": 0.6, "danger": 0.4})
var wait_action := SemblanceAction.new()
wait_action.name = "wait"
wait_action.self_preservation = 0.6
var ask := SemblanceAction.new()
ask.name = "ask"
ask.cooperation = 0.5
var result := guard.evaluate_actions(response, [wait_action, ask], {"explain": true})
if result.is_empty():
    push_error(guard.get_last_error())
    return
print(result.best, result.scores)
```

Pass absolute simulation seconds in chronological order. Equal timestamps are allowed.
Call `advance(time)` for recovery between events. Pause by keeping simulation time fixed.
Use the main thread. Dropping the last reference releases a character. Returned dictionaries
are independent values. `inspect()` leaves state untouched. Use `emotion_at(time)` or
`recent_experiences(limit)` for smaller reads. Zero memory limit retains every experience.

Set `available = false` to exclude an action. Scores follow input order, with the first tie
winning. `best` is null when none qualify. The game chooses and executes the action.

## Goals and relationships

For a goal, set a `SemblanceGoal` name and pass it
to `set_goal`. Map that name to an alignment in `action.goals`. Use `update_goal("watch",
{"progress": 0.5})` to change it. A progress of 1 completes it. Action weights range from
−1 to 1. For social weights, set `other_id` on the action or in the evaluation options.
Supply evidence with `guard.interact({"time": 3, "event_id": "arrival", "other_id": "Ada",
"reliability": 0.8})`. Use `relationship("Ada")` for the current estimate. Social IDs and
goal names take 1–64 printable ASCII characters.

`SemblanceCharacter.evaluate_batch(requests, best_only)` takes an array of dictionaries
with `character`, `decision`, `actions` and optional `options` as above. It returns ordered
`results` or an `error`. Pass true for names only. Share an action array across adjacent
requests to avoid repeated conversions.

## Learning and feedback

Set `profile.learning = true` before configuration for Bayesian learning. On an experience,
`outcome: true` means observed adversity and `false` means confirmed safety. Omit unknown
outcomes. Experimental adaptation needs `profile.adaptation = true` and a positive increasing
`adaptation_id`. Tagged outcomes train adaptation separately. For delayed evidence use
`resolve_adaptation(id, time, adverse)` before the next tagged cue with that label.

The experimental outcome learner belongs to the host. To influence scoring, pass it in
the evaluation options with a context and an influence in [0, 1] on a learning-enabled character.
Record only the executed action. Keep the token with its learner until feedback arrives.

```gdscript
var learner := SemblanceOutcomeLearner.new()
learner.configure(["wait", "ask"])
var token := learner.record("ask", null, "gate")
var saved := learner.save()
var resumed := SemblanceOutcomeLearner.new()
if resumed.restore(saved):
    resumed.resolve(token, 0.5)
```

Resolve a pending token once with a consequence in [−1, 1] before eviction. Save each learner
separately.

## Saving and restoring

```gdscript
var snapshot := guard.save()
var restored := SemblanceCharacter.new()
if restored.restore(snapshot):
    print(restored.inspect().emotion)
```

The host stores the returned `PackedByteArray` values. Character snapshots use
the SDK format shared with Python. Failed restoration leaves the live object intact.
When exchanging saves, use UTF-8 text without embedded nulls. Reading text that Godot
cannot represent or inspecting an experience count above its signed 64-bit limit
returns an error and leaves the saved bytes intact.

## Exporting

Install the official export templates for your editor version. Use the Linux or Windows
Desktop x86_64 preset and export all resources. Godot selects the platform library for
both debug and release exports. Distribute the native library with the executable and
its project data.

## Building from source

Only contributors building a platform library need a compiler.

From the repository root, use CMake 3.22+, Python 3.12 and a C++20 compiler such as
Visual Studio 2022 or GCC 14. CMake fetches godot-cpp 10.0.1 with Git. For an offline build,
add `-DGODOT_CPP_DIR=/path/to/godot-cpp` using revision
`7d69bf214ce5f4bd2a75ce9047f606bdd536e679`.

```sh
cmake -S . -B build/godot -DSEMBLANCE_BUILD_GODOT=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/godot --config Release --target semblance_godot
cmake --install build/godot --config Release --component godot --prefix /path/to/project
```

Each installation targets one platform and build configuration. Use a separate build directory and replace
`Release` with `Debug` for a debug build. Use Release for distribution.

To link an installed SDK, configure with `-S integrations/godot -DCMAKE_PREFIX_PATH=/path/to/sdk`
instead of `-S . -DSEMBLANCE_BUILD_GODOT=ON`. Match the SDK build configuration.

For headless verification, add `-DGODOT_EXECUTABLE=/absolute/path/to/godot` at configure time.
Build all targets and run the isolated installation test.

```sh
cmake --build build/godot --config Release
ctest --test-dir build/godot -C Release -R '^godot$' --no-tests=error --output-on-failure
```

## Troubleshooting

If classes are missing, check that `addons/semblance/semblance.gdextension` is directly
under the project root and both libraries are present. Open the project in the editor
before running it from the command line. Godot regenerates its own metadata.

On failure, instance methods return false, an empty collection or token zero. Read
`get_last_error()` before the next operation. An ignored duplicate interaction or signal
leaves the error empty. See the [headless test](tests/runtime.gd) for the full workflow.
