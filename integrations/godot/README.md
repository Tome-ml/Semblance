# Semblance for Godot

## Installation

Download `Semblance-<version>-Godot.zip` from
[Releases](https://github.com/Tome-ml/Semblance/releases/latest). Close the editor and
extract the ZIP beside `project.godot`. Godot loads the extension automatically when you
reopen the project. To check the installation, look for `SemblanceProfile` in
**Create New Resource**.

Commit the entire `addons/semblance/` directory. Keep `semblance.gdextension` and both
licenses beside `bin/`. The ZIP includes libraries for both platforms.

- Windows uses `bin/semblance.windows.release.x86_64.dll`.
- Linux uses `bin/semblance.linux.release.x86_64.so`.

Make sure your ignore rules allow `*.dll` and `*.so` files. Keep `.godot/` out of source
control. The addon has hot reload disabled, so close Godot before replacing it.

## Compatibility

Use the standard single-precision build of Godot 4.7.x on x86_64 Linux or Windows.
The bindings target the 4.7 API. The export tests run on Godot 4.7.2 with matching templates.

Windows requires the x64 Visual C++ 2015-2022 Redistributable. The Linux library is built
on Ubuntu 24.04 with glibc 2.39. Compatibility with older Linux distributions is unverified.

## Configure the advisor

In the [court example](../../README.md#a-vote-at-court), Martin wants to gain influence
on the council without losing the duke's confidence. Create a `SemblanceProfile` in the
inspector or in code. Each `SemblanceCharacter` copies the profile settings and keeps its
own memories. Hold a reference to the character for as long as the NPC is active.

Run the snippets in order on the main thread, inside a method such as `_ready()`.
A memory limit of zero keeps every experience. To track strain and recovery, set
`profile.physiology_enabled` before you configure the character.

```gdscript
var profile := SemblanceProfile.new()
profile.agency = 0.8
profile.caution = 0.7
profile.memory_limit = 32
var martin := SemblanceCharacter.new()
if not martin.configure("Martin", profile):
    push_error(martin.get_last_error())
    return

var priorities := {"influence": 0.8, "confidence": 0.6}
for key in priorities:
    var goal := SemblanceGoal.new()
    goal.name = key
    goal.priority = priorities[key]
    if not martin.set_goal(goal):
        push_error(martin.get_last_error())
        return
```

## Evaluate a petition

Martin can support Alice's petition or defer it. Only the duke can grant tax relief,
so the game marks that action as unavailable. Identify Alice in the evaluation options
or on the action itself. Give the time in absolute simulation seconds.

```gdscript
var request := {"time": 0, "label": "petition", "arousal": 0.1, "danger": 0.4, "other_id": "Alice"}
var decision := martin.respond(request)
if decision.is_empty():
    push_error(martin.get_last_error())
    return

var support := SemblanceAction.new()
support.name = "support"
support.initiative = 0.5
support.trust = 1.0
support.goals = {"influence": 0.75, "confidence": -0.25}
var delay := SemblanceAction.new()
delay.name = "defer"
delay.avoidance = 1.0
delay.goals = {"confidence": 0.5}
var grant := SemblanceAction.new()
grant.name = "grant relief"
grant.available = false

var actions := [support, delay, grant]
var options := {"other_id": "Alice", "explain": true}
var result := martin.evaluate_actions(decision, actions, options)
if result.is_empty():
    push_error(martin.get_last_error())
    return
print(result.best, result.scores, result.excluded)
```

An empty dictionary means the evaluation failed. If no action is available, the evaluation
still succeeds and `best` is null. You can edit the returned dictionaries without changing
the character.

Use `inspect()` for the full state. If you only need the NPC's mood or recent history,
call `emotion_at(time)` or `recent_experiences(limit)`. See
[Using Semblance](../../README.md#using-semblance) for scheduling and tie handling.

### Batch evaluation

To evaluate several NPCs in one call, pass their requests to
`SemblanceCharacter.evaluate_batch`. Each request accepts the same `options` as an individual
evaluation. Reuse the same action array in consecutive requests to avoid converting it again.

```gdscript
var jobs := [{"character": martin, "decision": decision, "actions": actions, "options": options}]
var batch := SemblanceCharacter.evaluate_batch(jobs, true)
if batch.has("error"):
    push_error(batch.error)
    return
print(batch.results)
```

Pass `true` for the winning action names in request order. Omit it for full results.

## Goals and relationships

In `action.goals`, give each goal a weight from −1 to 1. To mark Martin's influence goal
halfway complete, call `martin.update_goal("influence", {"progress": 0.5})`. This replaces
the previous progress value. A value of 1 completes the goal.

Goal names and social IDs must contain 1 to 64 printable ASCII characters and cannot be blank.

When Alice breaks her promise, update Martin's trust in her. Record the effect on his
mood as a separate experience so he can recall it the next time she petitions him.

```gdscript
var vote := {"time": 30, "event_id": "vote-1", "other_id": "Alice",
             "reliability": 0.0, "benefit": -1.0}
if not martin.interact(vote):
    if not martin.get_last_error().is_empty():
        push_error(martin.get_last_error())
    return
var outcome := {"time": 30, "label": "petition", "other_id": "Alice",
                "valence": -0.2, "arousal": 0.1, "consequence": -1.0}
if martin.observe(outcome).is_empty():
    push_error(martin.get_last_error())
    return
print(martin.relationship("Alice").trust)
```

## Learning and delayed feedback

To enable Bayesian learning, set `profile.learning = true` before you configure the character.
For an untagged experience, omit `outcome` until you know what happened. Use `true` for
an adverse outcome and `false` for confirmed safety. Leave out `consequence` when you
supply this field.

Experimental adaptation requires `profile.adaptation = true`. Give each tagged cue a
positive `adaptation_id` greater than the last one. Tagged outcomes train this model separately.
If feedback arrives later, call `resolve_adaptation(id, time, adverse)` before the next tagged
cue with the same label.

Your game manages the experimental outcome learner. To use its predictions when scoring
actions, enable learning on the character and pass the learner as `learner` in the evaluation
options. Name the situation with `context` and set `influence` in [0, 1] to weight the prediction.

During the tax audit, the duke orders a hearing even though Martin recommends a delay.
Record that Martin supported the hearing. Keep the returned token with the learner's save
until you know the result of the audit.

```gdscript
var learner := SemblanceOutcomeLearner.new()
if not learner.configure(["support", "defer"]):
    push_error(learner.get_last_error())
    return
var token := learner.record("support", null, "audit")
if token == 0:
    push_error(learner.get_last_error())
    return
var saved := learner.save()
var resumed := SemblanceOutcomeLearner.new()
if not resumed.restore(saved) or not resumed.resolve(token, 0.5):
    push_error(resumed.get_last_error())
    return
```

Resolve each token once with a consequence in [−1, 1] before the learner evicts it or its context.

## Saving and restoring

Save the character's `PackedByteArray` separately from the learner's. Godot uses the
same character snapshot format as Python and C++. For learner saves, Godot uses the
SDK's binary format.

```gdscript
var snapshot := martin.save()
var restored := SemblanceCharacter.new()
if not restored.restore(snapshot):
    push_error(restored.get_last_error())
    return
print(restored.inspect().emotion)
```

A failed restore leaves the current object intact. Use UTF-8 without embedded nulls
when exchanging text with Godot. If Godot cannot represent the text or you try to inspect
an experience count above the signed 64-bit limit, the addon returns an error without
changing the saved bytes.

## Exporting

Install the official export templates for your editor version. Select the Linux or Windows
Desktop x86_64 preset and export all resources. If you installed the release ZIP, debug
and release exports use the same library for your platform. Ship that library alongside
the executable and its project data.

## Building from source

Building a platform library from source requires a C++20 compiler such as Visual Studio 2022
or GCC 14. Run these commands from the repository root with CMake 3.22+ and Python 3.12.

CMake uses Git to fetch godot-cpp 10.0.1. To build offline, point
`-DGODOT_CPP_DIR=/path/to/godot-cpp` at a local checkout of revision
`7d69bf214ce5f4bd2a75ce9047f606bdd536e679`.

```sh
cmake -S . -B build/godot -DSEMBLANCE_BUILD_GODOT=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/godot --config Release --target semblance_godot
cmake --install build/godot --config Release --component godot --prefix /path/to/project
```

Each build targets one platform. For a debug library, use a separate build directory and
replace `Release` with `Debug` in the commands above. Distribute the Release build.

To link against an installed SDK, use `-S integrations/godot -DCMAKE_PREFIX_PATH=/path/to/sdk`
in place of `-S . -DSEMBLANCE_BUILD_GODOT=ON`. Match the SDK's build configuration.

To run the headless test, add `-DGODOT_EXECUTABLE=/absolute/path/to/godot` when you
configure CMake. Build the native reference alongside the addon, then test the addon in
an isolated installation.

```sh
cmake --build build/godot --config Release --target semblance_godot semblance_reference
ctest --test-dir build/godot -C Release -R '^godot$' --no-tests=error --output-on-failure
```

## Troubleshooting

If Godot can't find the classes, look for `addons/semblance/semblance.gdextension` relative
to the project root. Check that the library for your platform is present. Open the project
in the editor once so Godot can generate its metadata before you run it from the command line.

Most instance methods signal failure by returning false or an empty collection. The learner's
`record()` method returns a token of zero on failure.

Check `get_last_error()` before the next operation. An empty error can mean the character
ignored a duplicate interaction or signal. The [headless test](tests/runtime.gd) shows how
to handle these cases.
