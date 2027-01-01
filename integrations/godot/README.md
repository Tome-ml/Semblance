# Semblance for Godot

Use `SemblanceOutcomeLearner` to predict the player's next route. After
[installing the addon](#installation), run this example inside a method. Keep a
reference to this `RefCounted` object between trips. It needs no scene or simulation clock.

```gdscript
var routes := SemblanceOutcomeLearner.new()
if not routes.configure(["bridge", "tunnel", "ferry"]):
    push_error(routes.get_last_error())
    return
var forecast := routes.predict("rush", ["bridge", "tunnel"])
print(forecast.probabilities)  # Each open route starts at 0.5
var token := routes.record("tunnel", null, "rush")
if token == 0:
    push_error(routes.get_last_error())
    return
```

The ferry is closed, so the forecast covers only the bridge and tunnel. The game
records the route the player took and keeps the token until the trip ends.

## Installation

Use `Semblance-<version>-Godot.zip` from the matching
[release](https://github.com/Tome-ml/Semblance/releases). The generic agent and
categorical learner require 0.10.0 or later. For an unpublished revision,
[build from source](#building-from-source).

Close the editor and extract the ZIP beside `project.godot`. Godot loads the
extension automatically when you reopen the project. No plugin activation or
autoload is required. Run the opening example to check the installation.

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

## Independent learning

Supply at least two distinct choices in an `Array` or `PackedStringArray`. Use
nonblank UTF-8 names without embedded nulls for choices and actions. Omit the context
or pass `""` for shared history. A named context such as `"rush"` keeps its own history.
`predict` reads that history without changing it. The available list defaults to all
choices. An explicit list must be a nonempty subset without duplicates.

The [choice model](../../README.md#independent-learning) predicts what the player
will pick. Its `expected` values estimate past consequences, with `null` for a choice
without evidence. A common choice can have a poor outcome.

### Feedback and saves

Continue the route example. Save the token alongside the bytes until the trip ends.
Use `store_buffer` on a writable `FileAccess` to save the bytes and
`FileAccess.get_file_as_bytes` to read them back.

```gdscript
var pending := routes.save()
var resumed := SemblanceOutcomeLearner.new()
if not resumed.restore(pending) or not resumed.resolve(token, 0.75):
    push_error(resumed.get_last_error())
    return
if resumed.record("bridge", -0.25, "rush") == 0:
    push_error(resumed.get_last_error())
    return
print(resumed.predict("rush").expected.tunnel)  # 0.375
```

Map consequences to [−1, 1]. Zero counts as feedback. Pass a known consequence
directly to `record`. Otherwise pass `null` and resolve the token once on the same
learner or its restored copy. `pending_feedback()` lists outstanding tokens in order.
The latest consequence appears in `feedback` until another record in that context
folds it into the estimate. Older feedback enters the estimate on arrival.

`configure(choices, memory_limit, decay)` defaults to 32 contexts and 32 pending
tokens. A new context at capacity displaces the least recently recorded one.
A new pending token at capacity displaces the oldest token. Evicting a context or
calling `forget(context)` expires its pending tokens. Set `decay` to true to retain
95% of earlier evidence per update to an action's outcome history.

### Ranking actions

Call `SemblanceAgent.evaluate_actions` directly. You don't need an agent instance.
Supply utilities in your own units and use `null` for unavailable actions. This
example uses the restored learner to favor routes the player is likely to pick.

```gdscript
var utilities := {"tunnel": 12, "ferry": null, "bridge": 6}
var prediction := {"learner": resumed, "context": "rush", "influence": 2.0}
var ranking := SemblanceAgent.evaluate_actions(utilities, prediction)
if ranking.has("error"):
    push_error(ranking.error)
    return
print(ranking.best, ranking.ranked, ranking.excluded)
```

Omit the second argument to rank utilities alone. Names must be nonblank. When
using a learner, every eligible action must be one of its choices. Each row in
`scores` shows the original `utility` and the `learned` contribution to `score`.
The contribution defaults to zero. A signed `influence` multiplies the predicted
choice `probability` among eligible actions. To use an outcome estimate instead,
calculate the utility in your game.

`scores` follows dictionary insertion order. `ranked` lists eligible names from
highest score to lowest, preserving that order on ties. `best` is `null` if none
qualify. Evaluation never records a choice or executes an action. Your project
decides what to do and records the actual choice.

### Counting choices without consequences

Use one `SemblancePreferences` per context for categorical counts. Give it at least
two categories, indexed from zero. Each starts with one permanent prior count.
`observe` returns the prediction from before the update. It multiplies the observed
counts by `retention` (0 to 1, default 1) before adding the new count.

```gdscript
var modes := SemblancePreferences.new()
if not modes.configure(2, 0.5):
    push_error(modes.get_last_error())
    return
var prior := modes.observe(1)
print(prior.probabilities, modes.predict().probabilities)
```

The prediction includes the observation count and retained evidence. The arrays
`uncertainty` and `majority_lower_bound` use the same indices as `probabilities`.
Keep the index mapping with your game data when saving this table.

## Generic agents

Use a `SemblanceAgent` when you want to keep named values and observations together.
Here a depot records a delivery. Only the explicit update changes its stock.

```gdscript
var depot := SemblanceAgent.new()
var limits := {"bounds": {"stock": [0, 10]}, "memory_limit": 2}
if not depot.configure({"stock": 2, "credit": -8}, limits):
    push_error(depot.get_last_error())
    return
if not depot.observe("delivery", {"stock": 5}, 7):
    push_error(depot.get_last_error())
    return
if not depot.update({"stock": 7}, {"credit": -4}):
    push_error(depot.get_last_error())
    return
print(depot.inspect())  # stock is 7 and credit is -12
print(depot.recall("delivery"))
```

Call `configure()` for an empty agent. Declare state names in the initial dictionary.
Read a value with `get_value(name)`. Use `set_value(name, value)` to replace it or
`increment(name, delta)` to add to it. In `update(assignments, increments)`, each
name can appear only once. If any change fails, the entire update is rejected.
Bounds are optional inclusive pairs. State and observation names, including labels,
follow the same UTF-8 rules as choices. Use finite numbers that fit a double
exactly. Booleans are rejected.

`observe(label, values, position)` needs only a label. The optional position uses
your game's units and cannot decrease. Equal positions keep call order. Omitting a
position leaves `get_position()` unchanged. No frame callbacks advance the agent.

By default only the latest observation survives. Set a positive `memory_limit` to
keep more. `get_memory_limit()` reports the capacity. `latest()` returns an empty
dictionary without a retained observation. `recall()` returns detached records,
oldest first. Pass a label to filter them. `forget(label)` returns the number removed
and leaves the last position and learned information intact.

### Keeping a learner with an agent

Pass a configured outcome learner in the options to give an agent its own copy.
Continue the route example with the restored learner.

```gdscript
var dispatcher := SemblanceAgent.new()
if not dispatcher.configure({}, {"learner": resumed}):
    push_error(dispatcher.get_last_error())
    return
var model := dispatcher.get_learner()
var delivery := model.record("ferry", null, "night")
var backup := dispatcher.save()
var loaded := SemblanceAgent.new()
if not loaded.restore(backup):
    push_error(loaded.get_last_error())
    return
var loaded_model := loaded.get_learner()
if not loaded_model.resolve(delivery, -0.5):
    push_error(loaded_model.get_last_error())
    return
```

An observation never trains the learner. Use `get_learner()` to record choices on
the agent's copy. It returns `null` if learning was omitted. The agent's portable
`PackedByteArray` includes its state and observation history along with the learner
and any pending tokens. Python and C++ `Agent` can restore it directly.

Keep a reference to an agent across scene changes if you need its state. An attached
learner can outlive the agent. Replace it by configuring or restoring the agent,
then call `get_learner()` again. Earlier references still use the original state.

## Optional character simulation

For the [court example](../../README.md#example), create a `SemblanceProfile` in the
inspector or in code. Each `SemblanceCharacter` copies its settings and keeps its own
memories. Hold a reference to the character for as long as the NPC is active.

Run the following snippets in order on the main thread inside a method such as `_ready()`.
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

### Evaluate a petition

Only the duke can grant tax relief, so mark that action unavailable. Identify Alice in
the evaluation options or on the action itself. Give time in absolute simulation seconds.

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
[Character simulation](../../README.md#character-simulation) for scheduling and tie handling.

#### Batch evaluation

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

### Goals and relationships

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

### Learning and delayed feedback

To enable Bayesian learning, set `profile.learning = true` before you configure the character.
For an untagged experience, omit `outcome` until you know what happened. Use `true` for
an adverse outcome and `false` for confirmed safety. Leave out `consequence` when you
supply this field.

Experimental adaptation requires `profile.adaptation = true`. Give each tagged cue a
positive `adaptation_id` greater than the last one. Tagged outcomes train this model separately.
If feedback arrives later, call `resolve_adaptation(id, time, adverse)` before the next tagged
cue with the same label.

To use choice prediction in a character's evaluation, enable learning on the profile
and pass a `SemblanceOutcomeLearner` and `context` in the evaluation options. Configure
the learner with the available action names. Character influence is limited to [0, 1].
Record the executed action as in [Feedback and saves](#feedback-and-saves).

### Saving and restoring

Save the character's `PackedByteArray` separately from the learner's. Godot uses the
same character snapshot format as Python and C++. Learners use the SDK's binary
formats. Python's `OutcomeLearner.restore` accepts the route learner's bytes directly.
Use `save_bytes()` in Python for the return trip.

```gdscript
var snapshot := martin.save()
var restored := SemblanceCharacter.new()
if not restored.restore(snapshot):
    push_error(restored.get_last_error())
    return
print(restored.inspect().emotion)
```

Use the 0.11 addon or later to read `SC07` character saves. They keep physiological
measurements separate from outcomes you report through `learn()`. See
[save compatibility](../../DESIGN.md#save-compatibility) for earlier revisions.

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

To link against an installed Semblance 0.11 SDK, use
`-S integrations/godot -DCMAKE_PREFIX_PATH=/path/to/sdk` in place of
`-S . -DSEMBLANCE_BUILD_GODOT=ON`. Match the SDK's build configuration.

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
`record()` method returns a token of zero on failure. An unknown agent state
name makes `get_value()` return `null`.

Check `get_last_error()` before the next operation. An empty error can mean the character
ignored a duplicate interaction or signal. The [headless test](tests/runtime.gd) shows how
to handle these cases.
