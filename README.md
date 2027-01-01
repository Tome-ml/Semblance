<h1 align="center">
  <img src=".github/assets/semblance-logo.png" alt="Semblance" width="372">
</h1>

<div align="center">

[![Latest release](https://img.shields.io/github/v/release/Tome-ml/Semblance?label=version&color=111111&style=flat-square&labelColor=555555)](https://github.com/Tome-ml/Semblance/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/Tome-ml/Semblance/ci.yml?branch=main&label=CI&color=111111&style=flat-square&labelColor=555555)](https://github.com/Tome-ml/Semblance/actions/workflows/ci.yml)
![godot](https://img.shields.io/badge/Godot-4.7-111111?style=flat-square&labelColor=555555)
![python](https://img.shields.io/badge/Python-3.12%2B-111111?style=flat-square&labelColor=555555)
![C++](https://img.shields.io/badge/C%2B%2B-20-111111?style=flat-square&labelColor=555555)
![license](https://img.shields.io/badge/license-Apache_2.0-111111?style=flat-square&labelColor=555555)

[Download](https://github.com/Tome-ml/Semblance/releases/latest) · [Godot](integrations/godot/README.md) · [Python](#python) · [C++](#c20) · [Benchmarks](benchmarks/README.md)

</div>

Semblance learns from choices as they happen. Give it a set of options and it can
[predict the next choice](#independent-learning) from previous decisions and their
consequences. Your game supplies the objective and decides what to execute.

The learners run locally in Python or C++20 without a game engine. Use an
[agent](#generic-agents) to keep state in your own units. For NPCs whose reactions
depend on personality and past encounters, use a [character](#character-simulation).

The examples here use the 0.11 API. For an earlier release, use the README at
its tag. The [Godot addon](integrations/godot/README.md) targets Godot 4.7.x on
Windows and Linux x86-64.

## Getting started

### Godot

For Godot 4.7.x on Windows or Linux x86-64, follow the [addon installation and export
guide](integrations/godot/README.md) for `Semblance-<version>-Godot.zip`.

### Python

Activate a Python 3.12+ virtual environment and run the replay from the repository root.

```sh
python -m pip install .
python examples/court.py
```

For a wheel installation, download `*-py3-none-any.whl` from [Releases][release] and
pass its filename to `python -m pip install`. On Windows x64 with CPython 3.12, you can
also install the matching native wheel from the SDK's `python/` directory. The native
wheel requires the base package.

To build the extension from source, install the Python development headers and the C++ tools
listed below, then run `python -m pip install ./native/python`.

Set `SEMBLANCE_BACKEND` before importing Semblance. Choose `python` to skip the extension
or `native` to require it. The default, `auto`, falls back to Python only if the extension
is missing. After import, `semblance.backend` tells you which backend is running.
Changing the environment variable after import has no effect.

### C++20

The `Semblance-<version>-windows-x64.zip` SDK on [Releases][release] targets MSVC 19.43+
with the Release DLL runtime (`/MD`). Extract the ZIP or build the SDK from source with
CMake 3.22+ and a C++20 compiler.

```sh
cmake -S . -B build/sdk -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/sdk --config Release
cmake --install build/sdk --config Release --prefix build/install
```

Set `CMAKE_PREFIX_PATH` to the SDK directory that contains `include/` and `lib/`.
Link your target to the SDK as in the [sample CMake project](tests/consumer/CMakeLists.txt).

```cmake
find_package(Semblance CONFIG REQUIRED)
target_link_libraries(game PRIVATE Semblance::semblance)
```

## Using Semblance

### Independent learning

Use `OutcomeLearner` to predict the next choice in a context. Give it at least two
distinct choice names. In Python, pass an ordered iterable of names to
either learner and to `predict(available=...)`. Lists and generators work.
Pass `options.keys()` to use a dictionary's insertion order. To use single letters,
write `["a", "b"]` or `tuple("ab")`. A bare string, binary buffer, mapping or set
is invalid.

Use nonblank UTF-8 names without null characters. This applies to actions and choices,
including preferences. Use the same rules for named histories.
The empty context `""` selects shared history. Names compare
exactly, so composed and decomposed Unicode spellings can refer to different choices.
Older snapshots retain their original keys. The learner needs no character or clock.
Its configuration is fixed at construction. A copy has independent feedback tokens.

```python
from semblance import OutcomeLearner

routes = OutcomeLearner(["bridge", "tunnel", "ferry"])
forecast = routes.predict("rush hour", available=["bridge", "tunnel"])
assert forecast.probabilities["bridge"] == 0.5
token = routes.record("tunnel", context="rush hour")
routes = OutcomeLearner.restore(routes.save_bytes())
routes.resolve(token, 0.75)
routes.record("bridge", -0.25, "rush hour")
assert routes.predict("rush hour").expected["tunnel"] == 0.375
```

`predict` leaves the history untouched. Its softmax model uses fixed coefficients
with choice history and feedback. Probabilities describe which action is likely to
come next. A frequent choice can have a poor outcome. Pass a nonempty subset of
distinct known choices to restrict the prediction.

Record the action actually taken. Your game maps its consequence to [−1, 1].
Zero is an observed result. Omitting the consequence leaves a pending token.
Keep the token with the action and call `resolve` once on the same learner.
Tokens are local to each learner. `pending_feedback()` lists unresolved actions.
Invalid values and expired or repeated tokens raise an error without changing state.

The latest choice's consequence appears in `feedback`. The next record in that
context folds it into the action's history. Feedback for an older choice enters
that history on arrival. `expected` divides the weighted sum of past consequences
by `1 + evidence` and is absent (`None`) without evidence. This estimate describes
recorded outcomes. It cannot establish what an untried action would achieve.

The [development fit](evaluation/results/learning.json) pairs each set of coefficients
with its own retention. The default keeps all historical evidence. With `decay=True`,
each known outcome entering an action's history discounts its earlier evidence by 0.95.
Neither setting discounts choice counts or transitions. The [protocol](evaluation/protocols/learning.json)
defines the repetition features and the order of the feedback terms.

The default `memory_limit` keeps up to 32 contexts and 32 pending tokens separately.
Recording in a new context at capacity evicts the least recently recorded context.
Eviction and `forget(context)` expire that context's tokens. When the pending list
fills, the next pending record displaces the oldest token.

For categorical counts without feedback, `PreferenceLearner` keeps a table for
each pair of agent and context strings. Use `""` for both to share one table.
Each choice starts with one permanent prior count. `observe` returns the prediction
before discounting observed counts by `retention` and adding the new choice.
Choices stay fixed. You can change `retention` within [0, 1] between observations.
It defaults to 1. Tables persist until you call `forget(agent, context)` or discard
the learner. The method returns `True` if it removed a table. The next prediction
for that pair starts from the prior.
One C++ `Preferences` instance holds one table, indexed from zero.

### Ranking actions

Pass `evaluate_actions` a mapping or ordered pairs of action names and utilities.
Use any finite scale. Here a puzzle game recommends a round length. The game
calculates the time cost and excludes a locked mode.

```python
from semblance import OutcomeLearner, evaluate_actions

rounds = OutcomeLearner(["short", "long", "custom"])
rounds.record("long", 0.5, "practice")
options = {"short": 20 - 3, "long": 24 - 9, "custom": None}
result = evaluate_actions(options, learner=rounds, context="practice", influence=1)
assert result.best == "short"
assert result.excluded == ("custom",)
rounds.record("long", context="practice")  # The player chose a different length
```

The highest score wins. Ties keep input order. `scores` follows input order and
`ranked` lists eligible actions by descending score. If none qualify, `best` is
`None`. Names must be unique and nonblank, with no null characters. With a learner,
every eligible name must be one of its choices. C++ uses `std::nullopt` for an
excluded action or a missing winner.

Each score starts at `utility`. Supplying a learner shows the predicted choice
`probability` among eligible actions. The `learned` contribution is zero by default.
Set a signed `influence` to add `influence * probability` in your game's units.
For another objective, compute utilities yourself from the forecast and omit the
learner. Evaluation neither records a choice nor executes it. Your game decides
whether to follow the recommendation.

### Generic agents

An [`Agent`](src/semblance/agent.py) can start empty. It needs no identity or psychological
configuration. Here the game counts a delivery against a depot's backlog. The observation
and state both use the name `stock`. Only the explicit update changes the balance.

```python
from semblance import Agent, Observation, OutcomeLearner

depot = Agent(
    {"stock": -3, "orders": 2},
    bounds={"orders": (0, 50)},
    learner=OutcomeLearner(["rail", "road"]),
    memory_limit=4,
)
depot.observe(Observation("delivery", {"stock": 5}, position=7))
assert depot.get("stock") == -3
depot.update({"orders": 1}, increments={"stock": depot.latest.values["stock"]})
assert depot.inspect() == {"orders": 1, "stock": 2}

token = depot.learner.record("rail")
resumed = Agent.restore(depot.save())
assert resumed.recall("delivery")[0].position == 7
resumed.learner.resolve(token, 0.5)
```

Define dimensions at construction. Use `set(name, value)` or `increment(name, delta)`
for a single change. In `update`, each name may appear only once across assignments and
increments. Pass a mapping or a sequence of pairs. Unknown names and duplicate entries
raise an error. Bounds are optional inclusive pairs of finite endpoints. A reversed
range or a value outside the range is invalid. If any change fails, including arithmetic
overflow, the entire update leaves state unchanged. `inspect()` returns a copy sorted by name.

Labels and value names follow the same UTF-8 rules as choices, with no character limit.
Numbers must fit a finite double exactly. Python accepts built-in floats and integers,
excluding booleans. For example, `2**53 + 2` is exact and `2**53 + 1` is not.
Learning counts and feedback tokens stop at `2**53 - 1` so consecutive integers
stay distinct. An observation owns a copy of its values in name order.
Optional positions can represent turns or another game clock. They may repeat
in call order and cannot decrease.

An agent retains only the latest observation by default. Set `memory_limit` to
keep more. `recall()` returns retained observations oldest first. Pass a label
to retrieve just those events. `forget(label)` removes matching observations
and returns the number removed. Neither forgetting nor omitting a position
rewinds the last explicit position. The learner has its own independent limit.

Observations never trigger learning or select actions. If supplied, the agent owns an
independent copy of the learner. The game decides what outcome to report and keeps any
token it needs to match later feedback. Agent snapshots include retained observations
and pending feedback. Python pickles of an `Agent` use the backend selected when you
load them. The default snapshot uses `AG01`. A larger history or a position retained
after forgetting the last observation requires `AG02`. Python and C++ can resume
each other's snapshots. Portable memory limits fit a positive signed 64-bit integer
on supported 64-bit systems. A standalone C++ learner also supports opaque byte keys
and unsigned `size_t` limits. Keep those out of agents and cross-language saves.

The [SDK consumer](tests/consumer/main.cpp) shows the same API in C++20. Pass increments
as the second argument to `update`. Copy `latest()` before another observation if you
need to keep the previous one. The pointer from `learner()` belongs to the agent.

### Character simulation

Keep one [`Character`](src/semblance/character.py) per NPC. Send events in chronological
order using absolute simulation time in seconds. Timestamps can repeat. Idle NPCs need
no per-frame updates. Call `advance(time)` for recovery and stop the clock to pause.

`respond` records an experience and returns a decision for scoring actions. Use `observe`
to update memory and emotion without a decision.

`evaluate_actions` skips actions with `available` set to false. The first action with
the highest score wins. If none are available, `best` is `None` in Python or an empty
`std::optional` in C++.

<details>
<summary>Python · Evaluate a petition and restore the advisor</summary>

```python
from semblance import Action, Character, Experience, Goal

martin = Character("Martin", memory_limit=32)
martin.set_goal(Goal("influence", priority=0.8))
decision = martin.respond(Experience(0, "petition", 0, 0.1, danger=0.4, other_id="Alice"))
actions = (
    Action("support", trust=1, goals={"influence": 0.75}),
    Action("defer", avoidance=1),
)
result = martin.evaluate_actions(decision, actions, other_id="Alice", explain=True)
print(result.best, result.scores)
restored = Character.restore(martin.save())
```

For [batch requests](src/semblance/batch.py), you can reuse the same tuple of actions.
`evaluate_batch(requests, best_only=True)` returns the winning action names in request order.
The native extension holds the GIL during batch evaluation.

</details>

<details>
<summary>C++20 · Evaluate the same petition with the public SDK</summary>

```cpp
#include <semblance/semblance.hpp>
#include <iostream>

int main() {
    using namespace semblance;
    Character martin("Martin", {}, false, 32);
    martin.set_goal({"influence", .8});
    auto decision = martin.respond({.time = 0, .label = "petition", .arousal = .1,
                                    .danger = .4, .other_id = "Alice"});
    std::vector<Action> actions{
        {.name = "support", .goals = {{"influence", .75}}, .trust = 1},
        {.name = "defer", .avoidance = 1}};
    auto result = martin.evaluate_actions(decision, actions, nullptr, "", 0, true, "Alice");
    if (result.best)
        std::cout << *result.best << '\n';
    auto restored = Character::restore(martin.save());
}
```

Pass `Profile{}` as the fifth constructor argument to enable physiology. If you need to
keep borrowed data such as the contents of `memory()`, copy it before modifying the character.
See the [public header](native/include/semblance/semblance.hpp) and
[SDK consumer](tests/consumer/main.cpp) for delayed feedback and snapshot restoration.

</details>

<details>
<summary>How past votes affect later decisions</summary>

Give each courtier a stable `other_id`. Pass it to `evaluate_actions` or set it on the
action. When Alice breaks her promise, call `interact` with her ID and `reliability=0`.
Reuse the event ID on retries. For a [witness](src/semblance/social.py), set `recipient_id`
to Martin's ID. The last 64 interaction IDs prevent duplicate updates.
`relationship_limit` keeps 1 to 64 contacts (default 64) and evicts the least
recently updated first. Goal names and interaction IDs use 1 to 64 printable
ASCII characters and cannot be blank. The same rule applies to relationship IDs.

Use `explain` for the [score breakdown](src/semblance/actions.py). In the court replay,
Martin's ambition adds 0.60 for supporting Alice. His concern for the duke's confidence
subtracts 0.15.

With `learning=True`, an untagged [experience](src/semblance/memory.py) with an
`adverse_outcome` updates expectations. A signed `consequence` affects recall instead.
Omit both fields for unknown outcomes.

The [tax audit](examples/court.py) demonstrates two experimental features. With
`adaptation=True`, give tagged cues strictly increasing positive `adaptation_id` values.
Call `resolve_adaptation` before the next tagged cue with the same label.
Adaptation keeps 32 labels with the same printable ASCII rule. Each full-weight
outcome moves the tendency a quarter of the way toward harm or safety. Its
influence halves over an hour.

`respond_choice` uses the event label as the choice and its location as the context.
With character learning enabled, it records the choice and adjusts initiative using
the prediction from before the event. It returns a decision without a feedback
token. For delayed feedback, call `respond` and `learner.record` separately.

</details>

By default, a character keeps all experiences (`memory_limit=None` in Python,
zero in C++). A positive limit also bounds recall traces and received signal IDs.
Place history keeps up to 32 contexts and social cues up to 64 sources, both
subject to that limit. Physiological comparisons keep a separate history of
64 contexts. Place and measurement keys take 1 to 64 Unicode code points.

In Python, pass `physiology=Profile()` when creating the character to enable physiology.
`Profile.recovery` controls simulated recovery. The recovery test in `measure` uses
a fixed window of 59 to 61 seconds between independent samples at rest. A follow-up
above half the original excess counts as slow recovery.

Save character snapshots with your game's world state. Python `bytes` and C++ binary
`std::string` use the same [SC01 through SC07 formats](src/semblance/_snapshot.py).
Physiological measurements have their own history. A host outcome such as
`physiology/recovery/gate` affects only the host's expectation. Older saves recorded
these histories together. On restore, both start with the shared evidence and then
update independently. Characters with measurement evidence or overlapping direct labels
write `SC07`, which requires an updated reader.

Keep the current character until the new one loads successfully. Save external learners
separately. Python's `OutcomeLearner.restore` accepts both `save()` text and
`save_bytes()` data. Use the latter with the C++ learner's `save` and `restore`.
The learner writes `SO02` when forgetting leaves a gap in the recording sequence
that `SO01` cannot represent. Older readers require `SO01`.

[release]: https://github.com/Tome-ml/Semblance/releases/latest

## Example

In the [court example](examples/court.py), Martin advises a duke who wants to collect a tax.
Alice and Robert each offer to vote for Martin's nominee if he backs their petitions for
tax relief. Martin wants more influence on the council, but he risks losing the duke's
confidence by supporting either petition.

| Courtier | Previous promise | Trust | Martin's recommendation |
| --- | --- | ---: | --- |
| Alice | Unknown | 0.000 | Support |
| Robert | Unknown | 0.000 | Support |
| Alice | Broken | −0.333 | Defer |
| Alice | Kept | 0.000 | Support |

Alice's broken promise has no effect on Martin's trust in Robert. Learning is off
during the vote. Disabling recall changes the scores but leaves the relationships and
recommendations intact.

[Run the replay](#python) or add `--play` to petition Martin yourself.

## Design and limits

Semblance originally modeled how past encounters affect an NPC's next response.
A familiar cue can lose its impact, while a
remembered injury can make it feel more dangerous. The [appraisal rules](src/semblance/appraisal.py)
combine those effects with personality. Their weights are game design heuristics.
The [continuity study](evaluation/protocols/continuity.json) compares predictions with
recorded behavior and ratings. It cannot establish how a character ought to feel.

In the [transfer evaluation](evaluation/results/learning.json), adding earlier outcomes
improved mean next-choice accuracy over the immediate feedback model by about
0.3 percentage points with and without decay. Both variants fell short of the
[one-point requirement](evaluation/protocols/learning.json), and both adjusted
intervals included zero. Choice prediction remains experimental.

The host defines what counts as an observation and when time advances. A learner
only sees the records you give it. Keep separate histories for unrelated decisions.
The Python implementation serves as a reference for the C++ SDK. Godot translates
engine values at the addon boundary and calls the SDK.

## Built with Semblance

[Human Factor](https://github.com/Tome-ml/Human-Factor), a single-player AI mod for
*Ready or Not*, uses Semblance to track how often an NPC hesitates after spotting an
officer. That history can affect how the NPC responds at the next encounter.

[Download on Nexus Mods](https://www.nexusmods.com/readyornot/mods/10105)

## License

[Apache License 2.0](LICENSE) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

<p align="center">
  <a href="https://tome.ml">
    <img src=".github/assets/tome.ml-logos.gif" alt="Tome.ml" width="170">
  </a>
</p>
