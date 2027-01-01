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

[Download](https://github.com/Tome-ml/Semblance/releases/latest) · [Python](#python) · [C++](#c20) · [Godot](#godot) · [Design](DESIGN.md) · [Benchmarks](benchmarks/README.md)

</div>

Semblance is a local machine learning library for games. It predicts what a player
might choose next from earlier choices and their consequences. Your game defines
what those outcomes mean and decides what to execute.

| What you need | Where to start |
| --- | --- |
| Predict the next choice, even when feedback arrives later | [`OutcomeLearner`](#independent-learning) |
| Estimate choice frequencies without tracking consequences | [`PreferenceLearner`](#counting-choices) |
| Rank available actions using your game's objective | [`evaluate_actions`](#ranking-actions) |
| Keep recent observations alongside state in your own units | [`Agent`](#generic-agents) |
| Let past encounters affect an NPC's reactions | [`Character`](#character-simulation) |

The learners work without a game engine or character simulation. These examples
use the 0.11 API. For older releases, use the README at the corresponding tag.

## Getting started

### Python

In a Python 3.12+ virtual environment, install from the repository root.

```sh
python -m pip install .
```

Record the route the player took and the result your game assigned to the trip.
Ask for a prediction before the next trip.

```python
from semblance import OutcomeLearner

routes = OutcomeLearner(["bridge", "tunnel"])
routes.record("tunnel", 0.75, "rush")
print(routes.predict("rush").probabilities)
```

The Python runtime has no external dependencies.

<details>
<summary>Install a wheel or select the native backend</summary>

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

</details>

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

See the [public header](native/include/semblance/semblance.hpp) and the
[SDK consumer](tests/consumer/main.cpp) for examples of saving state and resolving feedback.

### Godot

For Godot 4.7.x on Windows or Linux x86-64, follow the
[addon installation and export guide](integrations/godot/README.md).
It includes the same route example in GDScript.

## Using Semblance

### Independent learning

Give `OutcomeLearner` at least two distinct choices. Use a context such as `"rush"`
to keep a separate history. The default `""` shares one history across calls.
`predict` reads it without recording anything. Limit a prediction to a nonempty
subset of known choices when some options are unavailable.

Here the ferry is closed. The game saves while the player is still in the tunnel.

```python
from semblance import OutcomeLearner

routes = OutcomeLearner(["bridge", "tunnel", "ferry"])
forecast = routes.predict("rush", available=["bridge", "tunnel"])
assert forecast.probabilities["bridge"] == 0.5
token = routes.record("tunnel", context="rush")
routes = OutcomeLearner.restore(routes.save_bytes())
routes.resolve(token, 0.75)
routes.record("bridge", -0.25, "rush")
assert routes.predict("rush").expected["tunnel"] == 0.375
```

Record the action actually taken. Your game maps its consequence to [−1, 1].
Zero is an observed result. Omitting the consequence leaves a pending token.
Keep the token with the action and call `resolve` once on the same learner.
Tokens are local to each learner. `pending_feedback()` lists unresolved actions.
Invalid values and expired or repeated tokens raise an error without changing state.

A forecast distinguishes the probability of choosing a route from the estimated
consequences of taking it. A popular route can have poor results. `feedback` holds
the latest choice's consequence until the next record in that context. Then it
contributes to `expected`, a smoothed estimate that starts at `None` for each choice.
Use `decay=True` at construction to discount older evidence. See
[how prediction works](DESIGN.md#predicting-from-sequences) for late feedback.

The default `memory_limit` keeps up to 32 contexts and 32 pending tokens separately.
Recording in a new context at capacity evicts the least recently recorded context.
Eviction and `forget(context)` expire that context's tokens. When the pending list
fills, the next pending record displaces the oldest token.

<details>
<summary>Choice names and input order</summary>

Use nonblank UTF-8 names without nulls for choices and actions. Named histories
follow the same rule. Names compare exactly, so different Unicode spellings can
refer to different choices. Older snapshots retain their original keys.

Pass ordered iterables to both learners and to `predict(available=...)`.
Lists and generators work. Use `options.keys()` for dictionary insertion order
or `tuple("ab")` for single-letter choices. Bare strings and binary buffers are
invalid, as are mappings and sets. A learner's choices stay fixed. Copies have
independent feedback tokens.

</details>

### Counting choices

Use `PreferenceLearner` when you only need frequencies. Each choice starts with
one prior count. `observe` returns the prediction from before the new choice.

```python
from semblance import PreferenceLearner

routes = PreferenceLearner(["bridge", "tunnel"])
before = routes.observe("player", "rush", "tunnel")
assert before.probabilities["tunnel"] == 0.5
assert routes.predict("player", "rush").probabilities["tunnel"] == 2 / 3
```

Use `""` for both keys to share a table. You can change `retention` within [0, 1]
between observations or call `forget(agent, context)` to reset a table.
See [how counts change](DESIGN.md#counting-choices) for the C++ equivalent.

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

Use unique action names. With a learner, every eligible action must be one of its
choices. The score adds `learned` to your utility. This term is the predicted
choice probability times a signed `influence`, which defaults to zero.
If your objective depends on expected consequences, compute the utilities
yourself and omit the learner.

`scores` follows input order. `ranked` sorts eligible actions by descending score
and keeps input order on ties. If none qualify, `best` is `None`. C++ uses `std::nullopt`
for an excluded action or a missing winner. Evaluation leaves the learner unchanged.

### Generic agents

An [`Agent`](src/semblance/agent.py) can start empty. It needs no identity.
Here a depot receives a delivery. Both the observation and the state use `stock`.
Only the explicit update changes the balance.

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

An agent keeps the latest observation by default. Increase `memory_limit` to retain
more. Observations never trigger learning. The agent owns a copy of any learner
you supply, with its own limits. [Agent saves](DESIGN.md#save-compatibility) include
the retained observations and pending feedback.

<details>
<summary>Updating state and retrieving observations</summary>

Define dimensions at construction. Use `set` or `increment` for one change.
`update` accepts mappings or sequences of pairs. Each name can appear only once
across assignments and increments. Bounds are optional inclusive pairs with the
lower endpoint first. Any failure, including overflow or an unknown name, leaves
all values intact. `inspect()` returns a copy sorted by name.

Use [finite numbers](DESIGN.md#state-and-observations) and the same naming rules
as choices. Optional positions can represent turns or another game clock. They
can repeat in call order but cannot decrease. Omitting a position or forgetting
an observation leaves the last explicit position intact.

`recall()` returns retained observations oldest first. Pass a label to filter
them. `forget(label)` returns the number removed. In [C++](tests/consumer/main.cpp),
pass increments as the second argument to `update`. Copy `latest()` before the
next observation if you need it later. The agent owns the model that `learner()`
points to.

</details>

### Character simulation

Keep one [`Character`](src/semblance/character.py) per NPC. Send events in chronological
order using absolute simulation time in seconds. Timestamps can repeat. Idle NPCs need
no per-frame updates. Call `advance(time)` for recovery and stop the clock to pause.

`respond` records an experience and returns a decision for scoring actions. Use `observe`
to update memory and emotion without a decision.

`Character.evaluate_actions` skips unavailable actions. The first action with the
highest score wins. If none are available, `best` is `None` in Python or an empty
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

For [batch requests](src/semblance/batch.py), reuse the same tuple of actions.
`evaluate_batch(requests, best_only=True)` returns winners in request order.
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

</details>

Characters retain all experiences by default. For bounded histories and optional
physiology, see the [character model](DESIGN.md#character-simulation).
Save each character alongside the world state. Save any external learners separately.
Check [snapshot compatibility](DESIGN.md#save-compatibility) before upgrading a reader.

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

From the repository root, run `python examples/court.py`. Add `--play` to
petition Martin yourself. The [harbor replay](examples/harbor.py) shows how to
override a recommendation and resolve feedback after loading a checkpoint.
Run it with `python examples/harbor.py`.

## Design and limits

Choice prediction is experimental. In the [transfer evaluation](evaluation/results/learning.json),
adding earlier outcomes to immediate feedback fell short of the required accuracy
gain. The [design guide](DESIGN.md) explains the fitted model and its limits.
It also describes how the original NPC simulation uses game design heuristics.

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
