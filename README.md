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

Semblance is game AI middleware that gives NPCs psychological continuity.

An NPC can face the same choice twice and respond differently because of what happened
the first time. Optional online learning lets the NPC update its expectations as outcomes
become known. Your game supplies the available actions and decides when to ask for a
recommendation. You choose which action to carry out.

## Features

- Personality shapes emotional responses. An optional physiology model tracks strain and recovery.
- NPCs recall similar encounters and form relationships through events they experience or witness.
- You can see how much each goal and relationship contributes to an action's score.
- Bayesian learning runs locally. Choice prediction and behavioral adaptation are experimental.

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

Martin tracks trust separately for each courtier. Alice's broken promise has no effect on
his trust in Robert. Learning is off in this replay. Turning off recall changes the scores
but leaves the relationships and recommendations intact.

[Run the replay](#python) or add `--play` to cast the vote yourself.

## Getting started

### Godot

For [Godot 4.7.x](integrations/godot/README.md) on Windows or Linux x86-64, download
`Semblance-<version>-Godot.zip` from [Releases][release]. Close the editor and extract
the ZIP beside `project.godot`.

### Python

Activate a Python 3.12+ virtual environment and run the replay from the repository root.

```sh
python -m pip install .
python examples/court.py
```

If you only need the library, download the dependency-free `*-py3-none-any.whl` from
[Releases][release] and pass its filename to `python -m pip install`. On Windows x64 with
CPython 3.12, you can also install the native wheel from the SDK's `python/` directory.

To build the extension from source, install the Python development headers and the C++ tools
listed below, then run `python -m pip install ./native/python`.

Set `SEMBLANCE_BACKEND` before importing Semblance. Choose `python` to skip the extension
or `native` to require it. The default, `auto`, falls back to Python only if the extension
is missing. After import, `semblance.backend` tells you which backend is running.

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

Keep one [`Character`](src/semblance/__init__.py) per NPC. Send events in chronological
order using absolute simulation time in seconds. Events can share a timestamp.
Idle NPCs need no per-frame updates. Call `advance(time)` for recovery between events
and stop the simulation clock to pause.

`respond` records an experience and returns a decision you can use to score actions.
Call `observe` when you only need to record the experience and update the NPC's emotions.

Set `available` to false to exclude an action. The first action with the highest score
wins. If none are available, `best` is `None` in Python or an empty `std::optional` in C++.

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

Pass `physiology=Profile()` when creating the character to enable physiology.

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

Give each courtier a stable `other_id`. Set it on an action or pass it to the evaluation
to tell Semblance which [relationship](src/semblance/social.py) to use. When Alice breaks
her promise, call `interact` with her ID and `reliability=0`. Reuse the event ID on retries.
For the clerk who witnessed the vote, set `recipient_id` to Martin's ID.

[Recall](src/semblance/memory.py) matches the label and location for that courtier.
The weight of the evidence halves every 120 seconds. Set `memory_limit` to cap the number
of experiences an NPC keeps. Relationships have a separate limit of 64 contacts by default.
At that limit, a new contact replaces the least recently updated one.

Use `explain` to inspect the [score breakdown](src/semblance/actions.py). Each active goal
adds `alignment × priority × motivation × (1 − progress)`. For supporting Alice, Martin's
ambition adds 0.60 to the score and his concern for the duke's confidence subtracts 0.15.

With `learning=True`, an untagged experience with an `adverse_outcome` updates the NPC's
expectations. A signed `consequence` affects recall instead. Omit both fields if the outcome
is unknown.

For experimental [adaptation](src/semblance/adaptation.py), assign strictly increasing
`adaptation_id` values. If feedback arrives later, call `resolve_adaptation` before the next
tagged cue with the same label.

The experimental [OutcomeLearner](src/semblance/learning/outcomes.py) estimates how likely
Martin is to take each action. With learning enabled, set `influence` in [0, 1] to control
how much that probability contributes to the score.

During the tax audit, the duke overrides Martin's advice and orders a hearing. Pass the
action Martin takes to `record`. Save the learner and the returned token separately
from the character. Call `resolve(token, consequence)` once with feedback in [−1, 1] before
the learner evicts the token or its context. By default it keeps up to 32 contexts and
32 pending tokens.

</details>

Save character snapshots with your game's world state. Python `bytes` and C++ binary
`std::string` use the same [SC01 through SC06 formats](src/semblance/_snapshot.py).
Keep the current character until the new one loads successfully. Python saves learners
as text and C++ saves them as binary data.

## Performance

The [benchmarks](benchmarks/README.md) measure how long it takes to update NPCs and score
actions as the population grows. They time the C++ SDK separately from calls through Python.

[release]: https://github.com/Tome-ml/Semblance/releases/latest

## Built with Semblance

[Human Factor](https://github.com/Tome-ml/Human-Factor), a single-player AI mod for
*Ready or Not*, uses Semblance to track how often an NPC hesitates after spotting an
officer. That history can affect how the NPC responds at the next encounter.

[Download on Nexus Mods](https://www.nexusmods.com/readyornot/mods/10105)

## License

[Apache License 2.0](LICENSE)

<p align="center">
  <a href="https://tome.ml">
    <img src=".github/assets/tome.ml-logos.gif" alt="Tome.ml" width="170">
  </a>
</p>
