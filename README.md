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

Semblance is character simulation and machine learning middleware for video games.

An NPC can face the same choice twice and respond differently because of what happened
the first time. Your game supplies the available actions and decides whether to follow
the NPC's recommendation.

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

Alice's broken promise has no effect on Martin's trust in Robert. Learning is off
during the vote. Disabling recall changes the scores but leaves the relationships and
recommendations intact.

[Run the replay](#python) or add `--play` to petition Martin yourself.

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

Use `OutcomeLearner` to predict the next choice in a context. It needs at least two
distinct, nonempty choice names. Your game decides what a context means and which
choice to record. The learner needs no character or clock.

```python
from semblance import OutcomeLearner

routes = OutcomeLearner(["bridge", "tunnel"])
forecast = routes.predict("rush hour")
token = routes.record("tunnel", context="rush hour")
routes.resolve(token, 0.75)
```

Supply a consequence in [−1, 1] when recording a choice or resolve its token once
when the result arrives. The default memory limit keeps up to 32 contexts and
32 pending tokens. Evicting a context also expires its tokens. Use `PreferenceLearner`
for categorical counts without feedback (`Preferences` in C++ uses one table per context).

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

Give each courtier a stable `other_id`. Pass it to `evaluate_actions` or set it on the
action. When Alice breaks her promise, call `interact` with her ID and `reliability=0`.
Reuse the event ID on retries. For a [witness](src/semblance/social.py), set `recipient_id`
to Martin's ID. Set `memory_limit` to bound experience history. Relationships default
to 64 contacts, evicting the least recently updated first.

Use `explain` for the [score breakdown](src/semblance/actions.py). In the court replay,
Martin's ambition adds 0.60 for supporting Alice. His concern for the duke's confidence
subtracts 0.15.

With `learning=True`, an untagged [experience](src/semblance/memory.py) with an
`adverse_outcome` updates expectations. A signed `consequence` affects recall instead.
Omit both fields for unknown outcomes.

The [tax audit](examples/court.py) demonstrates two experimental features. With
`adaptation=True`, give tagged cues strictly increasing positive `adaptation_id` values.
Call `resolve_adaptation` before the next tagged cue with the same label.

For [choice prediction](src/semblance/learning/outcomes.py), record the action actually
taken. Save the learner and pending token separately. Resolve each token once with a
consequence in [−1, 1] before the token or context expires.

</details>

Save character snapshots with your game's world state. Python `bytes` and C++ binary
`std::string` use the same [SC01 through SC06 formats](src/semblance/_snapshot.py).
Keep the current character until the new one loads successfully. Python saves learners
as text and C++ saves them as binary data.

[release]: https://github.com/Tome-ml/Semblance/releases/latest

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
