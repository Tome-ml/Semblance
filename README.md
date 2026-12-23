<h1 align="center">
  <img src=".github/assets/semblance-logo.png" alt="Semblance" width="372">
</h1>

<div align="center">

![version](https://img.shields.io/badge/version-0.1.0-111111?style=flat-square&labelColor=555555) ![python](https://img.shields.io/badge/python-3.12%2B-111111?style=flat-square&labelColor=555555) ![C++](https://img.shields.io/badge/C%2B%2B-20-111111?style=flat-square&labelColor=555555) ![license](https://img.shields.io/badge/license-Apache_2.0-111111?style=flat-square&labelColor=555555)

</div>

Semblance is an open-source game AI library for Python and C++20 that simulates NPC memory and emotions. Optional machine learning lets characters adapt their behavior through experience.

## Features

- **Emotional simulation** models fear and recovery based on personality and experience.
- **Character memory** influences reactions to familiar events.
- **Online machine learning** updates risk estimates using Bayesian inference.
- **Social behavior** accounts for interactions between characters.
- **Physiology** simulates accumulated strain under pressure.
- **Preference learning** estimates player choices from previous decisions.
- **Deterministic simulation** supports event replay in Python and state persistence in C++.

## How it works

Pass events to `respond()` in chronological order. Semblance evaluates each experience against the character's personality and memories, then returns behavioral scores such as hesitation and avoidance.

Your game decides how the NPC acts. When the outcome is known, call `learn()` to update the character's expectations.

## Python quickstart

Install the wheel from the [latest release](https://github.com/Tome-ml/Semblance/releases/latest) or run `python -m pip install .` from the repository root using Python 3.12+.

```python
from semblance import Character

guard = Character("guard", learning=True)

before = guard.expectation("ambush").probability
after = guard.learn("ambush", adverse=True).probability

print(f"Estimated risk: {before:.1%} to {after:.1%}")
```

```text
Estimated risk: 50.0% to 66.7%
```

## C++ SDK

Download the Windows x64 SDK from [Releases](https://github.com/Tome-ml/Semblance/releases/latest) or build from source with CMake 3.22+ and a C++20 compiler.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/native --config Release
cmake --install build/native --config Release --prefix "$PWD/build/sdk"
```

Set `CMAKE_PREFIX_PATH` to the SDK directory and link the static library.

```cmake
find_package(Semblance 0.1.0 EXACT CONFIG REQUIRED)
target_link_libraries(consumer PRIVATE Semblance::semblance)
```

Include `<semblance/semblance.hpp>` in your application.

## Research and limitations

Semblance explores whether psychological continuity and machine learning can make NPC behavior more believable.

### Emotional continuity

We evaluated Semblance using the [AGAIN dataset](https://doi.org/10.1109/TAFFC.2022.3188851), comparing simulated arousal against player ratings across nine video games. The evaluation included 392 sessions from 45 held-out participants.

| Model | Spearman correlation |
| --- | ---: |
| Event model without recall | 0.157 |
| Event model with recall | 0.160 |
| Elapsed time alone | 0.294 |
| Cumulative event activity | 0.295 |

Memory recall slightly improved predictions, although elapsed time alone performed better. Simulated arousal reached its upper limit in 81.5% of observation windows with recall enabled.

Across three separate experience sampling studies, recent emotional ratings improved predictions beyond each participant's historical average and survey schedule.

### Limitations

Semblance remains experimental. Emotional recovery follows fixed equations, and learning depends on the quality of outcomes supplied by the game.

The AGAIN evaluation excluded online learning. Whether adaptive NPCs improve realism or player engagement remains an open research question.

[Evaluation protocol](evaluation/protocol.json) · [Results](evaluation/results.json) · [Data sources](evaluation/provenance.json)

## License

Semblance is licensed under [Apache 2.0](LICENSE). Research datasets retain their original licensing terms.

<p align="center">
  <a href="https://tome.ml"><img src=".github/assets/tome.ml-logos.gif" alt="Tome.ml" width="170"></a>
</p>
