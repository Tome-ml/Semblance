<h1 align="center">
  <img src=".github/assets/semblance-logo.png" alt="Semblance" width="372">
</h1>

<div align="center">

![version](https://img.shields.io/badge/version-0.2.0-111111?style=flat-square&labelColor=555555) ![python](https://img.shields.io/badge/python-3.12%2B-111111?style=flat-square&labelColor=555555) ![C++](https://img.shields.io/badge/C%2B%2B-20-111111?style=flat-square&labelColor=555555) ![license](https://img.shields.io/badge/license-Apache_2.0-111111?style=flat-square&labelColor=555555)

</div>

Semblance is an open-source game AI library for Python and C++20 that simulates NPC memory and emotions. Optional machine learning lets characters adapt their behavior through experience.

Characters can respond to social cues and accumulate physical strain. Optional learning features estimate risk from past outcomes and track player preferences. Python supports deterministic event replay. The C++ SDK can save and restore character state.

## Try the checkpoint

With Python 3.12 or later, run the [demo](examples/harbor.py) from the repository root. It needs no datasets or third-party runtime dependencies.

```sh
python -m pip install .
python examples/harbor.py
```

The replay shows two guards facing identical shipments. Only one uses recall. Try `python examples/harbor.py --play` and enter `smuggle` twice. Use `switch` to send a different courier or `wait` to see memories fade.

## Python

You can also install the wheel from [Releases](https://github.com/Tome-ml/Semblance/releases/latest). This example uses the demo's inspection rule. The threshold belongs to the game.

```python
from semblance import Character, Experience

guard = Character("guard", memory_limit=32)
guard.advance(0)
guard.advance(10, demand=0.6)
guard.observe(Experience(10, "delivery", 0, 0, consequence=-1, location="port", other_id="Ada"))

guard.advance(40)
shipment = Experience(40, "delivery", 0, 0.2, danger=0.4, location="port", other_id="Ada")
decision = guard.respond(shipment)
print("inspect" if decision.avoidance >= 0.38 else "pass")
```

- Call **`advance(t, demand=x)`** in chronological order. Time is in seconds and pressure ranges from 0 to 1 over the preceding interval. In quiet conditions, arousal halves every 60 seconds by default.
- Call **`respond()`** once per distinct event, or **`observe()`** to record it without requesting a decision. Positive impulses scale with remaining arousal capacity. Recall requires the same event label. Both `location` and `other_id` must also match.
- Set **`consequence`** between −1 (harm) and +1 (benefit). Use 0 for a neutral outcome or omit the field if the outcome is unknown. Each outcome influences later encounters only. Remembered harm can offset the calming effect of familiarity. Inspect `decision.appraisal.expected_consequence` for the signed estimate based on prior outcomes. A zero `outcome_support` means no evidence.
- Set `recall=False` on a response to ignore memory, or `recall_outcomes=False` on the character to use familiarity alone.
- Enable **`learning=True`** to update Bayesian risk estimates. Use a binary `adverse_outcome` (`outcome` in C++) in place of `consequence`, or call `guard.learn("delivery", adverse=True)` for separate evidence. Record each result once.

## Measure NPC update costs

Run the [Python benchmark](scripts/benchmark.py) on your target machine.

```sh
python scripts/benchmark.py --npcs 1000 --ticks 100
```

It reports median and 95th-percentile batch times for sustained pressure and for decisions with recall on or off. Each batch updates every NPC once after 32 warmup ticks. A separate pass estimates retained Python memory per NPC with a 32-event history. Use the batch times to budget how many characters can make decisions in one frame.

## C++ SDK

Download the Windows x64 SDK from [Releases](https://github.com/Tome-ml/Semblance/releases/latest) or build from source with CMake 3.22+ and a C++20 compiler.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/native --config Release
cmake --install build/native --config Release --prefix "$PWD/build/sdk"
```

Set `CMAKE_PREFIX_PATH` to the SDK directory and link the static library.

```cmake
find_package(Semblance 0.2.0 EXACT CONFIG REQUIRED)
target_link_libraries(consumer PRIVATE Semblance::semblance)
```

Include `<semblance/semblance.hpp>` and rebuild your application with the matching SDK.

```cpp
semblance::Character guard("guard", {}, false, 32);
guard.advance(0);
guard.advance(10, 1, 0.6);
guard.observe({.time = 10, .label = "delivery", .valence = 0, .arousal = 0,
               .consequence = -1, .location = "port", .other_id = "Ada"});
guard.advance(40);
auto decision = guard.respond({.time = 40, .label = "delivery", .valence = 0, .arousal = 0.2,
                               .danger = 0.4, .location = "port", .other_id = "Ada"});
bool inspect = decision.avoidance >= 0.38;
```

## Research

<details>
<summary>Gameplay benchmarks and reproduction instructions</summary>

We compared simulated arousal with [AGAIN](https://doi.org/10.1109/TAFFC.2022.3188851) player ratings across nine games. We fit models and tie thresholds on 79 players, then scored 45 others equally across 392 sessions. Direction measures agreement between successive three-second windows. Calibration treats small predicted changes as ties. Balanced accuracy gives each direction equal weight after calibration.

| Model | Spearman ρ | Direction | Calibrated | Balanced |
| --- | ---: | ---: | ---: | ---: |
| Elapsed time | 0.2940 | 37.04% | 37.04% | 33.33% |
| Cumulative activity | 0.2952 | 38.09% | 38.22% | 34.97% |
| Time + activity (baseline) | 0.2940 | 37.04% | 38.20% | 35.00% |
| Linear telemetry model | 0.3036 | 35.48% | 37.88% | 37.78% |
| Sustained demand only | 0.2919 | 36.20% | 41.38% | 36.62% |
| Semblance without recall | 0.2804 | 35.49% | 38.36% | 36.40% |
| Semblance with familiarity | 0.2736 | 35.12% | 38.31% | 36.54% |
| Semblance with outcome recall | 0.2696 | 35.09% | 38.20% | 36.51% |
| Semblance with shuffled outcomes | 0.2725 | 35.01% | 38.08% | 36.49% |
| Baseline + Semblance without recall | 0.3093 | 36.21% | 41.70% | 37.24% |
| Baseline + Semblance with familiarity | 0.3084 | 36.35% | 41.53% | 37.19% |
| Baseline + Semblance with outcome recall | 0.3085 | 36.31% | 41.56% | 37.37% |

Standalone Semblance trailed cumulative activity. The highest rank correlation came from the combined model without recall. With outcome recall, the combined model beat a constant forecast (38.87%) on calibrated direction accuracy but detected only 4.8% of decreases. The AGAIN results are exploratory because the evaluation players have been examined before.

To reproduce the [results](evaluation/results.json), place the five authorized [AGAIN files](evaluation/provenance.json) under `../semblance-data/data/again/`, preserving the listed paths. Run these commands from the repository root.

```sh
python -m pip install -e . numpy==2.3.5
python -m evaluation.validate all --root ../semblance-data
```

Use `again` for gameplay alone. The full run also downloads the survey data and the optional [Iowa Gambling Task](evaluation/choices.py) benchmark (`choices`). See the [protocol](evaluation/protocol.json) for scoring and experimental controls.

</details>

## License

Semblance is licensed under [Apache 2.0](LICENSE). Research datasets retain their original licensing terms.

<p align="center">
  <a href="https://tome.ml"><img src=".github/assets/tome.ml-logos.gif" alt="Tome.ml" width="170"></a>
</p>
