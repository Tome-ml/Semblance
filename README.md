<h1 align="center">
  <img src=".github/assets/semblance-logo.png" alt="Semblance" width="372">
</h1>

<div align="center">

![version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2FTome-ml%2FSemblance%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&color=111111&style=flat-square&labelColor=555555) ![python](https://img.shields.io/badge/python-3.12%2B-111111?style=flat-square&labelColor=555555) ![C++](https://img.shields.io/badge/C%2B%2B-20-111111?style=flat-square&labelColor=555555) ![license](https://img.shields.io/badge/license-Apache_2.0-111111?style=flat-square&labelColor=555555)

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

`memory_limit` bounds the event history, recall traces and remembered social event IDs. Without a limit these can grow indefinitely. Character contexts and social relationships retain at most 32 and 64 entries respectively. Bayesian expectations and Python preference histories keep each distinct key you supply.

Python's `replay()` starts a fresh character from the supplied observations. To reproduce a simulation that also uses `advance()`, `learn()` or external learners, repeat those calls with the same timing and inputs. In C++, `Character::save()` captures the character's current state, including its clocks.

## Predict choices (experimental)

Use one `OutcomeLearner` per actor. It estimates what the actor will do. Your game still chooses the action. Bayesian risk learning (`learning=True`) and categorical preferences (`PreferenceLearner` in Python, `Preferences` in C++) keep their existing behavior.

```python
from semblance import OutcomeLearner

model = OutcomeLearner(["inspect", "pass", "wait"], memory_limit=8)
prior = model.predict("port", available=["inspect", "pass"])
print(prior.probabilities, prior.entropy)
token = model.record("inspect", context="port")
model.resolve(token, -0.8)  # The result arrived later
model.record("wait", 0, "port")
restored = OutcomeLearner.restore(model.save())
forecast = restored.predict("port")
print(forecast.expected["inspect"], forecast.evidence["inspect"])
```

The last choice's feedback stays separate until the next choice in that context. Older observations estimate gain, loss frequency and severity. The model combines them with repeat behavior, streaks, recency, transitions and the latest historical result. Its fitted coefficients stay fixed. Counts and outcomes update online. `expected` shrinks historical means toward zero by one observation, `evidence` gives their support and `entropy` measures predictive uncertainty in nats. Unknown consequences have no outcome weight. Zero is observed neutral feedback.

The limit caps contexts and outstanding tokens separately. The oldest pending tokens expire first. At capacity, a new context replaces the one whose last choice was recorded earliest. Its pending tokens expire with it. Resolve a token once. Late evidence enters when received. Replay by repeating `record` and `resolve` in the original order. Save the learner separately from the character. Pass `decay=True` to discount historical evidence by 0.95 per later observed outcome of the same choice.

For a committed action, `guard.respond_choice(event, model, influence=0.2)` uses the event label as choice and location as context. With `learning=True`, it blends 20% of the prior probability across **all** configured choices into initiative and records the choice once. The `available` argument affects only that call to `predict()`. With learning off, `respond_choice` acts like `respond`.

Supply a signed consequence if known. Binary feedback stays in the Bayesian channel. An unknown consequence in `respond_choice` stays unknown. For delayed feedback, call `guard.respond(event)` and `model.record(event.label, context=event.location)` separately and keep the returned token for `resolve()`.

## Measure NPC update costs

Run the [Python benchmark](scripts/benchmark.py) on your target machine.

```sh
python scripts/benchmark.py --npcs 1000 --ticks 100
```

It reports median and 95th-percentile batch times for sustained pressure and for decisions with recall on or off. Each batch updates every NPC once after 32 warmup ticks. A separate pass estimates retained Python memory per NPC with a 32-event history. Use the batch times to budget how many characters can make decisions in one frame.

<details>
<summary>0.3.0 preference learner timings, memory and snapshot compatibility</summary>

At 10,000 NPCs, prediction and update with `OutcomeLearner` took 16.2 ms in C++ and 91.4 ms in Python at the 95th percentile, before saving. Spread updates across frames if the batch exceeds your budget. Both runtimes met the study limits of 20 µs per actor at batch p95 and 32 KiB retained per actor.

The benchmark used Windows 11 x64, a Core i5-13400F, Python 3.12.4 and MSVC 19.50 Release. Each batch visited every actor once, with four actions and three contexts. Times are **median / p95 milliseconds** over 31 batches after 32 warmup observations. Outcome recall ran without decay. The Bayesian update also returns a prediction from before the update.

| Runtime | Learner | NPCs | Predict | Update | Save | Predict + update | Bytes/NPC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C++ | Bayesian | 100 | 0.003 / 0.0031 | 0.0031 / 0.0032 | 0.0451 / 0.0523 | 0.0061 / 0.0064 | 216 |
| C++ | Outcome | 100 | 0.0925 / 0.106 | 0.0105 / 0.012 | 0.323 / 0.412 | 0.103 / 0.118 | 4840 |
| C++ | Bayesian | 1,000 | 0.0324 / 0.0331 | 0.0346 / 0.0349 | 0.531 / 0.602 | 0.0671 / 0.0697 | 216 |
| C++ | Outcome | 1,000 | 0.923 / 0.971 | 0.108 / 0.138 | 2.702 / 2.955 | 1.025 / 1.086 | 4840 |
| C++ | Bayesian | 10,000 | 0.304 / 0.325 | 0.362 / 0.374 | 4.838 / 5.038 | 0.667 / 0.688 | 216 |
| C++ | Outcome | 10,000 | 11.778 / 12.284 | 3.671 / 4.084 | 31.285 / 32.167 | 15.535 / 16.241 | 4840 |
| Python | Bayesian | 100 | 0.089 / 0.101 | 0.135 / 0.148 | 0.452 / 0.482 | 0.227 / 0.245 | 1527 |
| Python | Outcome | 100 | 0.675 / 0.752 | 0.096 / 0.109 | 2.737 / 3 | 0.771 / 0.857 | 5695 |
| Python | Bayesian | 1,000 | 0.908 / 0.993 | 1.359 / 1.476 | 4.564 / 4.863 | 2.256 / 2.453 | 1500 |
| Python | Outcome | 1,000 | 6.912 / 7.741 | 0.972 / 1.094 | 27.421 / 29.481 | 7.904 / 8.826 | 5783 |
| Python | Bayesian | 10,000 | 9.078 / 11.648 | 13.732 / 22.662 | 44.861 / 62.098 | 22.769 / 33.963 | 1497 |
| Python | Outcome | 10,000 | 72.121 / 80.376 | 10.834 / 11.562 | 284.615 / 299.991 | 83.274 / 91.413 | 5792 |

Retained bytes after warmup count traced allocations in Python and requested bytes in C++, excluding C++ allocator overhead. Saving all three contexts took 1,770 bytes in Python (JSON) and 1,529 in C++ (binary) for outcome recall, versus 247 and 180 for Bayesian preferences.

Python and C++ agreed within 2.22 × 10⁻¹⁶ across 1,113 comparisons covering both decay settings and snapshot restores. The installed SDK read character and preference snapshots from `50a31cb` and `00de965` (SC01, SC02 and SP01). Python restored both revisions’ preference counts. Each language has its own `OutcomeLearner` snapshot format.

Run the Python command for 100, 1,000 and 10,000 NPCs. The [native benchmark](scripts/benchmark.cpp) runs all three sizes. The executable path below is for Visual Studio.

```sh
python scripts/benchmark.py --learning --npcs 1000 --ticks 31
cmake -S . -B build/check -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/check --config Release --target semblance_benchmark
build/check/Release/semblance_benchmark.exe
```

</details>

## C++ SDK

Download the Windows x64 SDK from [Releases](https://github.com/Tome-ml/Semblance/releases/latest) or build from source with CMake 3.22+ and a C++20 compiler.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/native --config Release
cmake --install build/native --config Release --prefix "$PWD/build/sdk"
```

Set `CMAKE_PREFIX_PATH` to the SDK directory and link the static library.

```cmake
find_package(Semblance CONFIG REQUIRED)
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

```cpp
semblance::OutcomeLearner model({"inspect", "pass", "wait"}, 8);
auto prior = model.predict("port", {"inspect", "pass"});
auto token = model.record("inspect", {}, "port");
model.resolve(token, -0.8);
model.record("wait", 0, "port");
auto restored = semblance::OutcomeLearner::restore(model.save());
```

## Research

Bayesian preferences remain the default. Across three independent tasks (1,241 participant records and 178,744 predictions), `OutcomeLearner` predicted the next choice correctly 72.906% of the time with decay and 72.882% without. A simpler model using choice history, immediate feedback and one historical payoff mean reached 72.898%. Neither variant beat every simpler model by the required percentage point, so enhanced recall remains opt-in. These tests measured human choices. NPC realism and player engagement still need gameplay tests.

<details>
<summary>Choice prediction, independent validation and reproduction instructions</summary>

**Development.** The [Iowa Gambling Task archive](https://osf.io/8t7rm/) from [Steingroever et al.](https://openpsychologydata.metajnl.com/articles/10.5334/jopd.ak) ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)) informed the design. It yielded 65,908 predictions from 617 people. The original outcome score reached 34.93% accuracy, choice frequency 41.88% and repetition 48.86%. The enhanced model with decay reached 57.04% accuracy and 1.0305 log loss in sample. Holding out one study at a time gave 56.91% and 1.0333. It beat the immediate-feedback model in eight of ten studies. An earlier experiment reported 57.21% and 1.0307, but its patch and coefficients were unavailable for verification.

**Independent tests.** We froze the [protocol](evaluation/learning_protocol.json) and fitted coefficients locally before scoring three [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) datasets. There was no external preregistration. Each person counted equally within a dataset and each dataset equally overall. Choice history plus immediate feedback scored 72.592%. Adding older outcomes with decay had different effects by task.

- [Bahrami and Navajas, four arms](https://doi.org/10.17605/OSF.IO/F3T2A) — **+1.28 points**. The file contained 965 IDs despite the guide’s count of 975. Three lacked consecutive eligible trials, leaving 962 people and 135,794 predictions.
- [Two-arm task by Findling et al., released by Wyart](https://doi.org/10.5281/zenodo.12532395) — **+0.37 points** across 230 people and 32,660 predictions with partial feedback. An exponentially weighted payoff alone beat enhanced recall on both bandit tasks.
- [TNU Zurich, reversal learning](https://doi.org/10.5281/zenodo.10066829) — **−0.71 points** across 49 people and 10,290 predictions after excluding one truncated log. Both variants lost overall. With decay, accuracy trailed immediate feedback over the first five visits after a reversal (75.40% versus 75.76%) and led later, when fewer observations remained.

No exact choice and reward sequence appeared in multiple studies. Anonymous IDs cannot rule out participant overlap. Copies of the development archive provide no independent evidence. We excluded [Zapata et al.](https://github.com/JulietaZapata/IGTandMetacognition) because reuse terms were unclear. Transfer to another Iowa Gambling Task cohort remains untested. This repository contains no participant records.

**Uncertainty.** With decay, the gain over original outcome recall was 11.247 percentage points (adjusted interval 8.519 to 15.437). Against immediate feedback plus the prior mean, the gain was just 0.008 points (−1.590 to 1.737). Both variants passed the log loss and calibration checks, but neither showed a reliable advantage across all tasks. Decay added 0.024 points, below its separate 0.2-point threshold, and slightly increased log loss. It defaults to off.

The analysis used 10,000 paired bootstrap draws across datasets and people, a jackknife over development studies and a Bonferroni adjustment for 33 contrasts. Three test datasets and sparse bootstrap tails limit precision. The Rescorla–Wagner comparison was especially sensitive to the omitted study. Fractional credit for ties gives uniform predictions zero calibration error by construction.

**Feature checks.** Removing immediate feedback cost 0.58 points (descriptive 95% interval 0.11 to 1.19). Loss severity helped on average, but its interval included zero. Removing loss frequency or visit recency improved average accuracy. Transitions and the latest historical outcome had mixed effects. Both bandit tasks paid only positive rewards, so changes from removing loss features there reflect refitting. These exploratory comparisons do not justify tuning on the test data.

The [full results](evaluation/learning_results.json) include scores for all 25 models, participant comparisons, reversal windows, intervals, coefficients and hashes. See the [dataset provenance](evaluation/provenance.json) and protocol for source checksums, exclusions and scoring rules.

**Reproduce the study.** In a separate environment, set `OPENBLAS_NUM_THREADS=1` before running both steps. The first fits the development archive. The second verifies the frozen fit, sources and environment before scoring the independent data. Both use checksummed downloads outside the checkout.

```sh
python -m pip install -e . --group research
python -m evaluation.learning fit --root ../semblance-data
python -m evaluation.learning test --root ../semblance-data
```

</details>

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

Use `again` for gameplay alone. The full run also downloads the survey data and the [Iowa Gambling Task](evaluation/choices.py) benchmark (`choices`). See the [protocol](evaluation/protocol.json) for scoring and experimental controls. The [0.2.0 report](https://github.com/Tome-ml/Semblance/blob/00de965854bdb4f92b6dbb919fbcb7d867da39cf/evaluation/results.json) had four stale source hashes. Rerunning all five studies reproduced the scores. Only timings and memory measurements changed. The 0.1.0 report remains unverified because its recorded base revision, `d44a6c2`, is unavailable.

</details>

## Releases

Set `project.version` in `pyproject.toml` to a stable `MAJOR.MINOR.PATCH`. During initial development, use a patch for fixes, research corrections and behavior-preserving optimizations, and a minor for new features or meaningful API changes. Reserve 1.0.0 for the stable API and later major releases for incompatible changes.

A push to `main` publishes the tested Windows SDK and wheel after all checks pass if the version exceeds the latest stable GitHub release. If CI fails, the next push can release the same version. Pull requests, manual runs and already published versions only verify. Release notes use commit subjects and merged PR titles since the previous release. Use `research: …` for findings or `BREAKING CHANGE: …` for incompatibilities.

## License

Semblance is licensed under [Apache 2.0](LICENSE). Research datasets retain their original licensing terms.

<p align="center">
  <a href="https://tome.ml"><img src=".github/assets/tome.ml-logos.gif" alt="Tome.ml" width="170"></a>
</p>
