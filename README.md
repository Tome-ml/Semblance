<h1 align="center">
  <img src=".github/assets/semblance-logo.png" alt="Semblance" width="372">
</h1>

<div align="center">

![version](https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2FTome-ml%2FSemblance%2Fmain%2Fpyproject.toml&query=%24.project.version&label=version&color=111111&style=flat-square&labelColor=555555) ![python](https://img.shields.io/badge/python-3.12%2B-111111?style=flat-square&labelColor=555555) ![C++](https://img.shields.io/badge/C%2B%2B-20-111111?style=flat-square&labelColor=555555) ![license](https://img.shields.io/badge/license-Apache_2.0-111111?style=flat-square&labelColor=555555)

</div>

Semblance helps NPCs choose between actions in Python and C++20. A harbor guard can wave one merchant through and inspect another's shipment because of the promises each has kept or broken.

Your game controls which actions are available and which one the NPC takes. You decide when the character learns the outcome.

Each character keeps its own relationships and goals. Personality, emotion, memories and physical strain shape how it reacts. Python supports deterministic replay and C++ can save the whole character.

## Try the checkpoint

With Python 3.12 or later, run the [demo](examples/harbor.py) from the repository root. It needs no datasets or third-party runtime dependencies.

```sh
python -m pip install .
python examples/harbor.py
```

The radio is offline, so neither guard can call for backup. Try `python examples/harbor.py --play` and enter `smuggle` twice. The guard who remembers the first shipment inspects the second one. The other guard lets it through. Use `switch` to send a different courier or `wait` to see memories fade.

Enter `alarm` to compare the merchants on the same sealed crate. Watch how Ada's broken promise changes the recommendation and how little Mira knows from witnessing just that incident. Gunfire interrupts the warehouse patrol at 50%. When the danger passes, the guard resumes the patrol.

## Remember a person

Use stable IDs from your game. Here Ada keeps a promise to the guard. Later the guard sees Ada protect Eli. Only the guard's opinion of Ada changes.

```python
from semblance import Action, Character, Experience, Goal, Interaction

guard = Character("guard")
guard.interact(Interaction(1, "promise", "Ada", reliability=1))
guard.interact(Interaction(2, "rescue", "Ada", recipient_id="Eli", benefit=1, weight=0.5))
ada = guard.relationship("Ada")
print(ada.trust, ada.affinity, ada.direct.count, ada.witnessed.count)
guard.set_goal(Goal("protect Ada"))
guard.update_goal("protect Ada", motivation=max(0, ada.affinity))
decision = guard.respond(Experience(3, "request", 0, 0.1, other_id="Ada"))
options = [Action("escort", trust=1, goals={"protect Ada": 1}), Action("wait", bias=0.3)]
result = guard.evaluate_actions(decision, options, other_id="Ada", explain=True)
escort = result.scores[0]
print(result.best, escort.social.trust, escort.social_utility, escort.goal_utility)
guard.interact(Interaction(4, "arrival", "Ada", reliability=0))
saved = guard.save_relationships()
guard.restore_relationships(saved)
assert guard.relationship("Ada").trust == 0
```

The game confirmed a missed commitment at arrival. Record the outcome only when the guard can observe it. The C++ version uses the same inputs.

```cpp
#include <semblance/semblance.hpp>
#include <algorithm>
#include <iostream>

int main() {
    using namespace semblance;
    Character guard("guard");
    guard.interact({.time=1, .event_id="promise", .other_id="Ada", .reliability=1});
    guard.interact({.time=2, .event_id="rescue", .other_id="Ada", .benefit=1,
                    .recipient_id="Eli", .weight=0.5});
    auto ada = guard.relationship("Ada");
    std::cout << ada.trust() << " " << ada.affinity() << " " << ada.witnessed.count << "\n";
    guard.set_goal({"protect Ada"});
    guard.update_goal("protect Ada", {.motivation=std::max(0.0, ada.affinity())});
    auto decision = guard.respond({.time=3, .label="request", .arousal=0.1, .other_id="Ada"});
    std::vector<Action> options{
        {.name="escort", .goals={{"protect Ada", 1}}, .trust=1},
        {.name="wait", .bias=0.3}};
    auto result = guard.evaluate_actions(decision, options, nullptr, "", 0, true, "Ada");
    const auto &escort = result.scores.front();
    std::cout << *result.best << " " << escort.social->trust << " "
              << escort.social_utility << " " << escort.goal_utility << "\n";
    guard.interact({.time=4, .event_id="arrival", .other_id="Ada", .reliability=0});
    auto restored = Character::restore(guard.save());
    return restored.relationship("Ada").trust() != 0;
}
```

### What the guard knows

`other_id` identifies the actor. Omit `recipient_id` for a direct encounter. Supply it when the character personally saw the actor affect someone else. The observer, actor and witnessed recipient must be distinct. A witness can give the same event less weight. Nobody else receives a copy.

| Input | What to report | Estimate |
| --- | --- | --- |
| `reliability` | 0 for a broken commitment, 1 for one kept | `trust` runs from unreliable to reliable |
| `benefit` | −1 for a loss, 0 for a neutral result, +1 for help | `affinity` runs from dislike to liking |
| `harm` | 0 for observed safety, 1 for observed danger | `threat` runs from safe to dangerous |
| `weight` | Evidence strength greater than 0 and at most 1, default 1 | `familiarity` measures total exposure |

Fractional observations are allowed. Omit any unknown input. An encounter with no outcomes increases only exposure and the channel count. A broken promise can reduce trust while leaving threat unchanged. Use separate observations for separate facts. A character's fear alone supplies no evidence about the other person's intentions.

All estimates start at zero. For each outcome, let `W` be the sum of weights reporting that outcome and `S` the sum of weight times value. Add the direct and witnessed totals before calculating the estimate.

```text
trust or threat = (2S − W) / (2 + W)
affinity        = S / (2 + W)
confidence      = W / (2 + W)
familiarity     = total exposure / (2 + total exposure)
```

Trust and threat center the uniform Beta(1, 1) posterior mean on zero. Affinity uses a signed mean with two units of neutral prior weight. All three lie in [−1, 1]. Each estimate already includes its confidence, the fraction of total weight supplied by observations. For example, one kept promise gives +1/3 trust and three give +3/5. One breach then brings it back to +1/3. Equal opposing evidence can give zero trust with high confidence.

Inspect `direct` and `witnessed` for each channel's `count`, `exposure`, weighted sums and corresponding weights such as `reliability_weight`. A relationship retains `last_time` and `last_witnessed_recipient`. Keep the original events in your game if you need every recipient or a replay.

### Use that history

* Give an action signed weights for `trust`, `affinity`, `familiarity` or `threat`. Supply a target on the evaluation or override it per action, for example `Action("help Eli", other_id="Eli", affinity=1)`. A nonzero weight requires a target. `Experience.other_id` scopes event recall separately. You can reevaluate one decision against different people.
* Set goal motivation explicitly. The example uses affinity for the goal and trust for the action. To avoid counting affinity twice, leave its action weight at zero. Goals retain their progress and active flag until the game updates them.
* Set `use_trust=True` on a `SocialSignal` to multiply the usual susceptibility by `1 + trust`, capped at 1, before applying intensity and social load. The source's recent cues still affect agreement and habituation when recall is on. Only an independently confirmed interaction can change reliability. Use a separate external prior only if it adds independent information.

Recording an interaction works with learning off. It leaves emotional and physical state, experience counts and learners alone. Use `respond` for the emotional event and `interact` for the specific evidence. The scoring weights, signal adjustment and goal choices are gameplay rules. The studies below did not test this relationship model.

### Retention and saves

Use case-sensitive IDs of 1 to 64 printable ASCII characters with at least one non-space character. Supply finite, nonnegative simulation seconds in nondecreasing interaction order. Trust-aware signals must be at least as recent as the latest interaction. An unknown person reads as neutral without taking a slot.

Each character retains up to 64 people. Set `relationship_limit` from 1 to 64 (the final C++ constructor argument). At capacity the next new person replaces the one least recently updated, with call order breaking time ties. Reads and signals never change this order. Evidence persists through absences and emotional recovery. Call `forget_relationship(id)` to remove it. Reintroducing that person starts from zero. Earlier experiences and recent cue traces keep their own lifetimes.

`interact` returns false for a duplicate among the character's last 64 accepted interaction IDs, across both channels and all people. Forgetting someone keeps those IDs. Once an ID leaves this window it can be accepted again. Signal IDs use a separate window. A relationship accepts at most 2⁵³ − 1 observations across its two channels.

Python's `save_relationships()` returns SR01 JSON for the same character ID. `restore_relationships()` validates the complete snapshot before replacing the evidence, capacity, clock, recent IDs and eviction order. It leaves goals, earlier cue traces and other state alone. For a replay, include interactions alongside signals and experiences in their original order. Interactions produce no extra decisions. To continue a game, reissue those calls on a new character, including explicit removals, or restore the saved relationship state at the checkpoint.

## Choose an action

You can also install the Python wheel from [Releases](https://github.com/Tome-ml/Semblance/releases/latest). Call `respond` once per event. Reuse the decision whenever a goal or an available action changes. In this example the game accepts the first recommendation, then confirms the loading bay is secure.

```python
from semblance import Action, Character, Experience, Goal, OutcomeLearner

guard = Character("guard", learning=True)
guard.set_goal(Goal("warehouse", priority=0.6))
guard.set_goal(Goal("safety", motivation=0))
history = OutcomeLearner(["patrol", "cover", "backup"])
actions = [
    Action("patrol", initiative=0.1, goals={"warehouse": 1}),
    Action("cover", goals={"safety": 1}),
    Action("backup", available=False, goals={"warehouse": 0.6, "safety": 0.7}),
]
watch = guard.respond(Experience(0, "watch", 0, 0))
executed = guard.evaluate_actions(watch, actions).best
token = history.record(executed, context="port")
guard.update_goal("warehouse", progress=0.25)
alarm = guard.respond(Experience(10, "gunfire", -0.4, 0.7, danger=1))
guard.update_goal("safety", motivation=alarm.self_preservation)
result = guard.evaluate_actions(alarm, actions, explain=True)
print(executed, result.best, result.excluded, result.ranked[0].goals)
saved = guard.save_goals()
guard.restore_goals(saved)
history.resolve(token, 0.6)
guard.update_goal("safety", progress=1)  # The game confirmed the all clear
print(guard.evaluate_actions(alarm, actions).best, guard.goals)
```

### Keep an objective across decisions

`set_goal` adds a distinct unfinished goal. Read `guard.goals` (`guard.goals()` in C++) in name order. Each character can hold 64 goals, including suspended ones. An action can name up to 64 distinct goals. Use case-sensitive identifiers of 1 to 64 printable ASCII characters with at least one non-space character. A Python mapping or tuple of pairs is copied into a sorted tuple. Use pairs to detect duplicates before a dictionary could discard them.

Priority sets the goal's baseline importance, while motivation reflects how urgently the character wants it now. Both range from 0 to 1 and default to 1.

Progress starts at 0 and reaches 1 when the work is complete. The remaining fraction determines how much influence the goal retains.

`effective_priority = priority × motivation × (1 − progress)`

Read `goal.effective_priority` (`goal.effective_priority()` in C++). An inactive goal has zero weight. For a duty that stays equally important until the end, keep progress at zero until completion. Evaluation and elapsed time never advance it.

- Change one or more values with `guard.update_goal("warehouse", priority=0.8, progress=0.5)`. Progress is an absolute measurement. Repeating it has no effect and lowering it reports a setback. The last accepted update wins. Filter late messages in your game if they might overwrite newer observations.
- Set `active=False` to suspend and `active=True` to resume. In C++ use `guard.update_goal("warehouse", {.active = false})`. Other objectives can interrupt the patrol without suspending it. Each evaluation considers every current link, even after several interruptions.
- Set `progress=1` to complete a goal, even during suspension, or call `remove_goal(name)` to abandon it. Both free the slot. Updating or removing a missing goal fails. You can reuse its name with `set_goal`.
- Record confirmed progress separately from action execution and learner feedback. A failed patrol might teach the guard something without securing any part of the warehouse.

Personality and memories of earlier encounters shape how the character interprets an event. Learned expectations adjust perceived risk, while emotion changes with events and recovery.

You choose which signals from the decision affect motivation. For example, the guard uses `self_preservation` to set the urgency of staying safe. Giving cover a self-preservation weight too would count that signal twice. For a goal that depends on how familiar a situation feels, use `appraisal.familiarity`.

### Read the scores

```text
behavioral   = bias + Σ(weight × tendency)
learned      = influence × choice_probability
goal_utility = clamp(Σ(effective_priority × alignment), -1, 1)
social_utility = clamp(trust × weight + affinity × weight
                     + familiarity × weight + threat × weight, -1, 1)
score        = behavioral + learned + goal_utility + social_utility
```

An alignment from −1 to 1 says how much an action harms or helps a goal. Missing, suspended, zero-weight and unlinked goals contribute nothing. Each action sums its links in name order, then caps the net effect at one point in either direction. Opposing contributions cancel before the cap. This keeps unrelated objectives from diluting a score, though two actions can reach the same cap. A goal with no available supporting action simply waits unless an available action works against it.

- Weights and bias default to zero and range from −1 to 1. The six tendencies are `self_preservation`, `cooperation`, `hesitation`, `avoidance`, `withdrawal` and `initiative`. They range from 0 to 1 and already reflect the experience, personality, emotion and recall.
- `ActionEvaluation.best` gives the name of the highest-scoring eligible action, even when all scores are negative. Only exactly equal scores tie. The first tied action in input order wins. If no action is available, including when the list is empty, Python returns `None` and C++ returns an empty optional.
- `scores` follows input order. Each `ActionScore` exposes the baseline `bias`, six signed contributions, their subtotal with bias (`behavioral`, or `behavioral()` in C++), `learned`, optional `probability`, `goal_utility` and final `score`. With `explain=True`, each entry's `goals` lists the name, effective priority, alignment and contribution before the cap. Otherwise the list stays empty.
- `excluded` lists unavailable names. Reading `ranked` (`ranked()` in C++) sorts a copy from highest to lowest. Use `best` alone to skip sorting.
- `social_utility` is the signed subtotal after the cap. With explanations enabled and a target supplied, `social.relationship` identifies the person and their evidence. The four fields on `social` give the signed products before the cap. Otherwise `social` is empty.
- Give every action a unique, nonblank name without null characters, even if it's unavailable. Supply actions in an ordered collection and use a Boolean flag for availability. Numeric inputs must be finite (plain `int` or `float` in Python). Python raises `ValueError` or `TypeError` for invalid inputs. C++ throws `std::invalid_argument`.

**Upgrading from 0.5.0.** Python's `ActionScore` is a frozen slotted dataclass. Named fields, indexing and 13-value unpacking still work. Read the new fields by name. Code relying on tuple identity, hashing or `_asdict()` needs to switch to named fields or `dataclasses.asdict`. Recompile C++ clients against the matching SDK. New aggregate fields follow the old ones. Use member access for aggregates whose structured bindings depended on the old field count.

### Learn from the executed action

You can reevaluate a decision at the same simulation time without changing the character or learner. Call `record` only for the action the NPC actually took, which may differ from the recommendation.

If you already know the outcome, call `history.record(executed, 0.6, "port")` once. Otherwise, keep the token and resolve it once the feedback arrives, as in the example. Leave unknown outcomes unresolved. Zero means a known neutral result.

The experimental learner is optional. Omit `history` and the feedback calls to score behavior and goals alone. To favor familiar choices on a later decision, use `guard.evaluate_actions(alarm, actions, learner=history, context="port", influence=0.2)`. In C++ pass `&history, "port", 0.2` after the actions.

Every eligible name must belong to the supplied learner. The forecast divides all probability among eligible actions, so a lone candidate has probability 1. Both runtimes sum the probability weights in name order. Reordering the options leaves each score unchanged.

Influence ranges from 0 to 1 and defaults to zero. Supplying the learner alone exposes probabilities for inspection. Positive influence requires both a learner and a character with learning enabled. At 0.2 influence, a 70% predicted choice probability adds 0.14 utility. That probability estimates how often the actor would choose the action. It says nothing about whether the action will help. See `Forecast.expected` for the estimated consequence based on earlier outcomes.

Utility scores express your game's priorities. The research below measures psychological continuity and human choice prediction. It does not establish that these scores improve gameplay or NPC realism.

## Character memory and learning

- Call **`advance(t, demand=x)`** in chronological order. Time is in seconds and pressure ranges from 0 to 1 over the preceding interval. In quiet conditions, arousal halves every 60 seconds by default.
- Call **`respond()`** once per distinct event, or **`observe()`** to record it without requesting a decision. Positive impulses scale with remaining arousal capacity. Recall requires the same event label. Both `location` and `other_id` must also match.
- Set **`consequence`** between −1 (harm) and +1 (benefit). Use 0 for a neutral outcome or omit the field if the outcome is unknown. Each outcome influences later encounters only. Remembered harm can offset the calming effect of familiarity. Inspect `decision.appraisal.expected_consequence` for the signed estimate based on prior outcomes. A zero `outcome_support` means no evidence.
- Set `recall=False` on a response to ignore memory, or `recall_outcomes=False` on the character to use familiarity alone.
- Enable **`learning=True`** to update Bayesian risk estimates. Use a binary `adverse_outcome` (`outcome` in C++) in place of `consequence`, or call `guard.learn("delivery", adverse=True)` for separate evidence. Record each result once.

`memory_limit` bounds the event history and recall traces. The same limit applies to remembered social signal IDs. A valid signal below the reaction threshold still uses its ID. A rejected signal leaves the ID available for a corrected retry. In Python, supply finite `int` or `float` values for signal time and intensity. Without a memory limit, these records can grow indefinitely. Characters retain at most 32 contexts and 64 recent signal sources. Their cue strength and balance halve every 120 seconds. These limits are independent of persistent relationships. Bayesian expectations and Python preference histories keep each distinct key you supply.

Python's `replay()` returns responses from a fresh character and leaves the caller unchanged. To continue a session, rebuild the character from the original events. Repeat calls to `advance()` and any learning calls at their original points in the sequence.

Pass the JSON from `save_goals()` to `restore_goals()` at the point where you saved the game. It validates the entire snapshot before replacing the character's goals. To reproduce earlier recommendations, repeat each goal change when it originally occurred. The experience history alone doesn't capture those changes.

In C++, `Character::save()` writes SC04 after an interaction or with a custom relationship limit. Otherwise it keeps SC03. SC01 through SC03 retain their original social cues and start with neutral interpersonal estimates. SC01 and SC02 load with no goals. Save external learners separately in either language. The two runtimes use different snapshot formats.

## Predict choices (experimental)

Use one `OutcomeLearner` per actor to estimate what that actor will do. Your game still chooses the action. Bayesian risk learning (`learning=True`) and categorical preferences (`PreferenceLearner` in Python, `Preferences` in C++) keep their existing behavior.

```python
from semblance import OutcomeLearner

model = OutcomeLearner(["inspect", "pass", "wait"], memory_limit=8)
prior = model.predict("port", available=["inspect", "pass"])
print(prior.probabilities, prior.entropy)
token = model.record("inspect", context="port")
restored = OutcomeLearner.restore(model.save())
restored.record("wait", 0, "port")
restored.resolve(token, -0.8)  # The inspection result arrived after the next choice
forecast = restored.predict("port")
print(forecast.expected["inspect"], forecast.evidence["inspect"])
```

The last choice's feedback stays separate until the next choice in that context. The model estimates gains from older observations. For losses, it tracks both frequency and severity. It combines that evidence with repeat behavior, streaks, recency, transitions and the latest historical result. The fitted coefficients stay fixed as counts and outcomes update online.

Read `expected` alongside `evidence` to see how much support each estimate has. The model shrinks historical means toward zero by one observation. Unknown consequences carry no outcome weight, while zero counts as observed neutral feedback. The forecast's `entropy` measures predictive uncertainty in nats.

The limit caps contexts and outstanding tokens separately. The oldest pending tokens expire first. At capacity, a new context replaces the one whose last choice was recorded earliest. Its pending tokens expire with it. Resolve a token once. Late evidence enters when received. Replay by repeating `record` and `resolve` in the original order. Save the learner separately from the character. Pass `decay=True` to discount historical evidence by 0.95 per later observed outcome of the same choice.

For a committed action, `guard.respond_choice(event, model, influence=0.2)` uses the event label as choice and location as context. With `learning=True`, it blends 20% of the prior probability across **all** configured choices into initiative and records the choice once. The `available` argument affects only that call to `predict()`. With learning off, `respond_choice` acts like `respond`.

If you know the signed consequence, pass it to `respond_choice`. Otherwise the consequence stays unknown, even if you supply binary feedback for Bayesian learning.

For delayed feedback, call `guard.respond(event)` and `model.record(event.label, context=event.location)` separately. Keep the returned token for `resolve()`.

## Measure NPC update costs

Run the [Python benchmark](scripts/benchmark.py) on your target machine.

```sh
python scripts/benchmark.py --npcs 1000 --ticks 100
python scripts/benchmark.py --actions --npcs 1000 --ticks 31
python scripts/benchmark.py --goals --npcs 1000 --ticks 31
python scripts/benchmark.py --relationships 4 --npcs 1000 --ticks 31
```

It reports median and 95th-percentile batch times for sustained pressure and for decisions with recall on or off. Each batch updates every NPC once after 32 warmup ticks. A separate pass estimates retained Python memory per NPC with a 32-event history. Use the batch times to budget how many characters can make decisions in one frame.

The `--actions` run reuses each decision to time evaluation with `best` and with a full ranking for 2, 4, 8 and 16 actions. It also reports retained bytes per result. Compare `off` (no learner) with `zero` (prediction only) to see what forecasting costs. Both `on` and `restricted` use 0.2 influence. In the restricted run, the learner knows 256 choices and only the current candidates are eligible.

In Python, increase the population tenfold per run from 100 to 10,000 NPCs. The native `semblance_benchmark --actions` runs the same populations and times `respond` separately.

Use `--goals` in either runtime to compare 0, 1, 4, 8 and 16 goals, with one or three links per linked action. The benchmark times evaluation with and without a learner. It also measures the cost of changing a goal or suspending and resuming it.

Both runs report retained bytes and snapshot costs. Python saves only the objectives in this benchmark, while C++ saves the whole character.

Use `--relationships 0` for signals and plain actions in Python. Use 1, 4, 16 or 64 for lookups, changes, four-action decisions and saves. Native `semblance_benchmark --relationships` samples all five sizes at 100 NPCs and repeats 0 and 4 at 1,000 and 10,000. The combined evaluation uses one fixed learner forecast history. Python times relationship JSON and C++ times full character snapshots.

Run `python tests/compare.py PATH_TO_semblance_check --stress` for the longer deterministic parity check outside CI.

<details>
<summary>0.3.0 preference learner benchmarks and snapshot compatibility</summary>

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

Python and C++ agreed within 2.22 × 10⁻¹⁶ across 1,113 comparisons covering both decay settings and snapshot restores. The installed SDK read snapshots from `50a31cb` and `00de965`. It handled both character formats (SC01 and SC02) and the SP01 preference format. Python restored both revisions' preference counts. Each language has its own `OutcomeLearner` snapshot format.

The [native benchmark](scripts/benchmark.cpp) runs every population size in the table automatically. To match it in Python, set `--npcs` to each population size in turn. The executable path shown here is for Visual Studio.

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
#include <semblance/semblance.hpp>
#include <iostream>

int main() {
    using namespace semblance;
    Character guard("guard", {}, true);
    guard.set_goal({"warehouse", 0.6});
    guard.set_goal({.name = "safety", .motivation = 0});
    OutcomeLearner history({"patrol", "cover", "backup"});
    std::vector<Action> actions{
        {.name = "patrol", .initiative = 0.1, .goals = {{"warehouse", 1}}},
        {.name = "cover", .goals = {{"safety", 1}}},
        {.name = "backup", .available = false, .goals = {{"warehouse", 0.6}, {"safety", 0.7}}}};
    auto watch = guard.respond({0, "watch", 0, 0});
    auto executed = guard.evaluate_actions(watch, actions).best.value();
    auto token = history.record(executed, {}, "port");
    guard.update_goal("warehouse", {.progress = 0.25});
    auto alarm = guard.respond({10, "gunfire", -0.4, 0.7, {}, 0.5, 0.5, 1});
    guard.update_goal("safety", {.motivation = alarm.self_preservation});
    auto result = guard.evaluate_actions(alarm, actions, nullptr, "", 0, true);
    auto winner = result.ranked().front();
    std::cout << executed << " " << winner.name << " " << winner.goals.at(0).contribution << "\n";
    auto restored = Character::restore(guard.save());
    history.resolve(token, 0.6);
    restored.update_goal("safety", {.progress = 1});
    std::cout << restored.evaluate_actions(alarm, actions).best.value() << "\n";
}
```

## Research

Bayesian preferences remain the default. Across three independent tasks (1,241 participant records and 178,744 predictions), `OutcomeLearner` predicted the next choice correctly 72.906% of the time with decay and 72.882% without. A simpler model that added the mean historical payoff to choice history and immediate feedback reached 72.898%. Neither variant beat every simpler model by the required percentage point, so enhanced recall remains opt-in. These tests measured human choices. NPC realism and player engagement still need gameplay tests.

<details>
<summary>Independent tests of choice prediction and how to reproduce them</summary>

The [Iowa Gambling Task archive](https://osf.io/8t7rm/) from [Steingroever et al.](https://openpsychologydata.metajnl.com/articles/10.5334/jopd.ak) ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)) informed the design. It yielded 65,908 predictions from 617 people. The original outcome score reached 34.93% accuracy. Using choice frequency alone gave 41.88%, while repetition reached 48.86%.

The enhanced model with decay reached 57.04% accuracy and 1.0305 log loss in sample. Holding out one study at a time gave 56.91% and 1.0333. It beat the immediate-feedback model in eight of ten studies. An earlier experiment reported 57.21% and 1.0307, but its patch and coefficients were unavailable for verification.

We froze the [protocol](evaluation/learning_protocol.json) and fitted coefficients locally before scoring three [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) datasets. There was no external preregistration. Each person counted equally within a dataset and each dataset equally overall. Choice history plus immediate feedback scored 72.592%.

On the two bandit tasks, adding older outcomes with decay changed accuracy by +1.28 points for [Bahrami and Navajas, four arms](https://doi.org/10.17605/OSF.IO/F3T2A) and +0.37 points for the [two-arm task by Findling et al., released by Wyart](https://doi.org/10.5281/zenodo.12532395). An exponentially weighted payoff alone beat enhanced recall on both tasks.

The four-arm file contained 965 IDs despite the guide's count of 975. Three lacked consecutive eligible trials, leaving 962 people and 135,794 predictions. The two-arm task provided partial feedback and covered 230 people and 32,660 predictions.

On [TNU Zurich, reversal learning](https://doi.org/10.5281/zenodo.10066829), the change was −0.71 points across 49 people and 10,290 predictions after excluding one truncated log. Both variants lost overall. With decay, accuracy trailed immediate feedback over the first five visits after a reversal (75.40% versus 75.76%) and led later, when fewer observations remained.

No exact choice and reward sequence appeared in multiple studies. Anonymous IDs cannot rule out participant overlap. Copies of the development archive provide no independent evidence. We excluded [Zapata et al.](https://github.com/JulietaZapata/IGTandMetacognition) because reuse terms were unclear. Transfer to another Iowa Gambling Task cohort remains untested. This repository contains no participant records.

**Uncertainty.** With decay, the gain over original outcome recall was 11.247 percentage points (adjusted interval 8.519 to 15.437). Against immediate feedback plus the prior mean, the gain was just 0.008 points (−1.590 to 1.737). Both variants passed the log loss and calibration checks, but neither showed a reliable advantage across all tasks. Decay added 0.024 points, below its separate 0.2-point threshold, and slightly increased log loss. It defaults to off.

We used 10,000 paired bootstrap draws across datasets and people, with a Bonferroni adjustment for 33 contrasts. The jackknife over development studies showed that the Rescorla-Wagner comparison was especially sensitive to which study we omitted. Three test datasets and sparse bootstrap tails limit precision. Fractional credit for ties gives uniform predictions zero calibration error by construction.

**Feature checks.** Removing immediate feedback cost 0.58 points (descriptive 95% interval 0.11 to 1.19). Loss severity helped on average, but its interval included zero. Removing loss frequency or visit recency improved average accuracy. Transitions and the latest historical outcome had mixed effects. Both bandit tasks paid only positive rewards, so changes from removing loss features there reflect refitting. These exploratory comparisons do not justify tuning on the test data.

The [full results](evaluation/learning_results.json) include scores for all 25 models, participant comparisons, reversal windows, intervals, coefficients and hashes. Check the [dataset provenance](evaluation/provenance.json) for source checksums. The protocol gives the exclusion and scoring rules.

To reproduce the study, set `OPENBLAS_NUM_THREADS=1` in a separate environment before running both steps. The first fits the development archive. Before scoring the independent data, the second checks that the frozen fit still matches and verifies the source files and environment. Both steps use checksummed downloads outside the checkout.

```sh
python -m pip install -e . --group research
python -m evaluation.learning fit --root ../semblance-data
python -m evaluation.learning test --root ../semblance-data
```

</details>

<details>
<summary>Gameplay benchmarks and reproduction instructions</summary>

We compared simulated arousal with [AGAIN](https://doi.org/10.1109/TAFFC.2022.3188851) player ratings across nine games. We fit models and tie thresholds on 79 players, then scored 45 others equally across 392 sessions. Direction measures agreement between successive three-second windows. Calibration counts small predicted changes as ties, and balanced accuracy gives each direction equal weight after calibration.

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

Set `project.version` in `pyproject.toml` to a stable `MAJOR.MINOR.PATCH`. During initial development, use a patch for fixes and research corrections. Optimizations also qualify for a patch if they preserve behavior. Use a minor release for new features or meaningful API changes. Reserve 1.0.0 for the stable API and later major releases for incompatible changes.

A push to `main` publishes the tested Windows SDK and wheel after all checks pass if the version exceeds the latest stable GitHub release. If CI fails, the next push can release the same version. Pull requests and manual runs only verify the build. CI also skips publication if the version is already available.

Release notes use commit subjects and merged PR titles since the previous release. Use `research: …` for findings or `BREAKING CHANGE: …` for incompatibilities.

## License

Semblance is licensed under [Apache 2.0](LICENSE). Research datasets retain their original licensing terms.

<p align="center">
  <a href="https://tome.ml"><img src=".github/assets/tome.ml-logos.gif" alt="Tome.ml" width="170"></a>
</p>
