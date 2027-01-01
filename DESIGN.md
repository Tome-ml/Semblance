# How Semblance uses past decisions

Semblance began with a question about NPCs. If a character gets hurt at a river
crossing, how should it respond the next time it sees the river? A script can
flag the injury. It still needs a rule for how strongly the memory affects one
character and how that response changes after several safe crossings.

The first model paired emotional responses with memory. It used binary expectations
to distinguish evidence of harm from a character's reaction to it. That distinction
also matters outside character simulation. A player might keep taking a slow route
because it passes a shop. The route history can help predict the next turn even
when travel time alone would favor another route.

Semblance exposes that prediction independently. A game can use a learner on its
own, or keep one with an agent that stores game-defined values. The character
model is optional. In every case the host defines the available actions and what
counts as a good outcome. It decides what to execute and which results to report.

## Choice prediction and feedback

Use a separate learner for each independent history, or partition a learner by
context. An empty context selects one shared history. Separate contexts never
pool evidence. Prediction reads only the records the host has already submitted.

### Counting choices

`PreferenceLearner` estimates choice frequencies. A uniform Dirichlet prior gives
every option one permanent count. After predicting, `observe` multiplies the
observed counts by `retention` and adds one to the chosen option. At the default
of 1 all observations count equally. At 0 only the most recent one survives.

Python keeps a table for each agent and context pair. `forget(agent, context)`
returns whether it removed a table. Otherwise the table persists for the lifetime
of the learner. In C++ each `Preferences` instance holds one zero-indexed table.

### Predicting from sequences

`OutcomeLearner` scores each available choice with the same 13 coefficients.
A softmax turns those scores into probabilities over the available choices.
With no history the scores are equal. Repeated choices and transitions from the
last choice can change the forecast even when the host reports no consequences.

The [transfer protocol](evaluation/protocols/learning.json) specifies the feature
order and the fitting procedure. The [development fits](evaluation/results/learning.json)
used records from 617 participants. Each retention setting has its own fitted
coefficients. During play the learner updates its history and keeps the coefficients
fixed. It uses no game clock.

The most recent choice in a context has a separate `feedback` field. Recording the
next choice in that context moves any known feedback into the earlier choice's
history. Late feedback for an older choice goes straight into that history. This
keeps the same result from contributing to both parts of a prediction.

For each choice, `expected` divides the weighted sum of historical consequences
by `1 + evidence`. One historical result of 0.75 therefore gives 0.375. Without
evidence the estimate is absent. By default the learner retains all evidence
within a context. With `decay=True` each known outcome entering a choice's history
multiplies its earlier evidence by 0.95. Counts and transitions keep their full weight.

The [transfer evaluation](evaluation/results/learning.json) tested whether earlier
outcomes improved next-choice accuracy over immediate feedback alone. The mean gain
was about 0.3 percentage points with and without decay. Both fell short of the
one-point requirement and both adjusted intervals included zero. Choice prediction
remains experimental. Recorded outcomes cannot tell you what would have happened
had the player chosen a different route.

### Ranking for a game objective

The standalone `evaluate_actions` ranks host utilities. Optional influence adds a
multiple of choice probability in the same units. For example, a route planner
could use negative travel time as utility and a positive influence measured in
seconds to favor familiar routes. A high probability by itself says nothing about
travel time. To rank by a consequence estimate, the host must decide how to value
it and what to do when evidence is missing.

## State and observations

An `Agent` owns named numeric values. The host defines the dimensions up front
and changes them explicitly. This lets a game retain a delivery report without
adding stock until the shipment clears inspection. In Python, `observe`
retains an immutable `Observation` with a copy of the values in name order. It leaves
the state values and learner unchanged.

Labels and value names must be nonblank UTF-8 without nulls. They have no length limit.
Numbers must fit a finite double exactly. Python accepts built-in floats and integers,
excluding booleans. For example, `2**53 + 2` is exact and `2**53 + 1` is not.
Learning counts and feedback tokens stop at `2**53 - 1` so consecutive integers
stay distinct.

The agent and its learner have separate limits. Dropping a report cannot undo a
choice or cancel its feedback. The host keeps the association between the recorded
choice token and the game event that will resolve it.

## Character simulation

An `Experience` has a time and an emotional meaning supplied by the host. When a
character responds, [appraisal](src/semblance/appraisal.py) uses prior evidence.
Familiarity can dampen a response. Remembered harm can increase perceived danger.
Personality influences how much control the character perceives. These weights are
game design heuristics. The [continuity study](evaluation/protocols/continuity.json)
compares predictions with recorded behavior and ratings. It cannot establish how
an NPC ought to feel.

With `learning=True`, an untagged experience with `adverse_outcome` updates a
binary expectation for its label. A uniform beta prior starts the probability of
harm at one half. A signed `consequence` affects recall instead. Omit both fields
when the result is unknown. Remembering fear alone adds no evidence of harm.

A `Decision` describes tendencies such as avoidance. `Character.evaluate_actions`
uses the action weights supplied by the host to turn those tendencies into scores.
Goals and relationships can change the ranking. Trust in one contact is independent
of trust in another. The [court replay](examples/court.py) illustrates this even
with learning off.

The tax audit demonstrates experimental cue adaptation. With
`adaptation=True`, give tagged cues strictly increasing positive `adaptation_id` values.
Call `resolve_adaptation` before the next tagged cue with the same label.
Adaptation keeps up to 32 nonblank labels of 1 to 64 printable ASCII characters.
Each full-weight outcome moves the tendency a quarter of the way toward harm
or safety. Its influence halves over an hour.

The experimental `respond_choice` uses the event label as the choice and its location
as the context. With character learning enabled, it records the choice and adjusts
initiative using the prediction from before the event. It returns a decision
without a feedback token. For delayed feedback, call `respond` and `learner.record` separately.

By default, a character keeps all experiences (`memory_limit=None` in Python,
zero in C++). A positive limit also bounds recall traces and received signal IDs.
Place history keeps up to 32 contexts and social cues up to 64 sources, both
subject to that limit. Physiological comparisons keep a separate history of
64 contexts. Place and measurement keys take 1 to 64 Unicode code points.

Evicting history leaves learned expectations intact. For a fixed memory budget,
reuse a bounded set of experience labels and measurement contexts.

In Python, pass `physiology=Profile()` when creating the character to enable physiology.
`Profile.recovery` controls simulated recovery. The recovery test in `measure` uses
a fixed window of 59 to 61 seconds between independent samples at rest. A follow-up
above half the original excess counts as slow recovery.

## Runtime boundaries

The [Python implementation](src/semblance/) is the reference. The engine-independent
[C++ SDK](native/include/semblance/semblance.hpp) implements the same simulation.
The optional [CPython extension](native/python/) owns native objects and converts
values at the language boundary. Python callers use the same public records with
either backend. The [Godot addon](integrations/godot/README.md) translates engine
values and calls the SDK. Resources hold configuration. Each character owns its
live state.

Rebuild C++ consumers with the headers and library from the same SDK release.
Private changes to the layout of `Character` affect compiled callers.

## Save compatibility

Save each object with the world state that produced its records. Keep the current
object until the new one loads successfully. Python and C++ share binary snapshots.
Use positive limits that fit a signed 64-bit integer on supported 64-bit platforms
for portable agents and learners. Standalone C++ learners can also use opaque byte
keys and unsigned `size_t` limits. Keep those out of agents and portable saves.

- **Learners.** Python's `OutcomeLearner.restore` accepts `save()` text and
  `save_bytes()` data. Exchange the latter with C++ `save` and `restore`.
  Forgetting can leave a gap in the token sequence. When `SO01` cannot represent
  that gap, the learner writes `SO02` to avoid reusing a token.
- **Agents.** Snapshots include retained observations and the owned learner with
  pending feedback. The default format is `AG01`. A larger history or a position
  retained after forgetting the last observation requires `AG02`. Python agent
  pickles load with the backend selected at restore time.
- **Characters.** Save external learners separately. The [character codec](src/semblance/_snapshot.py)
  reads `SC01` through `SC07` as Python `bytes` or a C++ binary `std::string`.
  Earlier saves combined physiological evidence with host expectations under
  labels such as `physiology/recovery/gate`. Both histories start with that shared
  evidence on restore and then update independently. Measurement evidence or
  overlapping direct labels require `SC07`.

Upgrade readers before writing saves that require a newer revision.
