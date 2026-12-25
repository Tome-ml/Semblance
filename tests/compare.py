import math
import random
import subprocess
import sys
from itertools import islice, product

from semblance import (
    Action,
    Character,
    Expectation,
    Experience,
    OutcomeLearner,
    Personality,
    PreferenceLearner,
    Profile,
    SocialSignal,
    performance,
)


def expected():
    for length in (111, 112, 119, 120, 240):
        yield (random.Random("x" * length).random(),)
    for learning, outcomes in product((False, True), repeat=2):
        actor = Character("a", learning=learning, memory_limit=4, recall_outcomes=outcomes)
        for i, value in enumerate((-1, 0, 1, -0.5, None, None, None)):
            event = Experience(
                i * 30,
                "visit",
                0,
                0.12,
                True if i == 5 else None,
                danger=0.4,
                consequence=value,
                location="gate",
                other_id="b" if i != 3 else "c",
            )
            d = actor.respond(event)
            yield (
                *vars(d.appraisal).values(),
                d.emotion.arousal,
                d.avoidance,
                d.hesitation,
                d.initiative,
                d.cooperation,
            )
    for half_life in (60.0, 4096.0):
        probe = Character("continuity", Personality(recovery_half_life_seconds=half_life))
        probe.observe(Experience(0, "report", 0.0, 0.75))
        for gap in (0.0, 60.0, 780.0, 6420.0, 32220.0):
            yield (probe.emotion_at(gap).arousal,)
    profile = Profile.individual("one")
    for learning, recall, body in product((False, True), repeat=3):
        actor = Character(
            "one", learning=learning, memory_limit=8, physiology=profile if body else None
        )
        rng = random.Random("background/one")
        yield (
            rng.betavariate(3, 2),
            rng.triangular(-9, 9, 0),
            profile.resting,
            profile.sensitivity,
            profile.recovery,
        )
        for i in range(60):
            t = i * 2.125
            actor.advance(t, 0.82, demand=i % 4 / 4, exertion=i % 5 / 5)
            place = actor.context("site", t, i % 2)
            p = actor.expectation("cue")
            event = Experience(
                t, "cue", -0.2 if i % 3 else 0.1, 0.08, control=0.3, uncertainty=0.8, danger=0.6
            )
            d = actor.respond(event, recall=recall)
            if i % 3 != 1:
                actor.learn("cue", bool(i % 2), retention=0.95)
            prior = actor.learn("other", bool(i % 2), witnessed=True, retention=0.95, weight=0.5)
            cue = ("alarm", "reassurance", "ambiguity")[i % 3]
            signal = SocialSignal(t, str(i), "peer", "one", cue, 0.48)
            received = actor.receive(signal, recall=recall, expectation=prior)
            task = performance(
                actor.personality,
                d.appraisal,
                d.emotion,
                i / 60,
                0.4,
                i % 2,
                p.influence,
                actor.physiology,
            )
            yield (
                *place,
                p.probability,
                p.uncertainty,
                p.influence,
                *vars(d.appraisal).values(),
                *vars(d.emotion).values(),
                d.emotion.composure,
                *islice(vars(d).values(), 2, None),
                actor.emotion_at(t + 0.1).distress,
                received is not None,
                prior.uncertainty,
                *vars(task).values(),
            )
            if body:
                b = actor.physiology
                yield (
                    b.activation,
                    b.strain,
                    b.recovered,
                    b.exertion if b.exertion is not None else -1,
                )
    pref = PreferenceLearner("abc", retention=0.95)
    for i in range(100):
        p = pref.observe("one", "side", "a" if i % 7 else "b")
        yield p.evidence, p.probabilities["a"], p.uncertainty("a"), p.majority_lower_bound("a")
    for decay in (False, True):
        learner = OutcomeLearner("abc", memory_limit=2, decay=decay)
        for i in range(120):
            context = str(i % 2)
            p = learner.predict(context)
            yield (
                p.observations,
                p.entropy,
                *p.probabilities.values(),
                *p.evidence.values(),
                *(v or 0 for v in p.expected.values()),
            )
            if i % 9 == 3:
                learner.resolve(i - 2, -0.75)
            learner.record(
                "abc"[(i * i + i // 4) % 3], None if i % 9 == 0 else (i % 5 - 2) / 2, context
            )
            learner = OutcomeLearner.restore(learner.save())
        actor = Character("one", learning=True)
        yield (
            actor.respond_choice(
                Experience(0, "a", 0, 0, location="0"), learner, influence=0.4
            ).initiative,
        )
        learner = OutcomeLearner("abc", memory_limit=2, decay=decay)
        restricted = learner.predict("port", "ab")
        event = Experience(1, "a", 0, 0, location="port")
        yield (
            restricted.probabilities["a"],
            actor.respond_choice(event, learner, influence=1).initiative,
        )
        first = learner.record("a", context="port")
        second = learner.record("a", context="port")
        actor.respond_choice(event, learner, influence=0.3)
        learner = OutcomeLearner.restore(learner.save())
        learner.resolve(second, 1)
        learner.resolve(first, -1)
        p = learner.predict("port", "ca")
        yield (
            p.observations,
            p.feedback is None,
            p.evidence["a"],
            p.expected["a"],
            p.probabilities["a"],
            p.entropy,
        )
        learner.record("b", context="port")
        gate = learner.record("b", context="gate")
        learner = OutcomeLearner.restore(learner.save())
        learner.record("c", 0, "road")
        learner.resolve(gate, 0)
        yield tuple(learner.predict(k).observations for k in ("port", "gate", "road"))
    n = 2**53 - 1
    binary = Expectation(float(n), n, float(n))
    yield binary.probability, binary.uncertainty

    guard = Character("guard", learning=True, memory_limit=4, physiology=Profile())
    d = guard.respond(Experience(1, "cargo", -0.2, 0.3, True, danger=0.6))
    model = OutcomeLearner("zab", memory_limit=2, decay=True)
    gate = model.record("b", context="gate")
    model.record("a", 1, "port")
    model.resolve(model.record("z", context="port"), -1)
    model.resolve(gate, 0)
    options = [
        Action(
            "z",
            bias=-0.2,
            self_preservation=1,
            cooperation=-1,
            hesitation=0.5,
            avoidance=-0.4,
            withdrawal=0.2,
            initiative=0.7,
        ),
        Action("a", bias=0.1),
        Action("b", bias=0.1),
        Action("locked", bias=1, available=False),
    ]
    for influence in (0, 0.25, 1):
        result = guard.evaluate_actions(
            d, options, learner=model if influence else None, context="port", influence=influence
        )
        yield "zab".index(result.best), len(result.excluded)
        for s in result.ranked:
            yield (
                "zab".index(s.name),
                s.score,
                s.bias,
                s.self_preservation,
                s.cooperation,
                s.hesitation,
                s.avoidance,
                s.withdrawal,
                s.initiative,
                s.learned,
                s.probability if s.probability is not None else -1,
            )


if __name__ == "__main__":
    lines = subprocess.check_output([sys.argv[1], "compare"], text=True).splitlines()
    worst = 0
    for i, (reference, line) in enumerate(zip(expected(), lines, strict=True)):
        for j, (a, b) in enumerate(zip(reference, map(float, line.split()), strict=True)):
            # Math libraries can round differently over 60 steps
            if not (
                a == b if isinstance(a, bool) else math.isclose(a, b, abs_tol=2e-13, rel_tol=2e-13)
            ):
                raise AssertionError((i, j, a, b))
            worst = max(worst, abs(a - b))
    print(len(lines), "matching rows, maximum absolute difference", worst)
