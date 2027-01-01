import math
import random
import subprocess
import sys
from itertools import chain, islice, product

from semblance import (
    Action,
    ActionRequest,
    Character,
    Expectation,
    Experience,
    Goal,
    Interaction,
    OutcomeLearner,
    Personality,
    PreferenceLearner,
    Profile,
    SocialSignal,
    backend,
    evaluate_actions,
    evaluate_batch,
    performance,
)

if __package__:
    from .exchange import compare_row, exchange
else:
    from exchange import compare_row, exchange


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
    pref = PreferenceLearner(tuple("abc"), retention=0.95)
    for i in range(100):
        p = pref.observe("one", "side", "a" if i % 7 else "b")
        yield p.evidence, p.probabilities["a"], p.uncertainty("a"), p.majority_lower_bound("a")
    for decay in (False, True):
        learner = OutcomeLearner(tuple("abc"), memory_limit=2, decay=decay)
        for i in range(120):
            context = str(i % 2)
            p = learner.predict(context)
            pending = learner.pending_feedback()
            yield (
                len(pending),
                *(pending[0] if pending else (0, "-", "-")),
                p.observations,
                p.previous or "-",
                p.feedback is not None,
                format(p.feedback or 0, ".17g"),
                p.entropy,
                *p.probabilities.values(),
                *p.evidence.values(),
                *(v or 0 for v in p.expected.values()),
            )
            result = evaluate_actions(
                {"b": -2, "c": None, "a": -2},
                learner=learner,
                context=context,
                influence=-3 if i % 2 else 2,
            )
            score = result.scores[0]
            yield (
                result.best,
                result.ranked[-1].name,
                result.excluded[0],
                score.probability,
                score.learned,
                score.score,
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
        learner = OutcomeLearner(tuple("abc"), memory_limit=2, decay=decay)
        restricted = learner.predict("port", tuple("ab"))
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
        p = learner.predict("port", tuple("ca"))
        yield (
            first,
            second,
            p.previous,
            p.observations,
            p.feedback is None,
            p.evidence["a"],
            p.expected["a"],
            p.probabilities["a"],
            p.entropy,
        )
        expired = learner.record("b", context="port")
        gate = learner.record("b", context="gate")
        learner = OutcomeLearner.restore(learner.save())
        learner.record("c", 0, "road")
        learner.resolve(gate, 0)
        yield expired, gate, learner.predict("gate").feedback == 0
        yield tuple(learner.predict(k).observations for k in ("port", "gate", "road"))
    n = 2**53 - 1
    binary = Expectation(float(n), n, float(n))
    yield binary.probability, binary.uncertainty

    guard = Character("guard", learning=True, memory_limit=4, physiology=Profile())
    d = guard.respond(Experience(1, "cargo", -0.2, 0.3, True, danger=0.6))
    model = OutcomeLearner(tuple("zab"), memory_limit=2, decay=True)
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


def action_rows(inputs, count):
    rng = random.Random(41703)
    for i in range(count):
        decay = bool(i % 2)
        names = "".join(rng.sample("abcdefgh", rng.randint(2, 8)))
        history = [(rng.choice(names), rng.randint(-4, 4) / 4) for _ in range(rng.randrange(24))]
        danger = rng.random()
        influence = rng.choice((0.0, 0.3, 1.0))
        context = "new" if i % 7 == 1 else ""
        if i == 0:
            names, history, danger, influence = "abc", [("c", 1.0)] * 3, 0.0, 0.3
        actor = Character("guard", learning=True)
        d = actor.respond(Experience(0, "cue", 0, 0, danger=danger))
        model = OutcomeLearner(tuple(names), decay=decay)
        for key, value in history:
            model.record(key, value)
        model = OutcomeLearner.restore(model.save())
        options = [
            Action(
                key,
                bias=rng.uniform(-1, 1),
                self_preservation=rng.uniform(-1, 1),
                avoidance=rng.uniform(-1, 1),
                available=rng.random() > 0.25,
            )
            for key in rng.sample(names, rng.randint(0, len(names)))
        ]
        if i == 0:
            options = [
                Action("a", bias=0.1),
                Action("b", bias=0.02, self_preservation=0.8),
                Action("c", bias=-1),
            ]
        elif i in (1, 2):
            influence = 0.0
            bias = 0.5 if i == 1 else -0.5
            options = [Action(names[0], bias=bias), Action(names[1], bias=math.nextafter(bias, 1))]
        elif i % 3 == 0:
            # Exact cancellation makes a one-bit difference visible in the ranking
            prior = model.predict(context).probabilities
            options = [Action(k, bias=-influence * prior[k]) for k in reversed(names)]

        inputs.append(
            f"{int(decay)} {names} {danger} {influence} {int(bool(context))} {len(history)}"
        )
        inputs.extend(f"{key} {value}" for key, value in history)
        inputs.append(str(len(options)))
        inputs.extend(
            f"{a.name} {a.bias} {a.self_preservation} {a.avoidance} {int(a.available)}"
            for a in options
        )
        result = actor.evaluate_actions(
            d, options, learner=model, context=context, influence=influence
        )
        request = ActionRequest(actor, d, tuple(options), model, context, influence)
        assert evaluate_batch([request]) == (result,)
        assert evaluate_batch([request], best_only=True) == (result.best,)
        ranked = result.ranked
        assert result.best == (ranked[0].name if ranked else None)
        if i == 0:
            assert result.best == "a" and ranked[0].score == ranked[1].score
        yield (
            result.best or "-",
            "".join(s.name for s in result.scores) or "-",
            "".join(result.excluded) or "-",
            "".join(s.name for s in ranked) or "-",
            model.predict(context).observations,
        )
        for s in result.scores:
            yield s.score, s.probability, s.learned


def goal_rows(count):
    rng = random.Random("court/goals")
    actor = Character("guard", learning=True)
    event = Experience(0, "cue", 0, 0, danger=0.6)
    decision = actor.respond(event)
    actor.set_goal(Goal("c", motivation=decision.self_preservation))
    actor.set_goal(Goal("a"))
    model = OutcomeLearner(tuple("xyzw"))
    token = None
    for i in range(count):
        if i % 5 == 0:
            phase = (i // 5) % 10
            x = rng.random()
            if phase in (0, 5):
                actor.set_goal(Goal("b", x))
            elif phase == 1:
                actor.update_goal("b", progress=x)
            elif phase in (2, 3, 8):
                actor.update_goal("b", active=phase == 3)
            elif phase == 4:
                actor.update_goal("b", progress=1)
            elif phase == 6:
                actor.update_goal("a", priority=x)
            elif phase == 7:
                actor.update_goal("b", motivation=x)
            else:
                actor.remove_goal("b")
            if token:
                model.resolve(token, 2 * x - 1)
            token = model.record("xyzw"[i % 4])
            if phase == 2:
                saved = actor.save_goals()
                actor = Character("guard", learning=True)
                decision = actor.respond(event)
                actor.restore_goals(saved)
                model = OutcomeLearner.restore(model.save())
        options = [
            Action(
                key,
                bias=rng.uniform(-1, 1),
                avoidance=rng.uniform(-1, 1),
                available=rng.random() > 0.2,
                goals={name: rng.uniform(-1, 1) for name in "cab"},
            )
            for key in "xyzw"
        ]
        if i % 50 == 0:
            options = [
                Action("x", goals={"a": 0.5}),
                Action("y", goals={"a": math.nextafter(0.5, 1)}),
            ]
        result = actor.evaluate_actions(
            decision, options, learner=model, influence=0.3 if i % 2 else 0
        )
        yield (
            "".join(g.name for g in actor.goals),
            "".join(g.name for g in actor.goals if g.active),
            result.best or "-",
            "".join(s.name for s in result.ranked) or "-",
            "".join(result.excluded) or "-",
            *(g.effective_priority for g in actor.goals),
            *(s.goal_utility for s in result.scores),
            *(s.score for s in result.scores),
        )


def social_rows(count):
    rng = random.Random("court/people")
    actor = Character("guard", learning=True, memory_limit=4, relationship_limit=4)
    d = actor.respond(Experience(0, "cue", 0, 0, danger=0.4))
    actor.set_goal(Goal("aid"))
    model = OutcomeLearner(tuple("xyz"), decay=True)
    names = "abcdefg"
    for i in range(count):
        who = names[int(rng.random() * 7)]
        if i % 2 == 0:
            event = Interaction(
                i,
                str(i),
                who,
                benefit=rng.uniform(-1, 1),
                reliability=rng.random() if i % 6 else None,
                harm=rng.random() if i % 10 else None,
                recipient_id="peer" if i % 4 else None,
                weight=rng.uniform(0.01, 1),
            )
            if not actor.interact(event) or actor.interact(event):
                raise AssertionError(("duplicate", i))
            if i % 74 == 0:
                actor.forget_relationship(who)
        r = actor.relationship(who)
        if i % 4 == 0:
            actor.update_goal("aid", motivation=max(0, r.affinity), active=i % 15 != 0)
            model.record("xyz"[i % 3], r.trust)
        if i % 50 == 0:
            state = actor.save_relationships()
            actor.restore_relationships(state)
            assert actor.save_relationships() == state and not actor.interact(event)
            actor.restore_goals(actor.save_goals())
            model = OutcomeLearner.restore(model.save())
        if i % 100 == 0:
            d = (
                actor.receive(SocialSignal(i, str(i), who, "guard", "alarm", 1, use_trust=True))
                or d
            )
        actions = [
            Action(
                name,
                other_id=names[int(rng.random() * 7)],
                bias=rng.uniform(-1, 1),
                trust=rng.uniform(-1, 1),
                affinity=rng.uniform(-1, 1),
                familiarity=rng.uniform(-1, 1),
                threat=rng.uniform(-1, 1),
                goals={"aid": rng.uniform(-1, 1)},
                avoidance=0.25,
                available=rng.random() > 0.2,
            )
            for name in "xyz"
        ]
        if i % 101 == 1:
            actions = [
                Action("x", trust=1, bias=-r.trust),
                Action("y", trust=1, bias=math.nextafter(-r.trust, 1)),
            ]
        result = actor.evaluate_actions(
            d,
            actions,
            other_id=who,
            learner=model,
            influence=0 if i % 101 == 1 else 0.25,
            explain=True,
        )
        yield (
            "".join(k for k in names if actor.relationship(k).last_time is not None) or "-",
            who,
            r.direct.count,
            r.witnessed.count,
            r.last_witnessed_recipient or "-",
            r.trust,
            r.affinity,
            r.familiarity,
            r.threat,
            int(actor.goals[0].active),
            actor.goals[0].effective_priority,
            model.predict().observations,
            result.best or "-",
            "".join(s.name for s in result.ranked) or "-",
            "".join(result.excluded) or "-",
            "".join(s.social.relationship.other_id for s in result.scores) or "-",
            *(s.social_utility for s in result.scores),
            *(s.score for s in result.scores),
        )


def adaptation_rows(steps):
    rng = random.Random("court/adaptation")
    c = Character("g", learning=True, memory_limit=4, physiology=Profile(), adaptation=True)
    c.set_goal(Goal("watch"))
    now = 0
    for i in range(1, steps + 1):
        bits = int(rng.random() * 65536)
        key = str(0 if i <= 1024 else bits % 40)
        now += 7200 if i % 101 == 0 else 0.125 if i % 3 else 1e-10
        if i % 97 == 0:
            c.reset_adaptation(key)
        if i % 997 == 0:
            c.reset_adaptation()
        if i % 11 == 0:
            c.interact(Interaction(now, str(i), "Ada", reliability=bits % 2))
        if i % 5 == 0:
            c.update_goal("watch", progress=(bits % 8) / 8)
        on = i % 47 != 0
        c.set_adaptation(on)
        danger = (bits % 17) / 16
        prior = c.adaptation_at(key, now, danger)
        adverse = None
        if on and (i <= 1024 or bits % 3):
            adverse = i <= 512 or bool(i % 2 if i <= 1024 else bits % 2)
        e = Experience(
            now,
            key,
            0,
            0.02,
            adverse,
            danger=danger,
            weight=(1 + bits % 4) / 4,
            adaptation_id=i if on else 0,
        )
        d = c.respond(e, recall=bool(i % 2))
        if on and adverse is None and bits % 5:
            c.resolve_adaptation(i, now, bool(bits % 2))
        if i % 23 == 0:
            c.restore_adaptation(c.save_adaptation())
        rejected = False
        if i % 17 == 0 and on:
            try:
                c.observe(e)
            except ValueError:
                rejected = True
        a = c.adaptation_at(key, now)
        probe = c.adaptation_at(str((bits // 40) % 40), now)
        options = [
            Action("a", self_preservation=1),
            Action(
                "b", bias=d.self_preservation if i % 2 else math.nextafter(d.self_preservation, 2.0)
            ),
            Action("c", available=bool(i % 7), goals={"watch": 0.5}, other_id="Ada", trust=0.25),
        ]
        result = c.evaluate_actions(d, options)
        yield (
            a.label,
            a.enabled,
            a.observations,
            a.pending_id or 0,
            a.tendency,
            prior.retention,
            prior.effective,
            d.appraisal.danger,
            d.hesitation,
            d.self_preservation,
            probe.observations,
            probe.pending_id or 0,
            probe.tendency,
            rejected,
            result.best,
            "".join(s.name for s in result.ranked),
        )

    c.set_adaptation(True)
    for i in range(256):
        now += 30
        event_id = steps + i + 1
        e = Experience(now, "bell", (i % 3 - 1) * 0.25, 0, danger=0.4, adaptation_id=event_id)
        d = c.respond(e)
        c.restore_adaptation(c.save_adaptation())
        a = c.adaptation_at("bell", now + 15, 0.4)
        yield (
            a.pending_id,
            a.observations,
            a.retention,
            a.tendency,
            a.effective,
            d.appraisal.remembered_adversity,
            d.self_preservation,
        )
        if i % 5 == 0:
            c.resolve_adaptation(event_id, now + 15, bool(i % 2))


def compare(program, count=96, goal_count=150, social_count=200, adaptive=1200):
    exchange(program, 512 if count > 1000 else 24)
    inputs = []
    rows = list(action_rows(inputs, count))
    lines = subprocess.check_output(
        [program, "compare", str(goal_count), str(social_count), str(adaptive)],
        input="\n".join(inputs),
        text=True,
    ).splitlines()
    worst = 0
    references = chain(
        expected(),
        goal_rows(goal_count),
        rows,
        social_rows(social_count),
        adaptation_rows(adaptive),
    )
    for i, (reference, line) in enumerate(zip(references, lines, strict=True)):
        worst = max(worst, compare_row(i, reference, line))
    print(backend, len(lines), "matching rows, maximum absolute difference", worst)
    print(adaptive, "adaptation lifecycles and rankings, 256 pending continuations")
    print(count, "exact action selections and rankings")
    print(goal_count, "exact goal lifecycles, selections and rankings")
    print(social_count, "exact social selections, rankings, targets and lifecycles")


if __name__ == "__main__":
    if "--stress" in sys.argv:
        compare(sys.argv[1], 100_000, 105_000, 101_000, 50_000)
    else:
        compare(sys.argv[1])
