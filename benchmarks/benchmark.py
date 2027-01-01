"""Measure learning and character simulation through the Python API."""

import argparse
import gc
import json
import platform
import tracemalloc
from dataclasses import replace
from math import ceil
from statistics import median
from time import perf_counter_ns

from semblance import (
    Action,
    ActionRequest,
    Character,
    Experience,
    Goal,
    OutcomeLearner,
    PreferenceLearner,
    SocialSignal,
    backend,
    evaluate_batch,
)

HISTORY = 32


def delivery(tick):
    return Experience(
        tick,
        "delivery",
        0,
        0.12,
        danger=0.4,
        location="port",
        other_id=str(tick % 4),
        consequence=-1 if tick % 5 == 0 else 1,
    )


def timings(npcs, ticks):
    modes = [("advance", None), ("respond, recall off", False), ("respond, recall on", True)]
    groups = {
        mode: [Character(str(i), memory_limit=HISTORY) for i in range(npcs)] for mode, _ in modes
    }
    samples = {mode: [] for mode in groups}
    for tick in range(HISTORY + ticks):
        event = delivery(tick)
        for mode, recall in modes:
            actors = groups[mode]
            start = perf_counter_ns()
            if recall is None:
                for actor in actors:
                    actor.advance(tick, demand=0.6)
            else:
                for actor in actors:
                    actor.respond(event, recall=recall)
            elapsed = perf_counter_ns() - start
            if tick >= HISTORY:
                samples[mode].append(elapsed / 1_000_000)
        modes.append(modes.pop(0))
    return samples


def retained_bytes(npcs):
    gc.collect()
    tracemalloc.start()
    try:
        actors = [Character(str(i), memory_limit=HISTORY) for i in range(npcs)]
        for actor in actors:
            for tick in range(2 * HISTORY):
                actor.respond(delivery(tick))
        gc.collect()
        return tracemalloc.get_traced_memory()[0] / npcs
    finally:
        tracemalloc.stop()


def learning(npcs, ticks):
    contexts = ("port", "road", "gate")
    choices = ("inspect", "allow", "refuse", "wait")
    steps = [(contexts[i % 3], choices[i % 4], (i % 5 - 2) / 2) for i in range(HISTORY + ticks)]
    for name, model in (("Preference", PreferenceLearner), ("Outcome", OutcomeLearner)):
        if model is OutcomeLearner:
            predict = OutcomeLearner.predict
            save = OutcomeLearner.save

            def update(m, c, k, v):
                return m.record(k, v, c)
        else:

            def predict(m, c):
                return m.predict("npc", c)

            def update(m, c, k, v):
                return m.observe("npc", c, k)

            def save(m):
                return json.dumps([m.state("npc", c) for c in contexts], separators=(",", ":"))

        gc.collect()
        tracemalloc.start()
        actors = [model(choices) for _ in range(npcs)]
        for actor in actors:
            for context, choice, value in steps[:HISTORY]:
                predict(actor, context)
                update(actor, context, choice, value)
                save(actor)
        gc.collect()
        used = tracemalloc.get_traced_memory()[0] / npcs
        tracemalloc.stop()
        print(f"{name} {used:.1f} retained bytes/NPC, {len(save(actors[0]))} serialized bytes")
        samples = {"predict": [], "update": [], "save": [], "predict + update": []}
        for c, key, v in steps[HISTORY:]:
            start = perf_counter_ns()
            for actor in actors:
                predict(actor, c)
            predicted = perf_counter_ns()
            for actor in actors:
                update(actor, c, key, v)
            updated = perf_counter_ns()
            for actor in actors:
                save(actor)
            saved = perf_counter_ns()
            samples["predict"].append((predicted - start) / 1e6)
            samples["update"].append((updated - predicted) / 1e6)
            samples["save"].append((saved - updated) / 1e6)
            samples["predict + update"].append((updated - start) / 1e6)
        report(samples, npcs)
        if model is OutcomeLearner:
            snapshots = [actor.save() for actor in actors]
            delayed = {"resolve": [], "restore": []}
            for tick, (c, key, v) in enumerate(steps):
                tokens = [actor.record(key, context=c) for actor in actors]
                start = perf_counter_ns()
                for actor, token in zip(actors, tokens, strict=True):
                    actor.resolve(token, v)
                resolved = perf_counter_ns()
                for snapshot in snapshots:
                    model.restore(snapshot)
                restored = perf_counter_ns()
                if tick < HISTORY:
                    continue
                delayed["resolve"].append((resolved - start) / 1e6)
                delayed["restore"].append((restored - resolved) / 1e6)
            report(delayed, npcs)


def goal_state(actors, count, ticks):
    sample = actors[:100]
    gc.collect()
    tracemalloc.start()
    copies = [Character(str(i)) for i in range(len(sample))]
    for actor in copies:
        actor.respond(delivery(0))
    gc.collect()
    base = tracemalloc.get_traced_memory()[0]
    for actor in copies:
        for i in range(count):
            actor.set_goal(Goal(str(i)))
    gc.collect()
    used = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    snapshot = actors[0].save_goals()
    extra = (used - base) / len(sample) / count if count else 0
    print(
        f"{used / len(sample):.1f} bytes/NPC, {extra:.1f} bytes/goal, {len(snapshot)} serialized bytes"
    )

    operations = {
        "save": lambda a, _: a.save_goals(),
        "restore": lambda a, _: a.restore_goals(snapshot),
    }
    if count:
        operations["priority + progress"] = lambda a, x: a.update_goal("0", priority=x, progress=x)

        def interrupt(actor, _):
            actor.update_goal("0", active=False)
            actor.update_goal("0", active=True)

        operations["suspend + resume"] = interrupt
    samples = {key: [] for key in operations}
    for key, run in operations.items():
        for tick in range(HISTORY + ticks):
            value = (tick % 8) / 8
            start = perf_counter_ns()
            for actor in actors:
                run(actor, value)
            if tick >= HISTORY:
                samples[key].append((perf_counter_ns() - start) / 1e6)
    report(samples, len(actors))


def actions(npcs, ticks, goals=False):
    cases = [(4, 0), (2, 1), (4, 4), (8, 8), (16, 16)] if goals else [(n, 0) for n in (2, 4, 8, 16)]
    for size, count in cases:
        links = min(count, 3 if count in (4, 16) else 1)
        if goals:
            print(f"{count} goals, {links} links/action")
        options = [
            Action(
                str(i),
                bias=i / size,
                avoidance=0.5,
                initiative=-0.3,
                goals={str((i + j) % count): (0.5, -0.25, 0.125)[j] for j in range(links)},
            )
            for i in range(size)
        ]
        names = [a.name for a in options]
        for mode in ("off", "on") if goals else ("off", "zero", "on", "restricted"):
            enabled = mode != "off"
            influence = 0.2 if mode in ("on", "restricted") else 0
            choices = [str(i) for i in range(256)] if mode == "restricted" else names
            batch = []
            for i in range(npcs):
                guard = Character(str(i), learning=enabled)
                decision = guard.respond(delivery(0))
                for j in range(count):
                    guard.set_goal(Goal(str(j)))
                model = None
                if enabled:
                    model = OutcomeLearner(choices)
                    for t in range(HISTORY):
                        model.record(options[t % size].name, (t % 5 - 2) / 2, "port")
                batch.append((guard, decision, model))

            def evaluate(guard, decision, model):
                return guard.evaluate_actions(
                    decision,
                    options,
                    learner=model,
                    context="port",
                    influence=influence,
                )

            # Exclude existing decisions and learner histories from the allocation sample
            sample = batch[:100]
            gc.collect()
            tracemalloc.start()
            results = [evaluate(*args) for args in sample]
            used = tracemalloc.get_traced_memory()[0] / len(results)
            tracemalloc.stop()
            print(f"{size} actions, prediction={mode}, {used:.1f} retained bytes/result")
            samples = {"evaluate + best": []}
            if not goals:
                samples["evaluate + rank"] = []
            for tick in range(HISTORY + ticks):
                start = perf_counter_ns()
                for args in batch:
                    evaluate(*args).best
                selected = perf_counter_ns()
                if not goals:
                    for args in batch:
                        evaluate(*args).ranked
                    ranked = perf_counter_ns()
                if tick >= HISTORY:
                    samples["evaluate + best"].append((selected - start) / 1e6)
                    if not goals:
                        samples["evaluate + rank"].append((ranked - selected) / 1e6)
            report(samples, npcs)
            if goals and not enabled:
                goal_state([actor for actor, _, _ in batch], count, ticks)


def relationships(npcs, ticks, count):
    if count:
        from semblance import Interaction

    def population(size, links):
        guards = [Character("guard", learning=True, memory_limit=HISTORY) for _ in range(size)]
        for g in guards:
            g.set_goal(Goal("watch"))
            for j in range(links):
                g.interact(Interaction(0, str(j), f"p{j}", reliability=1, benefit=0.5))
        return guards

    def memory(links):
        gc.collect()
        tracemalloc.start()
        group = population(min(npcs, 100), links)
        gc.collect()
        used = tracemalloc.get_traced_memory()[0] / len(group)
        tracemalloc.stop()
        return used

    population(HISTORY, 0)
    used = memory(count)
    extra = (used - memory(0)) / count if count else 0
    print(f"{count} relationships, {used:.1f} bytes/NPC, {extra:.1f} bytes/relationship")
    guards = population(npcs, count)
    decision = Character("guard").respond(delivery(0))
    samples = {}

    def time_batch(name, run):
        start = perf_counter_ns()
        for guard in guards:
            run(guard)
        if tick >= HISTORY:
            samples.setdefault(name, []).append((perf_counter_ns() - start) / 1e6)

    plain = [Action(str(i), bias=i / 4, avoidance=0.5) for i in range(4)]
    if not count:
        for tick in range(HISTORY + ticks):
            cue = SocialSignal(tick * 30, str(tick), "p0", "guard", "alarm", 0.6)
            time_batch("signal", lambda a: a.receive(cue))
            time_batch("plain", lambda a: a.evaluate_actions(decision, plain))
        report(samples, npcs)
        return
    snapshot = guards[0].save_relationships()
    print(len(snapshot), "serialized bytes")
    target = f"p{count // 2}"
    social = [replace(a, trust=0.5, threat=-0.25, other_id=target) for a in plain]
    linked = [replace(a, goals={"watch": 0.25}) for a in social]
    model = OutcomeLearner([a.name for a in plain])
    for i in range(HISTORY):
        model.record(str(i % 4), 0.5)
    for tick in range(HISTORY + ticks):
        time_batch("restore", lambda a: a.restore_relationships(snapshot))
        time_batch("save", Character.save_relationships)
        time_batch("lookup", lambda a: a.relationship(target))
        time_batch("social", lambda a: a.evaluate_actions(decision, social))
        time_batch("social + goal", lambda a: a.evaluate_actions(decision, linked))
        time_batch(
            "social + goal + learn",
            lambda a: a.evaluate_actions(decision, linked, learner=model, influence=0.2),
        )
        direct = Interaction(tick, f"d{tick}", target, benefit=0.5, reliability=1)
        witness = replace(direct, event_id=f"w{tick}", recipient_id="peer", weight=0.5)
        fresh = replace(direct, event_id=f"f{tick}", other_id="new")
        time_batch("direct", lambda a: a.interact(direct))
        time_batch("witnessed", lambda a: a.interact(witness))
        time_batch("evict + create" if count == 64 else "create", lambda a: a.interact(fresh))
        time_batch("remove", lambda a: a.forget_relationship("new"))
    report(samples, npcs)


def adaptation(npcs, ticks, count):
    def population(n, enabled):
        actors = [
            Character("guard", adaptation=enabled, learning=True, memory_limit=1) for _ in range(n)
        ]
        for i in range(count):
            event = Experience(
                0, str(i), 0, 0, True if enabled else None, adaptation_id=i + 1 if enabled else 0
            )
            for actor in actors:
                actor.observe(event)
        return actors

    def retained(enabled):
        gc.collect()
        tracemalloc.start()
        actors = population(min(npcs, 100), enabled)
        gc.collect()
        used = tracemalloc.get_traced_memory()[0] / len(actors)
        tracemalloc.stop()
        return used

    actors = population(npcs, True)
    snapshot = actors[0].save_adaptation()
    print(f"{count} contexts, {len(snapshot)} serialized bytes")
    samples = {}

    def batch(name, run):
        start = perf_counter_ns()
        for actor in actors:
            run(actor)
        if tick >= HISTORY:
            samples.setdefault(name, []).append((perf_counter_ns() - start) / 1e6)

    for tick in range(HISTORY + ticks):
        event = Experience(tick, "0", 0, 0.1, danger=0.5)
        batch("respond", lambda a: a.respond(event))
        batch("lookup + recovery", lambda a: a.adaptation_at("0", tick + 3600))
        batch("save", Character.save_adaptation)
        batch("restore", lambda a: a.restore_adaptation(snapshot))
    if count:
        for tick in range(HISTORY + ticks):
            now = HISTORY + ticks + tick
            event_id = count + 2 * tick + 1
            event = Experience(now, "0", 0, 0, True, adaptation_id=event_id)
            batch("observe harm", lambda a: a.observe(event))
            pending = replace(event, adverse_outcome=None, adaptation_id=event_id + 1)
            batch("observe pending", lambda a: a.observe(pending))
            batch("resolve safe", lambda a: a.resolve_adaptation(event_id + 1, now, False))
    report(samples, npcs)
    print(
        f"Retained Python allocation difference: {retained(True) - retained(False):.1f} bytes/NPC"
    )


def batches(npcs, ticks):
    actors = [Character(str(i)) for i in range(npcs)]
    event = Experience(0, "delivery", 0, 0.12, danger=0.4)
    pairs = [(actor, actor.respond(event)) for actor in actors]
    for count in (2, 4, 8, 16):
        options = tuple(Action(str(i), bias=i / count, avoidance=0.5) for i in range(count))

        def prepare():
            return tuple(ActionRequest(c, d, options) for c, d in pairs)

        jobs = prepare()
        samples = {}
        for name, run in (
            ("prepare", prepare),
            ("individual", lambda: tuple(c.evaluate_actions(d, options) for c, d in pairs)),
            ("batch", lambda: evaluate_batch(jobs)),
            ("names", lambda: evaluate_batch(jobs, best_only=True)),
        ):
            times = samples[name] = []
            for tick in range(HISTORY + ticks):
                start = perf_counter_ns()
                result = run()
                if tick >= HISTORY:
                    times.append((perf_counter_ns() - start) / 1e6)
                del result
        print(f"{count} candidates")
        report(samples, npcs)


def runtime(npcs, ticks, count):
    actors = [Character(str(i), memory_limit=HISTORY) for i in range(npcs)]
    for tick in range(count):
        event = Experience(tick, str(tick), 0, 0.12, True, danger=0.4)
        for actor in actors:
            actor.observe(event)
    snapshots = [actor.save() for actor in actors]
    print(f"{count} events, {len(snapshots[0])} bytes for first character")
    samples = {}
    for name, run, inputs in (
        ("inspect", Character.inspect, actors),
        ("save", Character.save, actors),
        ("restore", Character.restore, snapshots),
    ):
        times = samples[name] = []
        for tick in range(HISTORY + ticks):
            start = perf_counter_ns()
            for value in inputs:
                run(value)
            if tick >= HISTORY:
                times.append((perf_counter_ns() - start) / 1e6)
    report(samples, npcs)


def report(samples, npcs):
    print("Operation               Median ms     p95 ms   Median us/NPC")
    for mode, times in samples.items():
        mid = median(times)
        p95 = sorted(times)[ceil(0.95 * len(times)) - 1]
        print(f"{mode:<22} {mid:10.3f} {p95:10.3f} {mid * 1000 / npcs:15.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npcs", type=int, default=1000, help="Characters per batch")
    parser.add_argument("--ticks", type=int, default=100, help="Timed batches per operation")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--learning", action="store_true", help="Measure preference and outcome learning"
    )
    mode.add_argument("--batch", action="store_true", help="Compare shared action sets")
    mode.add_argument("--actions", action="store_true", help="Score and rank 2 to 16 actions")
    mode.add_argument(
        "--goals",
        action="store_true",
        help="Time scoring with goals and measure the cost of updating or saving them",
    )
    mode.add_argument(
        "--relationships", type=int, choices=(0, 1, 4, 16, 64), help="Relationships per NPC"
    )
    mode.add_argument(
        "--adaptation", type=int, choices=(0, 4, 32), help="Adaptation contexts per NPC"
    )
    mode.add_argument(
        "--runtime", type=int, choices=(0, 8, HISTORY), help="Retained experiences per NPC"
    )
    args = parser.parse_args()
    if min(args.npcs, args.ticks) < 1:
        parser.error("--npcs and --ticks must be positive")
    print(f"Python {platform.python_version()} on {platform.platform()} ({platform.machine()})")
    print(f"{args.npcs} NPCs per batch, {HISTORY} warmup ticks, {args.ticks} timed ticks")
    print(f"Backend {backend}")
    print("Retained memory covers Python allocations traced by tracemalloc only.")
    if args.batch:
        return batches(args.npcs, args.ticks)
    if args.runtime is not None:
        return runtime(args.npcs, args.ticks, args.runtime)
    if args.adaptation is not None:
        return adaptation(args.npcs, args.ticks, args.adaptation)
    if args.relationships is not None:
        return relationships(args.npcs, args.ticks, args.relationships)
    if args.learning:
        return learning(args.npcs, args.ticks)
    if args.actions or args.goals:
        return actions(args.npcs, args.ticks, args.goals)
    report(timings(args.npcs, args.ticks), args.npcs)
    size = min(args.npcs, 100)
    print(
        f"Retained Python allocations per NPC ({size} sampled, {HISTORY} events each): "
        f"{retained_bytes(size) / 1024:.1f} KiB"
    )


if __name__ == "__main__":
    main()
