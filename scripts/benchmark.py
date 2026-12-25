"""Measure Python NPC update costs on the current machine."""

import argparse
import gc
import json
import platform
import tracemalloc
from math import ceil
from statistics import median
from time import perf_counter_ns

from semblance import Action, Character, Experience, OutcomeLearner, PreferenceLearner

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
    # Separate populations keep recall settings and clocks independent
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
    # Allocate distinct histories for this measurement outside timed batches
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
    for name, model in (("Bayesian", PreferenceLearner), ("Outcome", OutcomeLearner)):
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
            for step in steps[:HISTORY]:
                update(actor, *step)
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
            for c, key, v in steps[HISTORY:]:
                tokens = [actor.record(key, context=c) for actor in actors]
                start = perf_counter_ns()
                for actor, token in zip(actors, tokens, strict=True):
                    actor.resolve(token, v)
                resolved = perf_counter_ns()
                for snapshot in snapshots:
                    model.restore(snapshot)
                restored = perf_counter_ns()
                delayed["resolve"].append((resolved - start) / 1e6)
                delayed["restore"].append((restored - resolved) / 1e6)
            report(delayed, npcs)


def actions(npcs, ticks):
    for size in (2, 4, 8, 16):
        options = [
            Action(str(i), bias=i / size, avoidance=0.5, initiative=-0.3) for i in range(size)
        ]
        names = [a.name for a in options]
        for mode in ("off", "zero", "on", "restricted"):
            enabled = mode != "off"
            influence = 0.2 if mode in ("on", "restricted") else 0
            choices = [str(i) for i in range(256)] if mode == "restricted" else names
            batch = []
            for i in range(npcs):
                guard = Character(str(i), learning=enabled)
                decision = guard.respond(delivery(0))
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

            # Keep the decisions and learner histories outside the allocation sample
            sample = batch[:100]
            gc.collect()
            tracemalloc.start()
            results = [evaluate(*args) for args in sample]
            used = tracemalloc.get_traced_memory()[0] / len(results)
            tracemalloc.stop()
            print(f"{size} actions, prediction={mode}, {used:.1f} retained bytes/result")
            samples = {"evaluate + best": [], "evaluate + rank": []}
            for _ in range(ticks):
                start = perf_counter_ns()
                for args in batch:
                    evaluate(*args).best
                selected = perf_counter_ns()
                for args in batch:
                    evaluate(*args).ranked
                ranked = perf_counter_ns()
                samples["evaluate + best"].append((selected - start) / 1e6)
                samples["evaluate + rank"].append((ranked - selected) / 1e6)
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
        "--learning", action="store_true", help="Compare preference learners across three contexts"
    )
    mode.add_argument("--actions", action="store_true", help="Score and rank 2 to 16 actions")
    args = parser.parse_args()
    if min(args.npcs, args.ticks) < 1:
        parser.error("--npcs and --ticks must be positive")
    print(f"Python {platform.python_version()} on {platform.platform()} ({platform.machine()})")
    print(f"{args.npcs} NPCs per batch, {HISTORY} warmup ticks, {args.ticks} timed ticks")
    if args.learning:
        return learning(args.npcs, args.ticks)
    if args.actions:
        return actions(args.npcs, args.ticks)
    report(timings(args.npcs, args.ticks), args.npcs)
    size = min(args.npcs, 100)
    print(
        f"Retained Python allocations per NPC ({size} sampled, {HISTORY} events each): "
        f"{retained_bytes(size) / 1024:.1f} KiB"
    )


if __name__ == "__main__":
    main()
