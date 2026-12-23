"""Measure Python NPC update costs on the current machine."""

import argparse
import gc
import platform
import tracemalloc
from math import ceil
from statistics import median
from time import perf_counter_ns

from semblance import Character, Experience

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npcs", type=int, default=1000, help="Characters per batch")
    parser.add_argument("--ticks", type=int, default=100, help="Timed batches per operation")
    args = parser.parse_args()
    if min(args.npcs, args.ticks) < 1:
        parser.error("--npcs and --ticks must be positive")
    print(f"Python {platform.python_version()} on {platform.platform()} ({platform.machine()})")
    print(f"{args.npcs} NPCs per batch, {HISTORY} warmup ticks, {args.ticks} timed ticks")
    print("Operation               Median ms     p95 ms   Median us/NPC")
    for mode, times in timings(args.npcs, args.ticks).items():
        mid = median(times)
        p95 = sorted(times)[ceil(0.95 * len(times)) - 1]
        print(f"{mode:<22} {mid:10.3f} {p95:10.3f} {mid * 1000 / args.npcs:15.3f}")
    size = min(args.npcs, 100)
    print(
        f"Retained Python allocations per NPC ({size} sampled, {HISTORY} events each): "
        f"{retained_bytes(size) / 1024:.1f} KiB"
    )


if __name__ == "__main__":
    main()
