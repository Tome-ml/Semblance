"""Shuffle past outcomes and weight direction scores by participant."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise
from statistics import fmean

from semblance.memory import Memory


def shuffled_history(past, rng):
    """Shuffle observed outcomes in the available history, preserving gaps."""
    outcomes = [e.consequence for e in past if e.consequence is not None]
    rng.shuffle(outcomes)
    memory = Memory(None)
    for e in past:
        if e.consequence is not None:
            e = replace(e, consequence=outcomes.pop())
        memory.record(e)
    return memory


def signs(values, threshold=0):
    return [(b - a > threshold) - (a - b > threshold) for a, b in pairwise(values)]


def collect(changes, person, paths, target):
    """Score adjacent windows within a block, never across blocks."""
    rows = changes.setdefault(person, defaultdict(list))
    rows["target"].extend(signs(target))
    rows["constant"].extend([0.0] * (len(target) - 1))
    for name, path in paths.items():
        rows[name].extend(b - a for a, b in pairwise(path))


def weights(changes):
    """Give each participant equal weight within each direction they exhibit."""
    totals = Counter()
    counts = {}
    for person, rows in changes.items():
        counts[person] = Counter(rows["target"])
        totals.update(counts[person].keys())
    return [
        1 / (totals[y] * counts[person][y])
        for person, rows in changes.items()
        for y in rows["target"]
    ]


def calibrate(changes):
    """Group tied magnitudes and choose the smallest optimal threshold."""
    import numpy as np

    mass = np.asarray(weights(changes))
    targets = np.concatenate([rows["target"] for rows in changes.values()])
    thresholds = {}
    for name in next(iter(changes.values())):
        if name == "target":
            continue
        delta = np.concatenate([rows[name] for rows in changes.values()])
        # Crossing the threshold trades correct nonzero signs for correct ties
        gain = mass * ((targets == 0).astype(float) - (np.sign(delta) == targets))
        levels, groups = np.unique(np.abs(delta), return_inverse=True)
        curve = np.r_[0.0, np.cumsum(np.bincount(groups, weights=gain))]
        best = np.flatnonzero(curve >= curve.max() - 1e-12)[0]
        thresholds[name] = float(levels[best - 1]) if best else 0.0
    return thresholds


def direction_report(changes, thresholds):
    mass = weights(changes)
    targets = [y for rows in changes.values() for y in rows["target"]]
    labels = {-1: "fall", 0: "tie", 1: "rise"}
    report = {}
    for name, threshold in thresholds.items():
        deltas = [d for rows in changes.values() for d in rows[name]]
        model = report[name] = dict(threshold=threshold)
        for key, cutoff in (("raw", 0.0), ("calibrated", threshold)):
            correct = Counter()
            for y, d, w in zip(targets, deltas, mass, strict=True):
                if (d > cutoff) - (d < -cutoff) == y:
                    correct[y] += w
            recall = {labels[y]: correct[y] for y in sorted(set(targets))}
            model[key] = dict(balanced_accuracy=fmean(recall.values()), recall=recall)
    return report
