"""Fit arousal baselines and score forecasts on held-out sessions."""

import gc
import math
import time
import tracemalloc
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import accumulate, groupby
from random import Random
from statistics import fmean

from semblance import Character
from semblance.character import Character as ReferenceCharacter
from semblance.emotion import EmotionalState

from ..metrics import replay_weights, spread
from . import controls, events
from .controls import signs as directions
from .telemetry import load


def ranks(values):
    result = [0.0] * len(values)
    start = 0
    order = sorted(range(len(values)), key=values.__getitem__)
    for _, group in groupby(order, values.__getitem__):
        indices = list(group)
        rank = start + (len(indices) - len(values)) / 2
        for i in indices:
            result[i] = rank
        start += len(indices)
    return result


def correlation(a, b):
    denom = math.sqrt(sum(v * v for v in a) * sum(v * v for v in b))
    return sum(i * j for i, j in zip(a, b)) / denom if denom else 0.0


def average(records):
    values = defaultdict(list)
    for record in records:
        for k, v in record.items():
            values[k].append(v)
    return {k: fmean(v) for k, v in values.items()}


def people(results):
    by_person = defaultdict(list)
    for key, report in results.items():
        by_person[key[0]].append(report)
    return {p: average(rows) for p, rows in by_person.items()}


STATES = (
    "demand",
    "onset",
    "onset_no_recall",
    "onset_familiarity",
    "no_recall",
    "familiarity",
    "outcomes",
    "uniform",
    "shuffled",
)
COMBINED = {
    "time_activity": None,
    "telemetry": None,
    "combined_onset_no_recall": "onset_no_recall",
    "combined_onset_familiarity": "onset_familiarity",
    "combined_no_recall": "no_recall",
    "combined_familiarity": "familiarity",
    "combined_outcomes": "outcomes",
    "combined_uniform": "uniform",
    "combined_shuffled": "shuffled",
}
PRIMARY = {
    "outcomes-familiarity",
    "combined_outcomes-combined_familiarity",
    "combined_outcomes-time_activity",
}
MATCHED = (
    "onset_familiarity-onset_no_recall",
    "familiarity-no_recall",
    "outcomes-no_recall",
    "outcomes-familiarity",
    "outcomes-uniform",
    "outcomes-shuffled",
)
COMPARISONS = (
    *MATCHED,
    "combined_outcomes-combined_uniform",
    "combined_outcomes-combined_shuffled",
    "combined_outcomes-telemetry",
    "combined_no_recall-telemetry",
    "telemetry-time_activity",
    "no_recall-onset_no_recall",
    "familiarity-onset_familiarity",
    "no_recall-demand",
    "outcomes-demand",
    "outcomes-time",
    "outcomes-activity",
    "combined_no_recall-time_activity",
    "combined_familiarity-time_activity",
    "combined_outcomes-time_activity",
    "combined_familiarity-combined_no_recall",
    "combined_outcomes-combined_no_recall",
    "combined_outcomes-combined_familiarity",
    "combined_no_recall-combined_onset_no_recall",
    "combined_familiarity-combined_onset_familiarity",
)
TOL = 1e-12


class UniformDamping(EmotionalState):
    """Remove the effect of prior harm on habituation while preserving danger and control."""

    def respond(self, experience, before, appraisal, prior):
        return super().respond(
            experience, before, replace(appraisal, expected_consequence=0.0), prior
        )


def simulate(name, inputs, *, diagnostics=True):
    recall = name in ("onset_familiarity", "familiarity", "outcomes", "uniform", "shuffled")
    onset = name in ("onset", "onset_no_recall", "onset_familiarity")
    # Only the Python backend lets these controls replace emotion or memory state
    character = ReferenceCharacter if name in ("uniform", "shuffled") else Character
    actor = character(
        "participant",
        memory_limit=len(events.LABELS),
        recall_outcomes=name not in ("familiarity", "onset_familiarity"),
    )
    if name == "uniform":
        actor._state = UniformDamping(actor.personality)
    if name == "shuffled":
        rng = Random(inputs[0].seed)
        past = []
    actor.advance(inputs[0].t - 3)
    levels, appraisals = [], {}
    for w in inputs:
        actor.advance(w.t, demand=w.activity)
        cue = w.onset if onset else w.rich
        if cue and name != "demand":
            if name == "onset":
                actor.observe(cue)
            else:
                if name == "shuffled":
                    actor._history = controls.shuffled_history(past, rng)
                decision = actor.respond(cue, recall=recall)
                if name == "shuffled":
                    past.append(cue)
                if diagnostics:
                    appraisals[w.t] = decision.appraisal
        levels.append(actor.emotion_at(w.t).arousal)
    return levels, appraisals


def telemetry(inputs):
    """Give the linear baseline the same current cues and running totals."""
    cues = [w.rich for w in inputs]
    harm = [e.danger if e else 0.0 for e in cues]
    net = [(e.consequence or 0.0) if e else 0.0 for e in cues]
    return {
        "pressure": [w.activity for w in inputs],
        "harm": harm,
        "net": net,
        "known": [int(e is not None and e.consequence is not None) for e in cues],
        "total_harm": list(accumulate(harm)),
        "total_net": list(accumulate(net)),
        **{
            "cue/" + label: [int(e is not None and e.label == label) for e in cues]
            for label in events.LABELS
        },
    }


def predict(inputs, coefficients=None):
    paths = {
        "time": [w.t for w in inputs],
        "activity": list(accumulate(w.activity for w in inputs)),
    }
    appraisals = {}
    for name in STATES:
        paths[name], appraisals[name] = simulate(name, inputs)
    for name, beta in (coefficients or {}).items():
        features = paths | telemetry(inputs) if name == "telemetry" else paths
        paths[name] = combine(features, beta)
    return paths, appraisals


def combine(paths, beta):
    rows = zip(*(paths[name] for name in beta), strict=True)
    return [math.sumprod(beta.values(), row) for row in rows]


def fit(train):
    """Fit within blocks using training data alone for regression and normalization."""
    import numpy as np

    sessions = Counter(key[0] for key in train)
    signals = list(telemetry([]))
    features = ["time", "activity", *filter(None, COMBINED.values()), *signals]
    design = []
    for (person, _, _), blocks in train.items():
        for inputs, target in blocks:
            paths, _ = predict(inputs)
            paths.update(telemetry(inputs))
            n = len(inputs)
            y = np.array(ranks(target)) / n
            matrix = np.column_stack([*(paths[k] for k in features), y])
            weight = 1 / math.sqrt(sessions[person] * len(blocks) * n)
            design.append((matrix - matrix.mean(axis=0)) * weight)
    data = np.vstack(design)
    coefficients = {}
    for name, state in COMBINED.items():
        keys = ["time", "activity"]
        if name == "telemetry":
            keys.extend(signals)
        elif state:
            keys.append(state)
        x = data[:, [features.index(k) for k in keys]]
        beta, _, rank, _ = np.linalg.lstsq(x, data[:, -1], rcond=None)
        if rank != len(keys) and name != "telemetry":
            raise ValueError(f"Unidentifiable combination {name}")
        coefficients[name] = dict(zip(keys, beta.tolist(), strict=True))
    return coefficients


def partition(sessions, split):
    arms = {name: {} for name in split}
    counts = {name: Counter() for name in arms}
    membership = {p: arm for arm, ids in split.items() for p in ids}
    if len(membership) != sum(map(len, split.values())):
        raise ValueError("Overlapping participants")
    if membership.keys() != {key[0] for key in sessions}:
        raise ValueError("Participant and session rosters differ")
    for key, blocks in sessions.items():
        arm = membership[key[0]]
        rows = arms[arm][key] = []
        for i, block in enumerate(blocks):
            seed = Random(f"41703/{key}/{i}").getrandbits(64)
            inputs, flags = events.prepare(
                key[1], ((r[0], r[1], r[2], r[4]) for r in block), seed=seed
            )
            counts[arm].update(flags)
            rows.append((inputs, [r[3] for r in block]))
    return arms, counts


def diagnostics(inputs, paths, appraisals, state_counts, changes):
    quiet = [i for i, w in enumerate(inputs) if i and not w.activity and w.rich is None]
    for name in STATES:
        x = paths[name]
        drops = [x[i - 1] - x[i] for i in quiet]
        state_counts[name].update(
            bins=len(x),
            ceiling=x.count(1.0),
            near=sum(a >= 0.95 for a in x),
            quiet=len(quiet),
            declining=sum(d > TOL for d in drops),
            total_drop=sum(drops),
        )
    for pair in MATCHED:
        new, old = pair.split("-")
        x, y = paths[new], paths[old]
        delta = [a - b for a, b in zip(x, y, strict=True)]
        a, b = appraisals[new], appraisals[old]
        if a.keys() != b.keys():
            raise ValueError("Mismatched event times")
        shifts = [
            max(
                abs(getattr(a[t], k) - getattr(b[t], k))
                for k in ("control", "danger", "uncertainty")
            )
            for t in a
        ]
        changes[pair].update(
            windows=len(x),
            changed=sum(abs(v) > TOL for v in delta),
            higher=sum(v > TOL for v in delta),
            lower=sum(v < -TOL for v in delta),
            absolute=sum(map(abs, delta)),
            signed=sum(delta),
            transitions=len(x) - 1,
            direction_flips=sum(i != j for i, j in zip(directions(x), directions(y), strict=True)),
            decisions=len(shifts),
            appraisal_changed=sum(v > TOL for v in shifts),
            appraisal_absolute=sum(shifts),
        )


def rates(states, changes):
    for c in states.values():
        c["saturation"] = c["ceiling"] / c["bins"]
        c["near_saturation"] = c["near"] / c["bins"]
        c["quiet_drop"] = c["total_drop"] / c["quiet"] if c["quiet"] else None
        c["quiet_decline_rate"] = c["declining"] / c["quiet"] if c["quiet"] else None
    for c in changes.values():
        c["changed_fraction"] = c["changed"] / c["windows"]
        c["mean_abs"] = c["absolute"] / c["windows"]
        c["mean_signed"] = c["signed"] / c["windows"]
        c["mean_abs_if_changed"] = c["absolute"] / c["changed"] if c["changed"] else None
        c["mean_appraisal_shift"] = (
            c["appraisal_absolute"] / c["decisions"] if c["decisions"] else None
        )


def calibrate(train, coefficients):
    changes = {}
    for (person, _, _), blocks in train.items():
        for inputs, target in blocks:
            paths, _ = predict(inputs, coefficients)
            controls.collect(changes, person, paths, target)
    return controls.calibrate(changes)


def score(paths, target, thresholds=None):
    target_ranks, signs = ranks(target), directions(target)
    scores = {"tie_direction": signs.count(0) / len(signs)}
    for name, path in paths.items():
        scores[name] = correlation(ranks(path), target_ranks)
        scores[name + "_direction"] = fmean(
            i == j for i, j in zip(directions(path), signs, strict=True)
        )
        if thresholds is not None:
            scores[name + "_calibrated"] = fmean(
                i == j for i, j in zip(directions(path, thresholds[name]), signs, strict=True)
            )
    return scores


def encounters(inputs, paths, appraisals, target, counts, groups, key):
    """Rank only encounters, but measure direction from the preceding window."""
    positions = defaultdict(list)
    harm = defaultdict(list)
    for i, w in enumerate(inputs):
        e = w.rich
        if e is None:
            continue
        a = appraisals["outcomes"][w.t]
        group = "repeat" if a.familiarity else "first"
        positions[group].append(i)
        c = counts[group]
        c["events"] += 1
        previous = harm[e.memory_key]
        if previous:
            c["multiple_prior_harms" if len(previous) > 1 else "one_prior_harm"] += 1
            c["prior_death"] += max(previous) == 1.0
            c["arousal_above_uniform_after_harm"] += (
                paths["outcomes"][i] > paths["uniform"][i] + TOL
            )
        if e.consequence is not None and a.outcome_support:
            c["known_pairs"] += 1
            c["absolute_error"] += abs(e.consequence - a.expected_consequence)
        if e.danger:
            previous.append(e.danger)

    for group, indices in positions.items():
        transitions = [i for i in indices if i]
        counts[group]["transitions"] += len(transitions)
        eligible = len(indices) >= 3
        counts[group]["rank_blocks"] += eligible
        report = {}
        target_ranks = ranks([target[i] for i in indices]) if eligible else []
        observed = directions(target)
        for name in (
            "time_activity",
            "telemetry",
            "no_recall",
            "familiarity",
            "outcomes",
            "uniform",
            "shuffled",
            "combined_no_recall",
            "combined_familiarity",
            "combined_outcomes",
            "combined_shuffled",
        ):
            path = paths[name]
            if eligible:
                report[name] = correlation(ranks([path[i] for i in indices]), target_ranks)
            if transitions:
                predicted = directions(path)
                report[name + "_direction"] = fmean(
                    predicted[i - 1] == observed[i - 1] for i in transitions
                )
        if report:
            groups[group][key].append(report)


def encounter_report(groups, counts, contrast):
    report = {}
    for group, sessions in groups.items():
        c = counts[group]
        participants = people({k: average(blocks) for k, blocks in sessions.items()})
        ranked = [p for p in participants.values() if "outcomes" in p]
        report[group] = dict(
            c,
            direction_people=sum("outcomes_direction" in p for p in participants.values()),
            rank_people=len(ranked),
            mean_surprise=c["absolute_error"] / c["known_pairs"] if c["known_pairs"] else None,
            scores=average(participants.values()),
            paired_rank={
                name: contrast([p["outcomes"] - p[name] for p in ranked])
                for name in ("no_recall", "familiarity", "uniform", "shuffled")
            },
        )
    return report


def summarize(test, coefficients, contrast, thresholds=None):
    states, changes = defaultdict(Counter), defaultdict(Counter)
    counts = defaultdict(Counter)
    groups = defaultdict(lambda: defaultdict(list))
    deltas = {}
    results = {}
    for key, blocks in test.items():
        reports = []
        for inputs, target in blocks:
            paths, appraisals = predict(inputs, coefficients)
            diagnostics(inputs, paths, appraisals, states, changes)
            encounters(inputs, paths, appraisals, target, counts, groups, key)
            controls.collect(deltas, key[0], paths, target)
            reports.append(score(paths, target, thresholds))
        results[key] = average(reports)
    rates(states, changes)
    participants = people(results)
    means = average(participants.values())
    models = {}
    for name in ("time", "activity", *STATES, *coefficients):
        models[name] = dict(
            rank=means[name],
            direction=means[name + "_direction"],
            rank_interval=contrast([p[name] for p in participants.values()]).get("interval"),
            direction_interval=contrast(
                [p[name + "_direction"] for p in participants.values()]
            ).get("interval"),
        )
        if thresholds is not None:
            models[name]["calibrated_direction"] = means[name + "_calibrated"]
            models[name]["calibrated_gain_interval"] = contrast(
                [p[name + "_calibrated"] - p[name + "_direction"] for p in participants.values()]
            ).get("interval")
    pairs = {}
    for pair in COMPARISONS:
        new, old = pair.split("-")
        pairs[pair] = contrast(
            [p[new] - p[old] for p in participants.values()], primary=pair in PRIMARY
        )
        pairs[pair]["direction_gain"] = means[new + "_direction"] - means[old + "_direction"]
        pairs[pair]["direction_interval"] = contrast(
            [p[new + "_direction"] - p[old + "_direction"] for p in participants.values()]
        ).get("interval")

    domains = {}
    for level, group in (("game", str), ("genre", events.GENRES.get)):
        for domain in sorted({group(k[1]) for k in results}):
            subset = {k: v for k, v in results.items() if group(k[1]) == domain}
            participants = people(subset)
            domains[level + "/" + domain] = dict(
                people=len(participants),
                sessions=len(subset),
                scores={
                    k: v
                    for k, v in average(participants.values()).items()
                    if not k.endswith("_calibrated")
                },
            )
    return dict(
        models=models,
        paired=pairs,
        no_change_direction=means["tie_direction"],
        direction=controls.direction_report(deltas, thresholds) if thresholds is not None else {},
        encounters=encounter_report(groups, counts, contrast),
        states=states,
        recall=changes,
        domains=domains,
    )


def forecast_one(inputs, name, coefficients):
    if name in STATES:
        return simulate(name, inputs, diagnostics=False)[0]
    paths = {}
    if name != "activity":
        paths["time"] = [w.t for w in inputs]
    if name != "time":
        paths["activity"] = list(accumulate(w.activity for w in inputs))
    if name in paths:
        return paths[name]
    if name == "telemetry":
        paths.update(telemetry(inputs))
    if state := COMBINED[name]:
        paths[state] = simulate(state, inputs, diagnostics=False)[0]
    return combine(paths, coefficients[name])


def benchmark(test, coefficients):
    blocks = [inputs for session in test.values() for inputs, _ in session]
    n = sum(map(len, blocks))
    times = {name: [] for name in ("time", "activity", *STATES, *coefficients)}
    names = list(times)
    for run in range(6):
        for name in names:
            start = time.perf_counter_ns()
            for inputs in blocks:
                forecast_one(inputs, name, coefficients)
            if run:
                times[name].append((time.perf_counter_ns() - start) / n / 1000)
        names = names[7:] + names[:7]
    report = {}
    for name, samples in times.items():
        gc.collect()
        tracemalloc.start()
        try:
            for inputs in blocks:
                forecast_one(inputs, name, coefficients)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        report[name] = dict(us_per_window=spread(samples), peak_python_bytes=peak)
    return report


def run(folder, partition_people, smoke, contrast, reference=None):
    sessions, inventory, split = load(folder, partition_people, smoke)
    arms, signals = partition(sessions, split)
    del sessions
    sizes = {
        name: dict(
            people=len(split[name]),
            sessions=len(arm),
            bins=sum(len(inputs) for blocks in arm.values() for inputs, _ in blocks),
        )
        for name, arm in arms.items()
    }
    coefficients = replay_weights(fit(arms["train"]), reference)
    thresholds = calibrate(arms["train"], coefficients)
    return dict(
        partition=sizes,
        inventory=inventory,
        signal_windows=signals,
        coefficients=coefficients,
        primary=sorted(PRIMARY),
        **summarize(arms["test"], coefficients, contrast, thresholds),
        resources=benchmark(arms["test"], coefficients),
    )
