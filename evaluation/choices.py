"""Predict the next Iowa Gambling Task choice using only preceding feedback."""

import csv
from collections import defaultdict
from random import Random
from statistics import fmean
from zipfile import ZipFile

from semblance import Character, Emotion, Expectation, Experience
from semblance.appraisal import appraise
from semblance.memory import Memory

if __package__:
    from .controls import shuffled_history
else:
    from controls import shuffled_history


def participants(path):
    with ZipFile(path) as archive:
        for size, n in ((95, 15), (100, 504), (150, 98)):
            matrices = []
            for name, field in (
                ("choice", "Choice"),
                ("wi", "Wins"),
                ("lo", "Losses"),
                ("index", "Study"),
            ):
                raw = archive.read(f"IGTdataSteingroever2014/{name}_{size}.csv")
                header, *rows = csv.reader(raw.decode("ascii").splitlines())
                expected = (
                    ["Subj", "Study"]
                    if name == "index"
                    else [f"{field}_{i + 1}" for i in range(size)]
                )
                if header != expected or len(rows) != n:
                    raise ValueError("Unexpected IGT matrix layout")
                matrices.append(rows)
            for i, (cards, wins, losses, index) in enumerate(zip(*matrices, strict=True), 1):
                if (
                    len(index) != 2
                    or index[0] != str(i)
                    or not index[1]
                    or any(
                        len(row) != size + 1 or row[0] != f"Subj_{i}"
                        for row in (cards, wins, losses)
                    )
                ):
                    raise ValueError("Misaligned IGT participant")
                trials = []
                for card, win, loss in zip(cards[1:], wins[1:], losses[1:], strict=True):
                    deck, reward, penalty = int(card) - 1, int(win), int(loss)
                    if not (0 <= deck < 4 and 40 <= reward <= 170 and -2500 <= penalty <= 0):
                        raise ValueError("Invalid IGT choice or feedback")
                    trials.append((deck, reward + penalty))
                yield index[1], f"{size}/{i}", trials


def forecasts(trials, seed):
    actor = Character("player")
    prior = Expectation()
    history = Memory(None)
    rng = Random(seed)
    counts, totals = [0] * 4, [0] * 4
    for t, (last, net) in enumerate(trials[:-1], 1):
        counts[last] += 1
        totals[last] += net
        value = net / (100 + abs(net))
        history.record(Experience(t - 1, str(last), 0, 0, consequence=value))
        cues = [Experience(t, str(i), 0, 0, danger=0.5) for i in range(4)]
        # Compare all options at the same neutral state without recording hypothetical visits
        shuffled = shuffled_history(history.events, rng)
        scores = defaultdict(list)
        for i, cue in enumerate(cues):
            trace = history.recall(cue)
            for name, memory in (
                ("no_recall", (0.0, 0.0, 0.0, 0.0)),
                ("familiarity", (trace[0], 0.0, 0.0, 0.0)),
                ("outcomes", trace),
                ("shuffled", shuffled.recall(cue)),
            ):
                a = appraise(cue, actor.personality, prior, memory, None, actor.expectation)
                scores[name].append(actor.tendencies(a, Emotion()).initiative)
            scores["last"].append(float(i == last))
            scores["frequency"].append(counts[i])
            scores["mean_payoff"].append(totals[i] / counts[i] if counts[i] else 0.0)
        yield scores


def credit(scores, chosen):
    best = max(scores)
    return 1 / scores.count(best) if scores[chosen] == best else 0.0


def run(path, smoke, contrast):
    by_study = defaultdict(list)
    choices = 0
    for study, person, trials in participants(path):
        if smoke and by_study[study]:
            continue
        hits = defaultdict(list)
        for row, (chosen, _) in zip(forecasts(trials, "41703/" + person), trials[1:], strict=True):
            choices += 1
            for name, scores in row.items():
                hits[name].append(credit(scores, chosen))
        by_study[study].append({k: fmean(v) for k, v in hits.items()})

    def means(rows):
        return {name: fmean(r[name] for r in rows) for name in rows[0]}

    rows = [row for study in by_study.values() for row in study]
    return dict(
        people=len(rows),
        choices=choices,
        accuracy=means(rows),
        paired_accuracy_gain={
            k: contrast(
                [r["outcomes"] - r[k] for r in rows],
                primary=k in ("familiarity", "shuffled", "last"),
            )
            for k in rows[0]
            if k != "outcomes"
        },
        studies={k: dict(people=len(v), accuracy=means(v)) for k, v in by_study.items()},
    )
