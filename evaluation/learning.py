"""Fit on the original archive. Score independent tasks only with a frozen fit."""

import argparse
import json
import os
import platform
from pathlib import Path
from random import Random

import numpy as np

from semblance import Character, Emotion, Experience, PreferenceLearner
from semblance.appraisal import appraise
from semblance.learning.outcomes import _PARAMETERS, _Context, _Trace
from semblance.memory import Memory

from . import datasets, validate
from .metrics import replay_weights
from .studies import choices, transfer

SEED = 41703
RATES = (0.0, 0.5, 0.8, 0.95, 0.99)
HABIT = ("count", "repeat", "run", "persistence", "recency", "transition")
NOW = ("win", "loss")
PAST = ("gain", "frequency", "severity", "last_gain", "last_harm")
BASE = HABIT + NOW
FEATURES = BASE + PAST
SIMPLE = {
    "uniform": (),
    "most_frequent": ("count",),
    "repeat": ("repeat",),
    "win_stay_lose_shift": ("stay",),
    "mean_payoff": ("mean",),
    "ew_payoff": ("ew",),
    "rescorla_wagner": ("rw",),
    "bayesian": ("bayes",),
    "familiarity": ("familiarity",),
    "outcomes": ("outcomes",),
    "history": HABIT,
    "immediate": BASE,
    "history_recall": HABIT + ("outcomes",),
    "history_payoff": HABIT + ("mean",),
    "immediate_past_mean": BASE + ("prior_mean",),
}
ABLATIONS = {
    "no_frequency": ("frequency",),
    "no_severity": ("severity",),
    "no_immediate": NOW,
    "no_recency": ("recency",),
    "no_latest": ("last_gain", "last_harm"),
    "no_transition": ("transition",),
}
CANDIDATES = ("enhanced", "no_decay")
METRICS = ("accuracy", "log_loss", "brier", "ece")


def development(root):
    source = json.loads((datasets.EVALUATION / "provenance.json").read_text(encoding="utf8"))[
        "choices"
    ]
    path = datasets.acquire(root, "choices", source) / source["files"][0]["name"]
    for study, person, trials in choices.participants(path):
        yield study, person, [(i, v / (100 + abs(v)), v, 0) for i, v in trials]


def prefixes(trials, k, seed):
    actor = Character("observer")
    memory = Memory(k)
    labels = tuple(map(str, range(k)))
    bayes = PreferenceLearner(labels)
    state = _Context()
    totals = np.zeros(k)
    counts = np.zeros(k)
    q = np.zeros((k, len(RATES)))
    means = q.copy()
    rates = np.asarray(RATES)
    past = [[_Trace() for _ in labels] for _ in rates]
    known = []
    rng = Random(seed)
    for t in range(len(trials)):
        if t:
            prior = bayes.predict("", "").probabilities
            shuffled = [[_Trace() for _ in labels] for _ in (*RATES, 1)]
            values = [v for _, v in known]
            rng.shuffle(values)
            for (i, _), v in zip(known, values, strict=True):
                for rate, pool in zip((*RATES, 1), shuffled, strict=True):
                    pool[i].update(v, rate)
            rows = []
            for i, key in enumerate(labels):
                cue = Experience(t, key, 0, 0, danger=0.5)
                trace = memory.recall(cue)

                def initiative(history):
                    a = appraise(
                        cue,
                        actor.personality,
                        actor.expectation(key),
                        history,
                        None,
                        actor.expectation,
                    )
                    return actor.tendencies(a, Emotion()).initiative

                immediate = state.feedback
                stay = (
                    (int(immediate > 0) - int(immediate < 0))
                    if key == state.previous and immediate is not None
                    else 0
                )
                history = state.traces.get(key)
                mean = (
                    (history.gain - history.harm) / history.support
                    if history and history.support
                    else 0
                )
                rows.append(
                    (
                        *state.features(key),
                        stay,
                        totals[i] / counts[i] / 100 if counts[i] else 0,
                        prior[key],
                        initiative((trace[0], 0, 0, 0)),
                        initiative(trace),
                        mean,
                        *means[i],
                        *q[i],
                        *(v for pool in (*past, *shuffled) for v in pool[i].history()),
                    )
                )
            yield rows
        action, value, raw, _ = trials[t]
        if state.feedback is not None:
            index = int(state.previous)
            known.append((index, state.feedback))
            for rate, pool in zip(RATES, past, strict=True):
                pool[index].update(state.feedback, rate)
        key = labels[action]
        state.record(key, value, t + 1, 1)
        bayes.observe("", "", key)
        memory.record(Experience(t, key, 0, 0, consequence=value))
        if value is not None:
            totals[action] += raw
            means[action] = rates * means[action] + (1 - rates) * value if counts[action] else value
            counts[action] += 1
            q[action] += (1 - rates) * (value - q[action])


def design(sessions, k):
    names = (
        *FEATURES,
        "stay",
        "mean",
        "bayes",
        "familiarity",
        "outcomes",
        "prior_mean",
        *(f"{model}{i}" for model in ("ew", "rw") for i in range(len(RATES))),
        *(f"{key}{i}" for i in range(len(RATES)) for key in PAST),
        *(f"shuffle_{key}{i}" for i in range(len(RATES) + 1) for key in PAST),
    )
    people = {}
    rows, targets, windows, ids = [], [], [], []
    for session, (study, person, trials) in enumerate(sessions):
        if len(trials) < 2:
            continue
        p = people.setdefault((study, person), len(people))
        for t, x in enumerate(prefixes(trials, k, f"{SEED}/{study}/{person}/{session}"), 1):
            rows.append(np.asarray(x))
            ids.append(p)
            targets.append(trials[t][0])
            windows.append(trials[t][3])
    array = np.stack(rows)
    del rows
    return (
        dict(zip(names, array.transpose(2, 0, 1).copy(), strict=True)),
        np.array(targets),
        np.array(ids),
        list(people),
        np.array(windows),
    )


def softmax(logits):
    x = np.exp(logits - logits.max(axis=1, keepdims=True))
    return x / x.sum(axis=1, keepdims=True)


def fit(data, training):
    from scipy.optimize import minimize

    columns, y, ids, _, _ = data
    keep = training[ids]
    target = y[keep]
    w = 1 / np.bincount(ids)[ids[keep]]
    w /= w.sum()
    ix = np.arange(len(target))

    def estimate(keys, positive=False):
        x = np.ascontiguousarray(np.stack([columns[key][keep] for key in keys], axis=-1))
        scale = x.std(axis=(0, 1))
        scale[scale == 0] = 1
        x /= scale

        def objective(b):
            z = (x.reshape(-1, len(keys)) @ b).reshape(x.shape[:2])
            z -= z.max(axis=1, keepdims=True)
            mass = np.exp(z)
            sums = mass.sum(axis=1)
            loss = w @ (np.log(sums) - z[ix, target])
            p = mass / sums[:, None]
            p[ix, target] -= 1
            gradient = (p * w[:, None]).ravel() @ x.reshape(-1, len(keys))
            return loss, gradient

        result = minimize(
            objective,
            np.zeros(len(keys)),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, None)] if positive else None,
            options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 300, "maxls": 60},
        )
        if not result.success:
            raise ValueError((keys, result.message))
        return result.fun, dict(zip(keys, (result.x / scale).tolist(), strict=True))

    models = {"uniform": {}, "bayesian": {}}
    for name, keys in SIMPLE.items():
        if name in models:
            continue
        if name in ("ew_payoff", "rescorla_wagner"):
            models[name] = min(
                (estimate((keys[0] + str(i),), True) for i in range(len(RATES))),
                key=lambda pair: pair[0],
            )[1]
        else:
            models[name] = estimate(keys, len(keys) == 1)[1]
    models["no_decay"] = estimate(FEATURES)[1]
    variants = [BASE + tuple(f"{key}{i}" for key in PAST) for i in range(len(RATES))]
    fits = [estimate(keys) for keys in variants]
    best = min(range(len(fits)), key=lambda i: fits[i][0])
    models["enhanced"] = fits[best][1]
    for name, drop in ABLATIONS.items():
        models[name] = estimate(
            tuple(
                key for key, base in zip(variants[best], FEATURES, strict=True) if base not in drop
            )
        )[1]
    models["shuffled"] = estimate(BASE + tuple(f"shuffle_{key}{best}" for key in PAST))[1]
    models["shuffled_no_decay"] = estimate(
        BASE + tuple(f"shuffle_{key}{len(RATES)}" for key in PAST)
    )[1]
    return {"retention": RATES[best], "models": models}


def probabilities(columns, name, weights):
    if name == "bayesian":
        return columns["bayes"]
    z = np.zeros_like(columns["repeat"])
    for key, coef in weights.items():
        z += coef * columns[key]
    return softmax(z)


def metrics(p, y, ids):
    n = np.bincount(ids)
    top = p.max(axis=1)
    selected = p[np.arange(len(y)), y]
    hit = (selected == top) / (p == top[:, None]).sum(axis=1)
    loss = -np.log(selected)
    brier = (p * p).sum(axis=1) - 2 * selected + 1
    bins = np.minimum(9, (top * 10).astype(int))
    sums = np.bincount(ids * 10 + bins, hit - top, minlength=len(n) * 10)
    ece = np.abs(sums.reshape(-1, 10)).sum(axis=1)
    totals = np.stack([*(np.bincount(ids, x) for x in (hit, loss, brier)), ece], axis=1)
    return totals[n > 0] / n[n > 0, None]


def score(data, params, mask=None, windows=False):
    x, y, ids, _, ages = data
    if mask is not None:
        x = {name: col[mask] for name, col in x.items()}
        y, ids = y[mask], ids[mask]
    rows = {}
    adaptation = {}
    for name, weights in params["models"].items():
        p = probabilities(x, name, weights)
        rows[name] = metrics(p, y, ids)
        if windows:
            for key, subset in (
                ("1-5", (ages >= 1) & (ages <= 5)),
                ("6-10", (ages >= 6) & (ages <= 10)),
                ("11+", ages > 10),
            ):
                values = metrics(p[subset], y[subset], ids[subset])
                entry = adaptation.setdefault(
                    key, dict(predictions=int(subset.sum()), people=len(values), models={})
                )
                entry["models"][name] = averages(values)
    return rows, adaptation


def averages(values):
    return dict(zip(METRICS, values.mean(axis=0).tolist(), strict=True))


def contrasts():
    for name, control in zip(CANDIDATES, ("shuffled", "shuffled_no_decay"), strict=True):
        for key in (*SIMPLE, control):
            yield name, key
    yield "enhanced", "no_decay"
    for name in ABLATIONS:
        yield "enhanced", name


def differences(rows):
    return np.stack([rows[a][:, 0] - rows[b][:, 0] for a, b in contrasts()], axis=1)


def describe(rows, count, paired=True):
    result = dict(
        people=len(rows["uniform"]),
        predictions=int(count),
        models={name: averages(x) for name, x in rows.items()},
    )
    if paired:
        delta = differences(rows)
        rng = np.random.default_rng(SEED)
        n = len(delta)
        means = rng.multinomial(n, np.full(n, 1 / n), size=10000) @ delta / n
        result["accuracy_gain"] = {}
        for i, (a, b) in enumerate(contrasts()):
            d = delta[:, i]
            result["accuracy_gain"][a + "_vs_" + b] = dict(
                mean=float(d.mean()),
                improved=int((d > 0).sum()),
                worse=int((d < 0).sum()),
                tied=int((d == 0).sum()),
                interval95=np.quantile(means[:, i], [0.025, 0.975]).tolist(),
            )
    return result


def train(data, reference=None):
    studies = np.asarray([s for s, _ in data[3]])
    full = fit(data, np.ones(len(studies), dtype=bool))
    for name, (rate, weights) in zip(reversed(CANDIDATES), _PARAMETERS, strict=True):
        if (name == "enhanced" and rate != full["retention"]) or not np.allclose(
            list(full["models"][name].values()), weights, rtol=0, atol=1e-7
        ):
            raise ValueError("Runtime coefficients differ from development fit")
    if reference is not None:
        full = replay_weights(full, reference, tolerance=1e-8)
    folds = {}
    results = {}
    held = {}
    for study in sorted(set(studies)):
        print("Leaving out", study, flush=True)
        test = studies == study
        folds[study] = fit(data, ~test)
        mask = test[data[2]]
        rows, _ = score(data, folds[study], mask)
        results[study] = describe(rows, mask.sum(), False)
        for name, values in rows.items():
            held.setdefault(name, []).append(values)
    report = describe({k: np.concatenate(v) for k, v in held.items()}, len(data[1]))
    report["studies"] = results
    report["in_sample"] = describe(score(data, full)[0], len(data[1]), False)["models"]
    return full, folds, report


def pooled(tasks, folds):
    rng = np.random.default_rng(SEED)
    draws = 10000
    k = len(tasks)
    multiplicity = rng.multinomial(k, np.full(k, 1 / k), size=draws)
    diffs = [differences(rows) for rows in tasks]
    estimate = np.mean([d.mean(axis=0) for d in diffs], axis=0)
    samples = np.zeros((draws, len(estimate)))
    for j, delta in enumerate(diffs):
        n = len(delta)
        for copies in range(1, k + 1):
            selected = multiplicity[:, j] == copies
            weights = rng.multinomial(n * copies, np.full(n, 1 / n), size=selected.sum())
            samples[selected] += weights @ delta / (n * k)
    # Resample centered jackknife pseudovalues to include variation across development studies
    loo = np.mean(folds, axis=0)
    m = len(loo)
    variation = (m - 1) * (loo.mean(axis=0) - loo)
    adjustment = rng.multinomial(m, np.full(m, 1 / m), size=draws) @ variation / m
    result = {}
    primary = 2 * (len(SIMPLE) + 1) + 1
    for i, (a, b) in enumerate(contrasts()):
        tail = 0.025 / primary if i < primary else 0.025

        def interval(x):
            return np.quantile(x, [tail, 1 - tail]).tolist()

        result[a + "_vs_" + b] = dict(
            mean=float(estimate[i]),
            level=1 - 2 * tail,
            interval=interval(samples[:, i] + adjustment[:, i]),
            fixed_fit=interval(samples[:, i]),
            fit_range=[float(loo[:, i].min()), float(loo[:, i].max())],
            datasets_improved=int(sum(d[:, i].mean() > 0 for d in diffs)),
        )
    models = {
        name: averages(np.stack([task[name].mean(axis=0) for task in tasks])) for name in tasks[0]
    }
    strongest = max(SIMPLE, key=lambda name: models[name]["accuracy"])
    gate = {}
    for candidate, shuffle in zip(CANDIDATES, ("shuffled", "shuffled_no_decay"), strict=True):
        checks = [result[candidate + "_vs_" + name] for name in (*SIMPLE, shuffle)]
        gate[candidate] = dict(
            minimum_gain=all(c["mean"] >= 0.01 for c in checks[:-1]),
            adjusted=all(c["interval"][0] > 0 for c in checks),
            replication=all(c["datasets_improved"] == k for c in checks),
            quality=all(
                models[candidate][metric] - models[ref][metric] <= 0.01
                for ref in (strongest, "immediate")
                for metric in ("log_loss", "ece")
            ),
        )
    decay = result["enhanced_vs_no_decay"]
    gate["enhanced"]["decay"] = decay["mean"] >= 0.002 and decay["interval"][0] > 0
    return dict(
        models=models, accuracy_gain=result, strongest_simple=strongest, scientific_gate=gate
    )


def check_overlap(sessions, seen):
    people = {}
    for study, person, trials in sessions:
        people.setdefault((study, person), []).extend((i, v) for i, v, _, _ in trials)
        yield study, person, trials
    for (study, _), records in people.items():
        if records and seen.setdefault(validate.identity(records), study) != study:
            raise ValueError("Identical choice and reward records across studies")


def evaluate(root, protocol, frozen):
    seen = {}
    list(check_overlap(development(root), seen))
    tasks, folds, reports = [], [], {}
    for study, source in protocol["sources"].items():
        print("Evaluating", study, flush=True)
        streams = transfer.sessions(root, study, source)
        data = design(check_overlap(streams, seen), transfer.READERS[study][1])
        rows, adaptation = score(data, frozen["fit"], windows=study == "reversal")
        reports[study] = describe(rows, len(data[1]))
        if adaptation:
            reports[study]["after_reversal"] = adaptation
        tasks.append(rows)
        folds.append(
            [differences(score(data, f)[0]).mean(axis=0) for f in frozen["folds"].values()]
        )
        del data
    return dict(studies=reports, pooled=pooled(tasks, folds))


def main():
    import scipy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("fit", "test"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--replay-fit", type=Path, help="Verify and reuse the published training fit"
    )
    args = parser.parse_args()
    if args.replay_fit and args.step != "fit":
        parser.error("--replay-fit applies to the development fit only")
    root = datasets.external(args.root.expanduser().resolve())
    folder = datasets.external(root / "output" / "learning")
    folder.mkdir(parents=True, exist_ok=True)
    path = datasets.external(folder / "freeze.json")
    spec = datasets.EVALUATION / "protocols/learning.json"
    protocol = json.loads(spec.read_text(encoding="utf8"))
    manifest = json.loads((datasets.EVALUATION / "provenance.json").read_text(encoding="utf8"))
    if protocol["seed"] != SEED or set(protocol["sources"]) != set(transfer.READERS):
        raise ValueError("Protocol mismatch")
    info = dict(
        protocol=protocol["version"],
        protocol_sha256=datasets.digest(spec),
        seed=SEED,
        source_sha256=validate.source_hashes(learning=True),
        dataset_sha256=datasets.dataset_hashes(manifest, ["choices"])
        | datasets.dataset_hashes(protocol["sources"], transfer.READERS),
        environment=dict(
            **validate.runtime_identity(),
            python=platform.python_version(),
            system=platform.platform(),
            machine=platform.machine(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            openblas_threads=os.getenv("OPENBLAS_NUM_THREADS"),
        ),
    )
    if args.step == "fit":
        reference = None
        if args.replay_fit:
            reference, expected = validate.archived_fit(args.replay_fit, info)
        full, folds, dev = train(design(development(root), 4), reference)
        if args.replay_fit and validate.identity(full) != expected:
            raise ValueError("Refitted choice parameters differ from the archive")
        frozen = dict(
            **info,
            fit=full,
            fit_sha256=validate.identity(full),
            folds=folds,
            folds_sha256=validate.identity(folds),
            development=dev,
        )
        frozen["freeze_sha256"] = validate.identity(frozen)
        result = frozen
    else:
        frozen = json.loads(path.read_text(encoding="utf8"))
        signature = frozen.pop("freeze_sha256")
        if (
            signature != validate.identity(frozen)
            or any(frozen[k] != v for k, v in info.items())
            or frozen["fit_sha256"] != validate.identity(frozen["fit"])
            or frozen["folds_sha256"] != validate.identity(frozen["folds"])
        ):
            raise ValueError("Source, protocol, environment or fit changed since freeze")
        transfer_report = evaluate(root, protocol, frozen)
        del frozen["folds"]
        result = dict(**frozen, freeze_sha256=signature, transfer=transfer_report)
        result["results_sha256"] = validate.identity(result)
        path = datasets.external(folder / "learning_results.json")
    path.write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(path)


if __name__ == "__main__":
    main()
