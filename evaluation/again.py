import csv
import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import groupby, pairwise
from operator import itemgetter
from pathlib import Path
from statistics import fmean, median

from semblance import Character, Emotion, Experience
from semblance.emotion import EmotionalState

GAMES = {
    "TinyCars": "tiny",
    "Solid": "solid",
    "ApexSpeed": "apex",
    "Heist!": "fps",
    "Shootout": "gallery",
    "TopDown": "topdown",
    "Run'N'Gun": "gun",
    "Pirates!": "platform",
    "Endless": "endless",
}
GENRES = {
    game: genre
    for genre, games in {
        "racing": ("tiny", "solid", "apex"),
        "shooter": ("fps", "gallery", "topdown"),
        "platform": ("gun", "platform", "endless"),
    }.items()
    for game in games
}
TITLES = {"platform": "Platformer", "shooter": "Shooter", "racing": "Racing"}


def records(path, fields, counts, channels=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        control = ["[control]" + k for k in ("player_id", "game", "session_id", "genre")]
        if "[control]video_name" in header:
            control.append("[control]video_name")
        channels = channels or {}
        required = set(control + fields).union(*channels.values())
        columns = Counter(header)
        if any(columns[k] != 1 for k in required):
            raise ValueError(f"Missing or ambiguous columns in {path.name}")
        index = {name: i for i, name in enumerate(header)}
        select = itemgetter(*(index[k] for k in control + fields))
        events = {genre: itemgetter(*(index[k] for k in keys)) for genre, keys in channels.items()}
        previous = None
        row_count, duplicates = path.stem + "_rows", path.stem + "_duplicates"
        for row in reader:
            counts[row_count] += 1
            if len(row) != len(header):
                raise ValueError(f"Malformed row in {path.name}")
            if row == previous:
                counts[duplicates] += 1
                continue
            previous = row
            person, name, session, genre, *values = select(row)
            game = GAMES.get(name)
            if not person or not session or not game or genre != TITLES[GENRES[game]]:
                raise ValueError("Invalid AGAIN identity or genre")
            if len(control) == 5 and values.pop(0) != f"{person}_{game}_{session}.webm":
                raise ValueError("Video identity does not match log")
            if events:
                flags = tuple(map(float, events[genre](row)))
                if not all(0 <= x < math.inf for x in flags):
                    raise ValueError("Invalid event channel")
                values.append(any(flags))
            yield (person, game, session), values


def align(samples, trace, counts):
    if len(samples) < 2 or len(trace) < 2:
        counts["incomplete"] += 1
        return []
    # The final adjustment can share a timestamp with the reset
    if trace[-1][0] == trace[-2][0] and trace[-1][1] == 0 and trace[-1][2] > trace[-2][2]:
        trace = trace[:-2] + trace[-1:]
        counts["terminal_ties"] += 1
    if any(b[0] <= a[0] for seq in (samples, trace) for a, b in pairwise(seq)):
        counts["ambiguous_times"] += 1
        return []
    if trace[0][:2] != (0, 0) or trace[-1][1] != 0:
        counts["invalid_start" if trace[0][:2] != (0, 0) else "missing_reset"] += 1
        return []
    end = samples[-1][0]
    if not 0 <= trace[-1][0] / 1000 - end <= 6:
        counts["clock_mismatch"] += 1
        return []
    times = [t for t, _, _ in trace]
    blocks = []
    block_sizes = []
    last = 0
    for window, batch in groupby(samples, lambda s: math.ceil(s[0] / 3)):
        t = 3 * window
        if not t or t > end or (t + 1) * 1000 >= times[-1]:
            continue
        log = list(batch)
        if not blocks or last + 1 != window:
            blocks.append([])
            block_sizes.append(0)
        block_sizes[-1] += len(log)
        counts["empty_windows"] += window - last - 1
        last = window
        x = fmean(s[1] for s in log)
        visible = any(s[2] for s in log)
        activity = fmean(s[3] for s in log)
        # The protocol assumes annotations lag gameplay by one second
        target = trace[bisect_right(times, (t + 1) * 1000) - 1][1]
        blocks[-1].append((t, x, visible, target, activity))
    kept = [b for b in blocks if len(b) >= 3]
    short = sum(n for n, b in zip(block_sizes, blocks, strict=True) if len(b) < 3)
    total = sum(block_sizes)
    counts.update(
        short_block_windows=sum(len(b) for b in blocks if len(b) < 3),
        aligned_game_rows=total - short,
        short_block_rows=short,
        boundary_rows=len(samples) - total,
    )
    return kept


def check_clean(root, gameplay, counts, test_ids):
    """Forecasts use raw events even when cleaned data disagree"""
    fields = ["[control]time_stamp", "[control]epoch", "[general]event_intensity"]
    clean, check = set(), Counter()
    previous = None
    for key, (t, epoch, intensity) in records(root / "clean_data.csv", fields, counts):
        t, epoch = float(t), float(epoch)
        if not math.isfinite(t) or not math.isfinite(epoch) or key not in gameplay:
            raise ValueError("Invalid cleaned time or unknown gameplay session")
        if key != previous:
            by_epoch = {s[4]: s for s in gameplay[key]}
            if len(by_epoch) != len(gameplay[key]) or key in clean:
                raise ValueError("Ambiguous gameplay epoch or interleaved clean sessions")
            epochs = set()
            previous = key
            clean.add(key)
        check["repeated_epochs"] += epoch in epochs
        epochs.add(epoch)
        value = float(intensity)
        if not 0 <= value <= 1:
            raise ValueError("Invalid cleaned event range")
        raw = by_epoch.get(epoch)
        if raw is None:
            check["unmatched_epoch"] += 1
            continue
        arm = "test" if key[0] in test_ids else "train"
        check[arm + "_matches"] += 1
        check[arm + "_disagreements"] += raw[1] != (value > 0)
        check["timestamp_disagreements"] += abs(raw[0] - t) > 1e-5
        check["clean_positive"] += value > 0
    outliers = {k for k, _ in records(root / "outliers.csv", [], counts)}
    if clean & outliers or clean | outliers != set(gameplay):
        raise ValueError("Clean and outlier inventories do not partition the raw sessions")
    return dict(
        clean_sessions=len(clean),
        clean_people=len({k[0] for k in clean}),
        outlier_sessions=len(outliers),
        outlier_people=len({k[0] for k in outliers}),
        **check,
    )


def spread(values):
    return dict(min=min(values), median=median(values), max=max(values))


def load(root, partition, smoke=False):
    raw = root / "raw_data"
    channels = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf8"))[
        "again_amendment"
    ]["positive_channels"]
    counts = Counter()
    gameplay, annotations = defaultdict(list), defaultdict(list)
    offsets = {}
    fields = [
        "[control]time_stamp",
        "[control]epoch",
        "visible_bot_count",
        "[string]key_press_count",
    ]
    for key, (t, epoch, bots, presses, active) in records(
        raw / "raw_data.csv", fields, counts, channels
    ):
        stamp, clock, bots, presses = map(float, (t, epoch, bots, presses))
        if not all(0 <= v < math.inf for v in (stamp, clock, bots, presses)):
            raise ValueError("Invalid game measurement")
        seconds = round(stamp - offsets.setdefault(key, stamp), 5)
        gameplay[key].append((seconds, active, bots > 0, presses > 0, clock))
    fields = ["[control]time_stamp", "arousal_value", "[control]epoch", "validity"]
    restarts = set()
    for key, (t, y, epoch, valid) in records(raw / "raw_annotation.csv", fields, counts):
        if valid == "0":
            counts["restart_rows"] += 1
            restarts.add(key)
            continue
        t, y, epoch = int(t), float(y), float(epoch)
        if valid != "1" or t < 0 or not math.isfinite(y) or not math.isfinite(epoch):
            raise ValueError("Invalid annotation")
        annotations[key].append((t, y, epoch))
    with (raw / "biographical_data.csv").open(encoding="utf-8-sig", newline="") as f:
        ids = Counter(row["ParticipantID"] for row in csv.DictReader(f))
    if (
        set(ids) != {k[0] for k in gameplay}
        or ids.total() != len(ids)
        or gameplay.keys() != annotations.keys()
    ):
        raise ValueError("Participant or session roster mismatch")
    audit_split = partition("again", ids)
    cleaned = check_clean(root / "clean_data", gameplay, counts, set(audit_split["test"]))
    sessions = {
        k: blocks
        for k in sorted(gameplay)
        if (blocks := align(gameplay[k], annotations[k], counts))
    }
    if not sessions:
        raise ValueError(f"No aligned sessions: {counts}")
    steps = [round(b[0] - a[0], 5) for game in gameplay.values() for a, b in pairwise(game)]
    changes = [b[0] - a[0] for trace in annotations.values() for a, b in pairwise(trace)]
    bins = Counter()
    for k, blocks in sessions.items():
        bins[k[0]] += sum(map(len, blocks))
    excluded = gameplay.keys() - sessions.keys()
    inventory = dict(
        counts,
        raw_people=len(ids),
        raw_sessions=len(gameplay),
        cleaned=cleaned,
        restart_sessions=len(restarts),
        missing_consumed_fields=0,
        raw_active=sum(s[1] for v in gameplay.values() for s in v),
        raw_visible=sum(s[2] for v in gameplay.values() for s in v),
        source_games=dict(Counter(k[1] for k in gameplay)),
        gameplay_offset_s=spread(list(offsets.values())),
        gameplay_step_s=spread(steps),
        gameplay_span_s=spread([r[-1][0] for r in gameplay.values()]),
        annotation_step_ms=spread(changes),
        overhang_s=spread(
            [round(annotations[k][-1][0] / 1000 - v[-1][0], 5) for k, v in gameplay.items()]
        ),
        excluded_sessions=len(excluded),
        excluded_game_rows=sum(len(gameplay[k]) for k in excluded),
        excluded_final_rows=sum(len(annotations[k]) for k in excluded),
        usable_sessions=len(sessions),
        usable_bins=bins.total(),
        bins_per_person=spread(list(bins.values())),
        eligible_people=len(bins),
        games=dict(Counter(k[1] for k in sessions)),
        genres=dict(Counter(GENRES[k[1]] for k in sessions)),
    )
    return sessions, inventory, partition("again", bins, smoke)


def forecasts(block, slope=1.0, *, rise=False, headroom=False, isolate=False):
    def impulse(character, event):
        if not headroom:
            return event
        room = 1 - character.emotion_at(event.time_seconds).arousal
        return replace(event, arousal_delta=event.arousal_delta * room)

    # Two slots preserve recall for both visibility states
    simple, appraisal, memory, pooled = (Character("participant", memory_limit=2) for _ in range(4))
    probe = EmotionalState(memory.personality)
    neutral = Emotion()
    previous = smooth = activity = None
    seen = set()
    cumulative = last = 0.0
    for t, x, visible, target, *_ in block:
        delta = (max(0.0, x - last) if rise else x) * slope
        last = x
        event = Experience(t, str(visible), 0.0, delta)
        isolated = 0.0

        # Steady cues still count toward familiarity
        if x:
            simple.observe(impulse(simple, event))
            appraisal.respond(impulse(appraisal, event), recall=False)
            cue = impulse(memory, event)
            decision = memory.respond(cue)
            pooled.respond(impulse(pooled, Experience(t, "all", 0.0, delta)))
            if isolate:
                isolated = probe.respond(cue, neutral, decision.appraisal, None).arousal
        cumulative += x
        activity = x if activity is None else (x + activity) / 2
        scores = dict(
            A=probe.respond(event, neutral, None, None).arousal,
            B=simple.emotion_at(t).arousal,
            C=appraisal.emotion_at(t).arousal,
            D=memory.emotion_at(t).arousal,
            pooled=pooled.emotion_at(t).arousal,
            event_ewma=activity,
            elapsed=t,
            cumulative=cumulative,
            previous=previous,
            rating_ewma=smooth,
        )
        if isolate:
            scores["isolated"] = isolated
        yield scores, bool(x and visible in seen), target
        if x:
            seen.add(visible)
        previous = target
        smooth = target if smooth is None else (target + smooth) / 2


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


def directions(values):
    return [(b > a) - (b < a) for a, b in pairwise(values)]


def correlation(a, b):
    denom = math.sqrt(sum(v * v for v in a) * sum(v * v for v in b))
    return sum(i * j for i, j in zip(a, b)) / denom if denom else 0.0


def score(block, predictions, coverage, mapping=None):
    scores, repeated, y = zip(*predictions)
    changes = directions(y)
    ties = changes.count(0)
    metrics = dict(target_ties=ties / len(changes), flat_target=float(ties == len(changes)))
    targets = ranks(y), ranks(y[1:])
    reduced = [False] + [b[1] < a[1] for a, b in pairwise(block)]
    coverage.update(
        blocks=1,
        bins=len(y),
        changes=len(changes),
        target_ties=ties,
        flat_target_blocks=int(metrics["flat_target"]),
        repeated=sum(repeated),
        reduced=sum(reduced),
        privileged_changes=len(y) - 2,
    )
    trends = {}
    for name in scores[0]:
        x = [row[name] for row in scores]
        start = int(x[0] is None)
        metrics[name] = correlation(ranks(x[start:]), targets[start])
        if name in ("A", "B", "C", "D", "pooled"):
            coverage[name + "_ceiling"] += x.count(1.0)
            coverage[name + "_floor"] += x.count(0.0)
            coverage[name + "_flat_blocks"] += int(min(x) == max(x))
        trends[name] = directions(x[start:])
        matches = [dx == dy for dx, dy in zip(trends[name], changes[start:], strict=True)]
        metrics[name + "_direction"] = fmean(matches)
        for group, mask in (("repeated", repeated), ("reduced", reduced)):
            selected = [m for m, keep in zip(matches, mask[start + 1 :]) if keep]
            if selected:
                metrics[name + "_" + group] = fmean(selected)
    for a, b in (("B", "A"), ("C", "B"), ("D", "C"), ("D", "pooled")):
        coverage[f"{a}-{b}_direction_disagreements"] += sum(
            i != j for i, j in zip(trends[a], trends[b], strict=True)
        )
    if any(repeated):
        metrics["D_minus_C_repeated"] = metrics["D"] - metrics["C"]
    if len({r[2] for r in block if r[1]}) == 2:
        metrics["D_minus_pooled_both"] = metrics["D"] - metrics["pooled"]
    if mapping:
        metrics.update(sign_errors(block, changes, trends["D"], mapping))
    return metrics


def average(records):
    values = defaultdict(list)
    for record in records:
        for k, v in record.items():
            values[k].append(v)
    return {k: fmean(v) for k, v in values.items()}


def fit(sessions):
    import numpy as np

    # Each participant carries equal weight regardless of session length
    design = defaultdict(list)
    for (person, _, _), blocks in sessions.items():
        for block in blocks:
            lag = None
            changes = directions(row[3] for row in block)
            for row, change in zip(block[1:], changes, strict=True):
                design[person].append((row[1], int(row[2]), change, lag))
                lag = change
    if not design:
        return None
    data = []
    for rows in design.values():
        lag_count = sum(row[-1] is not None for row in rows)
        data.extend((*r, 1 / len(rows), 1 / lag_count) for r in rows)
    x, bot, y, lag, w, lag_w = np.array(data, float).T
    if not x.any():
        return None
    slope = (w * x @ y) / (w * x @ x)
    current = np.column_stack([np.ones(len(x)), x, bot])
    use = np.isfinite(lag)
    ar = np.column_stack([np.ones(use.sum()), lag[use]])

    def solve(features, target, weights):
        root = np.sqrt(weights)
        return np.linalg.lstsq(features * root[:, None], target * root, rcond=None)[0].tolist()

    return dict(slope=float(slope), context=solve(current, y, w), ar=solve(ar, y[use], lag_w[use]))


def sign_errors(block, changes, predicted, mapping):
    b, event, bot = mapping["context"]
    intercept, coef = mapping["ar"]
    errors = []
    for i, (lag, target) in enumerate(pairwise(changes), 2):
        context = b + event * block[i][1] + bot * block[i][2]
        ar = intercept + coef * lag
        errors.append(
            dict(
                context_mae=abs(target - context),
                ar_mae=abs(target - ar),
                constant_mae=abs(target),
                D_direction_mae=abs(target - predicted[i - 1]),
            )
        )
    return average(errors)


def evaluate(sessions, trace=None, mapping=None):
    results, coverage = {}, Counter()
    slope = mapping["slope"] if mapping else 1.0
    for key, blocks in sessions.items():
        reports = []
        for block in blocks:
            predictions = list(forecasts(block, slope))
            report = score(block, predictions, coverage, mapping)
            if trace:
                trace(key, block, predictions, report)
            reports.append(report)
        results[key] = average(reports)
    return results, coverage


def people(results):
    by_person = defaultdict(list)
    for key, report in results.items():
        by_person[key[0]].append(report)
    return {p: average(rows) for p, rows in by_person.items()}


def differences(fixed, contrast):
    output = {}
    for name, first, second in (
        ("B-A", "B", "A"),
        ("C-B", "C", "B"),
        ("D-C", "D_minus_C_repeated", None),
        ("D-pooled", "D_minus_pooled_both", None),
        ("D-ewma", "D", "event_ewma"),
        ("D-time", "D", "elapsed"),
        ("D-cumulative", "D", "cumulative"),
    ):
        output[name] = contrast(
            [p[first] - (p[second] if second else 0.0) for p in fixed.values() if first in p],
            primary=name in ("B-A", "C-B", "D-C"),
        )
    return output


def coverage(sessions):
    counts = Counter(people=len({k[0] for k in sessions}), sessions=len(sessions))
    intensities = []
    for blocks in sessions.values():
        repeated = both = False
        for block in blocks:
            active = [r[2] for r in block if r[1]]
            distinct = len(set(active))
            repeated |= len(active) > distinct
            both |= distinct == 2
            counts["visible_active"] += sum(active)
            counts["active"] += len(active)
            counts["visible"] += sum(r[2] for r in block)
            intensities.extend(r[1] for r in block)
        counts["sessions_repeated"] += repeated
        counts["sessions_both"] += both
    return dict(
        counts,
        bins=len(intensities),
        event_fraction=spread(intensities),
        mean_event_fraction=fmean(intensities),
        full_event_bins=intensities.count(1.0),
    )


def transfer(train, test, original, contrast):
    mapping = fit(train)
    if mapping is None:
        return {"status": "UNTESTED", "reason": "No training events"}
    remapped, counts = evaluate(test, mapping=mapping)
    scores = people(remapped)
    summary = average(scores.values())
    return dict(
        slope=mapping["slope"],
        D=summary["D"],
        event_ewma=summary["event_ewma"],
        D_ceiling=counts["D_ceiling"],
        D_floor=counts["D_floor"],
        D_gain=contrast([p["D"] - original[k]["D"] for k, p in scores.items()]),
        sign_regressions={k: mapping[k] for k in ("context", "ar")},
        sign_mae={k: v for k, v in summary.items() if k.endswith("_mae")},
        ranks={m: summary[m] for m in ("A", "B", "C", "pooled")},
    )


def run(sessions, trace, contrast):
    train, test = sessions["train"], sessions["test"]
    results, counts = evaluate(test, trace)
    fixed = people(results)
    output = dict(
        partition={arm: coverage(rows) for arm, rows in sessions.items()},
        test_counts=counts,
        fixed=average(fixed.values()),
        rank_differences=differences(fixed, contrast),
        participant_D=spread([p["D"] for p in fixed.values()]),
        domains={},
        exploratory={},
    )
    keys = {
        k: [[(t, activity, bot, y) for t, x, bot, y, activity in b] for b in blocks]
        for arm in sessions.values()
        for k, blocks in arm.items()
    }
    key_results, _ = evaluate({k: keys[k] for k in test})
    for level, group in (("all", lambda g: "all"), ("game", str), ("genre", GENRES.get)):
        for label in sorted({group(k[1]) for k in test}):
            development = {k: v for k, v in train.items() if level == "all" or group(k[1]) != label}
            held = {k: v for k, v in test.items() if group(k[1]) == label}
            original = people({k: results[k] for k in held})
            domain = f"{level}/{label}"
            if level != "all":
                scores = average(original.values())
                output["domains"][domain] = dict(
                    people=len(original),
                    sessions=len(held),
                    both_people=sum("D_minus_pooled_both" in v for v in original.values()),
                    both_sessions=sum("D_minus_pooled_both" in results[k] for k in held),
                    ranks={
                        m: scores[m]
                        for m in (
                            "A",
                            "B",
                            "C",
                            "D",
                            "pooled",
                            "event_ewma",
                            "elapsed",
                            "cumulative",
                        )
                    },
                    repeated=scores.get("D_minus_C_repeated"),
                    both=scores.get("D_minus_pooled_both"),
                )
            input_only = people({k: key_results[k] for k in held})
            output["exploratory"][domain] = dict(
                training_people=len({k[0] for k in development}),
                test_people=len(original),
                events=transfer(development, held, original, contrast),
                keypress=transfer(
                    {k: keys[k] for k in development},
                    {k: keys[k] for k in held},
                    input_only,
                    contrast,
                ),
            )
    return output


def trajectories(block, slope):
    paths = defaultdict(list)
    for mapping in ("raw", "scaled", "rise"):
        for rule in ("add", "headroom"):
            original = mapping == "raw" and rule == "add"
            stream = forecasts(
                block,
                slope if mapping == "scaled" else 1.0,
                rise=mapping == "rise",
                headroom=rule == "headroom",
                isolate=original,
            )
            for scores, _, _ in stream:
                for arm in ("B", "C", "D", "pooled"):
                    paths[f"{mapping}/{rule}/{arm}"].append(scores[arm])
                if rule == "add":
                    paths[f"{mapping}/A"].append(scores["A"])
                if original:
                    for name in ("isolated", "elapsed", "cumulative", "event_ewma"):
                        paths[name].append(scores[name])

    demand = Character("participant")
    left = block[0][0] - 3
    demand.advance(left)
    level = 0.0
    for t, x, *_ in block:
        demand.advance(t, demand=x)
        paths["sustained"].append(demand.emotion_at(t).arousal)
        retain = 0.5 ** ((t - left) / demand.personality.recovery_half_life_seconds)
        level = retain * level + (1 - retain) * x
        paths["matched_ewma"].append(level)
        left = t
    return dict(paths)


def residual(values, clock):
    # Centered ranks need no intercept
    slope = sum(v * t for v, t in zip(values, clock)) / sum(t * t for t in clock)
    return [v - slope * t for v, t in zip(values, clock)]


def saturation(test, slope, contrast, trace):
    counts = defaultdict(Counter)
    runs, first_hits, results = [], [], {}
    for key, blocks in test.items():
        reports = []
        for block in blocks:
            paths = trajectories(block, slope)
            trace(key, block, paths)
            predicted = paths["raw/add/D"]
            if 1.0 in predicted:
                first_hits.append(predicted.index(1.0) + 1)
                runs.extend(
                    sum(1 for _ in group) for value, group in groupby(predicted) if value == 1.0
                )
            y = [row[3] for row in block]
            changes = directions(y)
            clock = ranks(paths["elapsed"])
            target = ranks(y)
            adjusted = residual(target, clock)
            metrics = {"no_change_direction": changes.count(0) / len(changes)}
            for name, values in paths.items():
                ranked = ranks(values)
                trend = directions(values)
                metrics[name] = correlation(ranked, target)
                metrics[name + "_direction"] = fmean(
                    a == b for a, b in zip(changes, trend, strict=True)
                )
                if name != "elapsed":
                    detrended = residual(ranked, clock)
                    metrics[name + "_partial"] = correlation(detrended, adjusted)
                    counts[name]["degenerate_partial_blocks"] += not (
                        any(detrended) and any(adjusted)
                    )
                counts[name]["ties"] += trend.count(0)
                if name not in ("elapsed", "cumulative"):
                    counts[name]["ceiling"] += values.count(1.0)
                    counts[name]["at_least_095"] += sum(v >= 0.95 for v in values)
            reports.append(metrics)
        results[key] = average(reports)

    paired = people(results)
    mean = average(paired.values())
    summary = {
        name: dict(
            rank=mean[name],
            direction=mean[name + "_direction"],
            time_adjusted=mean.get(name + "_partial"),
            **count,
        )
        for name, count in counts.items()
    }
    base, rise, room, both = "raw/add/D", "rise/add/D", "raw/headroom/D", "rise/headroom/D"
    planned = dict(
        rise=contrast([p[rise] - p[base] for p in paired.values()], primary=True),
        headroom=contrast([p[room] - p[base] for p in paired.values()], primary=True),
        interaction=contrast(
            [(p[both] - p[rise]) - (p[room] - p[base]) for p in paired.values()], primary=True
        ),
    )
    comparisons = {}
    candidates = (
        base,
        room,
        rise,
        both,
        "scaled/add/D",
        "scaled/headroom/D",
        "sustained",
        "matched_ewma",
    )
    for name in candidates:
        for ref in (base, "cumulative"):
            if name != ref and not (ref == base and name in (rise, room)):
                comparisons[f"{name} minus {ref}"] = contrast(
                    [p[name] - p[ref] for p in paired.values()]
                )
    domains = {}
    for level, group in (("game", str), ("genre", GENRES.get)):
        for label in sorted({group(k[1]) for k in results}):
            subset = people({k: row for k, row in results.items() if group(k[1]) == label})
            scores = average(subset.values())
            domains[f"{level}/{label}"] = dict(
                people=len(subset),
                ranks={k: scores[k] for k in (*candidates, "cumulative", "event_ewma")},
            )
    hits = counts[base]["ceiling"]
    alone = counts["isolated"]["ceiling"]
    return dict(
        slope=slope,
        bins=sum(len(b) for blocks in test.values() for b in blocks),
        blocks=sum(map(len, test.values())),
        people=len(paired),
        continued_ceiling=hits - len(runs),
        impulse_sufficient=alone,
        carry_required=hits - alone,
        blocks_hitting_ceiling=len(first_hits),
        first_hit_bin=spread(first_hits) if first_hits else None,
        runs=len(runs),
        run_bins=spread(runs) if runs else None,
        no_change_direction=mean["no_change_direction"],
        scores=summary,
        planned=planned,
        comparisons=comparisons,
        domains=domains,
    )
