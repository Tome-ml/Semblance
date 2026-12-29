import csv
import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import groupby, pairwise
from operator import itemgetter
from statistics import fmean

from ..datasets import EVALUATION
from ..metrics import spread
from . import events


def records(path, fields, counts, channels=None, signals=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        control = ["[control]" + k for k in ("player_id", "game", "session_id", "genre")]
        if "[control]video_name" in header:
            control.append("[control]video_name")
        channels = channels or {}
        signals = signals or {}
        required = set(control + fields).union(*channels.values(), *signals.values())
        columns = Counter(header)
        if any(columns[k] != 1 for k in required):
            raise ValueError(f"Missing or ambiguous columns in {path.name}")
        index = {name: i for i, name in enumerate(header)}
        select = itemgetter(*(index[k] for k in control + fields))
        flags_by_genre = {
            genre: itemgetter(*(index[k] for k in keys)) for genre, keys in channels.items()
        }
        extra = {genre: [index[k] for k in names] for genre, names in signals.items()}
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
            game = events.GAMES.get(name)
            if not person or not session or not game or genre != events.TITLES[events.GENRES[game]]:
                raise ValueError("Invalid AGAIN identity or genre")
            if len(control) == 5 and values.pop(0) != f"{person}_{game}_{session}.webm":
                raise ValueError("Video identity does not match log")
            if flags_by_genre:
                flags = tuple(map(float, flags_by_genre[genre](row)))
                if not all(0 <= x < math.inf for x in flags):
                    raise ValueError("Invalid event channel")
                values.append(any(flags))
            if extra:
                sample = tuple(float(row[i]) for i in extra[genre])
                if not all(0 <= x < math.inf for x in sample):
                    raise ValueError("Invalid gameplay signal")
                values.append(sample)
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
        # The protocol assumes annotations lag gameplay by one second
        target = trace[bisect_right(times, (t + 1) * 1000) - 1][1]
        blocks[-1].append((t, x, visible, target, tuple(s[4] for s in log)))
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
    """Check the cleaned data against raw events without changing forecast inputs."""
    fields = ["[control]time_stamp", "[control]epoch", "[general]event_intensity"]
    clean, check = set(), Counter()
    previous = None
    for key, (t, epoch, intensity) in records(root / "clean_data.csv", fields, counts):
        t, epoch = float(t), float(epoch)
        if not math.isfinite(t) or not math.isfinite(epoch) or key not in gameplay:
            raise ValueError("Invalid cleaned time or unknown gameplay session")
        if key != previous:
            by_epoch = {s[3]: s for s in gameplay[key]}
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


def load(root, partition, smoke=False):
    raw = root / "raw_data"
    channels = json.loads((EVALUATION / "protocols/continuity.json").read_text(encoding="utf8"))[
        "again"
    ]["positive_channels"]
    counts = Counter()
    gameplay, annotations = defaultdict(list), defaultdict(list)
    offsets = {}
    fields = [
        "[control]time_stamp",
        "[control]epoch",
        "visible_bot_count",
    ]
    for key, (t, epoch, bots, active, sample) in records(
        raw / "raw_data.csv", fields, counts, channels, events.SIGNALS
    ):
        stamp, clock, bots = map(float, (t, epoch, bots))
        if not all(0 <= v < math.inf for v in (stamp, clock, bots)):
            raise ValueError("Invalid game measurement")
        seconds = round(stamp - offsets.setdefault(key, stamp), 5)
        gameplay[key].append((seconds, active, bots > 0, clock, sample))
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
        genres=dict(Counter(events.GENRES[k[1]] for k in sessions)),
    )
    split = partition("again", bins, smoke)
    if smoke:
        selected = set(split["train"] + split["test"])
        sessions = {k: v for k, v in sessions.items() if k[0] in selected}
    return sessions, inventory, split
