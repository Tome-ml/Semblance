"""Run from this checkout with Semblance and NumPy installed"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from statistics import fmean, median
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from semblance import Character, Experience, Personality

EVALUATION = Path(__file__).resolve().parent
ROOT = EVALUATION.parent
PROTOCOL = "e726c16cf32ee4e49645020ddbb3ed9d7276a2a9d7804cdc0a5de7bb6707351a"
SURVEYS = ("sicorello", "grommisch", "rowland")
STUDIES = ("again", "choices", *SURVEYS)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def external(path):
    if path.resolve().is_relative_to(ROOT):
        raise ValueError("Choose storage outside the repository")
    return path


def drive_request(folder, name):
    token = os.environ.get("GOOGLE_DRIVE_ACCESS_TOKEN")
    if not folder or not token:
        raise FileNotFoundError(
            f"Missing data/again/{name}. Supply cached CSVs or --again-folder ID "
            "and GOOGLE_DRIVE_ACCESS_TOKEN"
        )
    base = "https://www.googleapis.com/drive/v3/files"

    def authorized(url):
        request = Request(url)
        request.add_unredirected_header("Authorization", "Bearer " + token)
        return request

    for part in Path(name).parts:
        if not folder.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Expected a Google Drive folder ID")
        query = urlencode(
            {
                "q": f"'{folder}' in parents and name = '{part}' and trashed = false",
                "fields": "nextPageToken,files(id)",
            }
        )
        with urlopen(authorized(base + "?" + query), timeout=30) as response:
            entries = json.load(response)
        if entries.get("nextPageToken") or len(entries["files"]) != 1:
            raise ValueError(f"Missing or ambiguous Drive entry: {part}")
        folder = entries["files"][0]["id"]
    return authorized(f"{base}/{folder}?alt=media")


def download(request, path, item):
    part = external(path.with_suffix(path.suffix + ".part"))
    offset = part.stat().st_size if part.exists() else 0
    if offset < item["bytes"]:
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        with urlopen(request, timeout=90) as response:
            if response.status == 200:
                offset = 0
            elif response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                f"bytes {offset}-"
            ):
                raise ValueError("Unexpected download range")
            with part.open("ab" if offset else "wb") as f:
                while chunk := response.read(1 << 20):
                    f.write(chunk)
                    if f.tell() > item["bytes"]:
                        break
    size = part.stat().st_size
    if size < item["bytes"]:
        raise OSError(f"Incomplete download of {path.name}. Rerun to resume")
    if size != item["bytes"] or digest(part) != item["sha256"]:
        part.unlink()
        raise ValueError(f"Source differs from manifest: {path.name}")
    part.replace(path)


def acquire(root, study, source, again_folder=None):
    folder = root / "data" / ("again" if study == "again" else "")
    for item in source["files"]:
        path = external(folder / item["name"])
        if not path.exists():
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            request = (
                drive_request(again_folder, item["name"])
                if study == "again"
                else Request(item["url"])
            )
            download(request, path, item)
        else:
            info = path.stat()
            if info.st_size != item["bytes"] or digest(path) != item["sha256"]:
                raise ValueError(f"Cache differs from manifest: {path}")
    return folder


def token(study, person):
    return hashlib.sha256(f"continuity-1/{study}/{person}".encode()).hexdigest()


def partition(study, people, smoke=False):
    arms = {"train": [], "test": []}
    for key, person in sorted((token(study, p), p) for p in set(people)):
        arms["train" if int(key[:16], 16) % 3 else "test"].append(person)
    if not all(arms.values()):
        raise ValueError("Need independent training and evaluation participants")
    return {arm: ids[:3] for arm, ids in arms.items()} if smoke else arms


def contrast(deltas, primary=False):
    import numpy as np

    if not deltas:
        return {"status": "UNTESTED", "people": 0}
    x = np.array(deltas, float)
    result = dict(
        people=len(x),
        mean=float(x.mean()),
        median=float(np.median(x)),
        worst=float(x.min()),
        improved=int(sum(x > 0)),
        worse=int(sum(x < 0)),
        tied=int(sum(x == 0)),
    )
    if len(x) >= 10:
        tail = 0.025 / (3 if primary else 1)
        means = np.random.default_rng(41703).choice(x, (10000, len(x))).mean(axis=1)
        result.update(level=1 - 2 * tail, interval=np.quantile(means, [tail, 1 - tail]).tolist())
    return result


def distribution(values):
    return (
        dict(min=min(values), median=median(values), max=max(values), mean=fmean(values))
        if values
        else None
    )


@dataclass(frozen=True)
class Report:
    day: int
    position: int
    value: float | None
    covariates: tuple = ()
    start: int | None = None
    end: int | None = None


def seconds(t):
    return t.hour * 3600 + t.minute * 60 + t.second


def read_esm(study, path):
    groups = defaultdict(list)
    arms = {}
    missing = Counter()
    seen = set()

    def number(field, low=0, high=100):
        text = row[field]
        if text in {"", ".", "NA"}:
            missing[field] += 1
            return None
        value = float(text)
        if not low <= value <= high:
            raise ValueError(f"{field} outside documented scale")
        return value

    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t" if study == "grommisch" else ",")
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Missing or ambiguous ESM header")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("Incomplete or overlong ESM report")
            if study == "sicorello":
                p = row["PARTICIPANT_ID"]
                start, end = (
                    datetime.fromisoformat(row[name]) for name in ("STARTED_TS", "COMPLETED_TS")
                )
                if row["EXPORT_TZ"] != "Europe/Berlin" or end < start or start.date() != end.date():
                    raise ValueError("Ambiguous questionnaire timing")
                report = Report(
                    start.toordinal(),
                    seconds(start),
                    number("AFFECT_ESM_Y", 1, 10),
                    (number("NE.EVENT", 1, 7), number("S.DERS_Total_EMAmean", 1, 5)),
                    seconds(start),
                    seconds(end),
                )
            elif study == "grommisch":
                p = row["SEMA_ID"]
                report = Report(
                    int(row["DayNr"]),
                    int(row["RowNr"]),
                    number("HAP"),
                    (number("STR"), number("REAP")),
                )
            else:
                p = row["subjno"]
                arm = row["group"]
                report = Report(int(row["dayno"]), int(row["beep"]), number("emo1_m"))
                if (
                    arms.setdefault(p, arm) != arm
                    or arm not in ("1", "2")
                    or not 1 <= report.position <= 6
                ):
                    raise ValueError("Invalid condition or prompt")
            key = (p, None if study == "grommisch" else report.day, report.position)
            if not p or p in {"NA", "."} or report.day < 1 or key in seen:
                raise ValueError("Missing ID, invalid day or duplicate occasion")
            seen.add(key)
            groups[p].append(report)
    days, spans, intervals, gaps, starts = [], [], [], [], []
    for reports in groups.values():
        reports.sort(key=lambda r: (r.day, r.position))
        days.append(len({r.day for r in reports}))
        spans.append(reports[-1].day - reports[0].day + 1)
        for a, b in pairwise(reports):
            if a.day != b.day:
                continue
            if b.start is None:
                gaps.append(b.position - a.position)
            else:
                if b.start <= a.end:
                    raise ValueError("Nonpositive time between reports")
                intervals.append(b.start - a.end)
                starts.append(b.start - a.start)
    return groups, dict(
        people=len(groups),
        rows=len(seen),
        missing=dict(missing),
        duplicates=0,
        invalid=0,
        rows_per_person=distribution(list(map(len, groups.values()))),
        participant_days=sum(days),
        recorded_days=distribution(days),
        span_days=distribution(spans),
        within_day_elapsed_seconds=distribution(intervals),
        start_intervals_seconds=distribution(starts),
        ordinal_gaps=dict(Counter(gaps)),
        observed_targets=sum(r.value is not None for rows in groups.values() for r in rows),
        conditions=dict(Counter(arms.values())),
    )


@dataclass(frozen=True)
class History:
    index: int
    day: int
    clock: float
    n: int
    mean: float
    last: float
    ewma: float
    seconds: int | None
    deviations: tuple


def sequential(reports, study, exclusions):
    n = total = order = 0
    smooth = previous = None
    sums = [0.0] * len(reports[0].covariates)
    counts = [0] * len(sums)
    for i, r in enumerate(reports):
        new_day = previous is None or r.day != previous.day
        order = 1 if new_day else order + 1
        if r.value is None:
            exclusions["missing_target"] += 1
        elif previous is None:
            exclusions["first"] += 1
        elif new_day:
            exclusions["day_boundary"] += 1
        elif previous.value is None:
            exclusions["missing_lag"] += 1
        elif r.start is None and previous.position + 1 != r.position:
            exclusions["counter_gap"] += 1
        elif n < 2:
            exclusions["short_prefix"] += 1
        else:
            clock = order if study == "grommisch" else r.position
            gap = None
            if r.start is not None:
                clock = r.start / 3600
                gap = r.start - previous.end
            z = tuple(
                None if v is None else v - s / count
                for v, s, count in zip(previous.covariates, sums, counts, strict=True)
            )
            day = r.day - reports[0].day if study == "sicorello" else r.day
            yield History(i, day, clock, n, total / n, previous.value, smooth, gap, z)
        # Keep the current response out of its own forecast
        if r.value is not None:
            total += r.value
            n += 1
            smooth = r.value if smooth is None else (smooth + r.value) / 2
        for j, v in enumerate(r.covariates):
            if v is not None:
                sums[j] += v
                counts[j] += 1
        previous = r


def retained(h, traits):
    displacement = h.last - h.mean
    actor = Character("report", traits)
    actor.observe(Experience(0.0, "observed", 0.0, abs(displacement) / 9))
    amount = actor.emotion_at(h.seconds).arousal
    return h.mean + math.copysign(9 * amount, displacement)


def replay_weights(fitted, reference, *, tolerance=1e-12):
    """Use a published fit only after reproducing it from the training data."""
    if reference is None:
        return fitted
    if isinstance(fitted, dict):
        if not isinstance(reference, dict) or list(fitted) != list(reference):
            raise ValueError("Different fitted features or order")
        for key, value in fitted.items():
            if reference[key] is None:
                raise ValueError("Missing archived weight")
            replay_weights(value, reference[key], tolerance=tolerance)
    else:
        import numpy as np

        if (
            np.shape(fitted) != np.shape(reference)
            or np.asarray(reference).dtype.kind not in "iuf"
            or not np.allclose(fitted, reference, rtol=0, atol=tolerance)
        ):
            raise ValueError("Development refit differs from archived weights")
    return reference


def fit_ols(train, column, bounds, reference=None):
    import numpy as np

    def features(h):
        row = [1.0, h.day, h.clock]
        if column != "schedule":
            row.append(h.mean)
        if column not in ("schedule", "level"):
            row.append(h.last - h.mean)
        if isinstance(column, int):
            value = h.deviations[column]
            if value is None:
                return None
            row.append(value)
        return row

    design, target = [], []
    for pairs in train.values():
        complete = [(x, y) for h, y in pairs if (x := features(h)) is not None]
        if not complete:
            continue
        weight = 1 / math.sqrt(len(complete))
        for x, y in complete:
            design.append([weight * v for v in x])
            target.append(weight * y)
    coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank < len(coef):
        raise ValueError(f"Unidentifiable regression: {column}")

    def predict(h):
        x = features(h)
        if x is not None:
            return min(bounds[1], max(bounds[0], math.sumprod(x, coefficients)))

    coefficients = replay_weights(coef.tolist(), reference)
    return coefficients, predict


def fixed_carry(train):
    # The weighted median minimizes absolute prediction error
    ratios = sorted(
        ((y - h.mean) / d, abs(d) / len(rows))
        for rows in train.values()
        for h, y in rows
        if (d := h.last - h.mean)
    )
    halfway = sum(weight for _, weight in ratios) / 2
    for ratio, weight in ratios:
        halfway -= weight
        if halfway <= 0:
            return min(1.0, max(0.0, ratio))
    raise ValueError("No displacement to estimate carry")


def select_decay(train):
    import numpy as np

    gaps = [h.seconds for pairs in train.values() for h, _ in pairs]
    lo, hi = min(gaps), max(gaps)
    grid = sorted(
        {Personality().recovery_half_life_seconds, lo, hi}
        | {2**i for i in range(hi.bit_length()) if lo < 2**i < hi}
    )
    models = [Personality(recovery_half_life_seconds=t) for t in grid]
    loss = np.array(
        [
            [fmean(abs(y - retained(h, model)) for h, y in pairs) for model in models]
            for pairs in train.values()
        ]
    )
    curve = loss.mean(axis=0)
    rng = np.random.default_rng(41703)
    winners = Counter()
    for _ in range(1000):
        winner = loss[rng.integers(len(loss), size=len(loss))].mean(axis=0).argmin()
        winners[grid[winner]] += 1
    best = curve.argmin()
    return models[best], dict(
        seconds=grid,
        training_mae=curve.tolist(),
        chosen_seconds=grid[best],
        bootstrap_selections=dict(winners),
    )


def metrics(rows, name):
    errors = [pred[name] - y for h, y, pred in rows if pred[name] is not None]
    if errors:
        bias = fmean(errors)
        return dict(
            n=len(errors),
            mae=fmean(map(abs, errors)),
            rmse=math.sqrt(fmean(e * e for e in errors)),
            centered_mae=fmean(abs(e - bias) for e in errors),
        )


def stability(test):
    from statistics import correlation, pstdev

    def corr(pairs):
        if len(pairs) < 2:
            return None
        x, y = zip(*pairs)
        if min(x) != max(x) and min(y) != max(y):
            return correlation(x, y)

    means, lags, spreads = [], [], []
    for pairs in test.values():
        if len(pairs) < 4:
            continue
        halves = pairs[: len(pairs) // 2], pairs[len(pairs) // 2 :]
        means.append([fmean(y for h, y in a) for a in halves])
        spreads.append(pstdev(y for h, y in pairs))
        r = [corr([(h.last, y) for h, y in a]) for a in halves]
        if None not in r:
            lags.append(r)
    return dict(
        people=len(means),
        within_person_sd=distribution(spreads),
        mean_half_correlation=corr(means),
        lag_people=len(lags),
        lag_half_correlation=corr(lags),
    )


def evaluate_esm(study, groups, split, reference=None):
    arms, counts = {}, {}
    for arm, people in split.items():
        reasons = Counter()
        data = arms[arm] = {}
        sizes = []
        for p in people:
            reports = groups[p]
            rows = [(h, reports[h.index].value) for h in sequential(reports, study, reasons)]
            sizes.append(len(rows))
            if rows:
                data[p] = rows
        total = sum(sizes)
        counts[arm] = dict(
            people=len(people),
            eligible_people=len(data),
            pairs=total,
            pairs_per_person=distribution(sizes),
            exclusions=dict(reasons),
        )
        if total + reasons.total() != sum(len(groups[p]) for p in people):
            raise ValueError("Incomplete row accounting")
    train, test = arms["train"], arms["test"]
    timed = study == "sicorello"
    bounds = (1.0, 10.0) if timed else (0.0, 100.0)
    covariates = {
        "sicorello": ["negative_event", "difficulties"],
        "grommisch": ["stress", "reappraisal"],
        "rowland": [],
    }[study]
    if timed:
        authored = Personality()
        baseline = {
            p: {h.index: retained(h, authored) for h, _ in rows} for p, rows in test.items()
        }
        authored_mae = fmean(
            fmean(abs(baseline[p][h.index] - y) for h, y in rows) for p, rows in test.items()
        )

    params = dict(train_mean=fmean(fmean(y for _, y in pairs) for pairs in train.values()))
    models = {}

    def weights(name):
        if reference is None:
            return None
        if not isinstance(reference.get(name), list):
            raise ValueError(f"Missing archived coefficients for {study}/{name}")
        return reference[name]

    for name in ("schedule", "level", "AR"):
        params[name], models[name] = fit_ols(train, name, bounds, weights(name))
    for column, name in enumerate(covariates):
        params[name], models[name] = fit_ols(train, column, bounds, weights(name))
        if any(h.deviations[column] is None for rows in train.values() for h, _ in rows):
            matched = {
                p: [(h, y) for h, y in rows if h.deviations[column] is not None]
                for p, rows in train.items()
            }
            ref = name + "_matched_AR"
            params[ref], models[ref] = fit_ols(matched, "AR", bounds, weights(ref))
    if timed:
        chosen, params["profile"] = select_decay(train)
        params["constant_carry"] = fixed_carry(train)
    individual = {}
    tail = {}
    for p, pairs in test.items():
        rows = []
        for h, target in pairs:
            pred = dict(prefix=h.mean, last=h.last, ewma=h.ewma)
            if timed:
                pred["authored"] = baseline[p][h.index]
            pred["train_mean"] = params["train_mean"]
            pred.update((name, fn(h)) for name, fn in models.items())
            if timed:
                pred["profile"] = retained(h, chosen)
                pred["constant_carry"] = h.mean + params["constant_carry"] * (h.last - h.mean)
            rows.append((h, target, pred))
        scores = {
            name: metrics(rows, name) for name in rows[0][2] if not name.endswith("_matched_AR")
        }
        for name in covariates:
            matched = [r for r in rows if r[2][name] is not None]
            scores[name + "_reference"] = metrics(matched, "AR")
            ref = name + "_matched_AR"
            if ref in models:
                scores[ref] = metrics(matched, ref)
        individual[p] = scores
        second = rows[len(rows) // 2 :]
        tail[p] = metrics(second, "level")["mae"] - metrics(second, "AR")["mae"]

    comparisons = [
        ("AR", "level"),
        ("AR", "schedule"),
        ("level", "schedule"),
        ("AR", "last"),
        ("AR", "ewma"),
        ("AR", "prefix"),
        ("last", "prefix"),
    ]
    comparisons.extend((name, name + "_reference") for name in covariates)
    comparisons.extend(
        (name, name + "_matched_AR") for name in covariates if name + "_matched_AR" in models
    )
    if timed:
        comparisons.extend(
            [
                ("authored", "prefix"),
                ("profile", "authored"),
                ("profile", "AR"),
                ("profile", "constant_carry"),
                ("profile", "ewma"),
            ]
        )
    gains = {}
    for new, old in comparisons:
        deltas = [s[old]["mae"] - s[new]["mae"] for s in individual.values() if s[new] and s[old]]
        gains[f"{new}_vs_{old}"] = contrast(deltas, primary=(new, old) == ("AR", "level"))
    gains["AR_vs_level_second_half"] = contrast(list(tail.values()))
    aggregate = {}
    for name in next(iter(individual.values())):
        scores = [s[name] for s in individual.values() if s[name]]
        if scores:
            aggregate[name] = dict(
                people=len(scores),
                n=sum(s["n"] for s in scores),
                **{k: fmean(s[k] for s in scores) for k in ("mae", "rmse", "centered_mae")},
            )
    if timed and aggregate["authored"]["mae"] != authored_mae:
        raise ValueError("Authored baseline changed during fitting")
    return dict(
        partition=counts,
        parameters=params,
        held_out=aggregate,
        paired_mae_gain=gains,
        descriptive=stability(test),
    )


def execute(study, source, root, smoke, again_folder=None, reference=None):
    folder = acquire(root, study, source, again_folder)
    if study == "again":
        if __package__:
            from . import again
        else:
            import again
        return again.run(folder, partition, smoke, contrast, reference)

    if study == "choices":
        if __package__:
            from . import choices
        else:
            import choices
        return choices.run(folder / source["files"][0]["name"], smoke, contrast)

    groups, inventory = read_esm(study, folder / source["files"][0]["name"])
    split = partition(study, groups, smoke)
    return dict(inventory=inventory, **evaluate_esm(study, groups, split, reference))


def source_hashes(*, learning=False):
    import semblance

    runtime = ROOT / "src/semblance"
    installed = Path(semblance.__file__).parent
    sources = [
        EVALUATION / "validate.py",
        EVALUATION / "again.py",
        EVALUATION / "provenance.json",
        EVALUATION / "events.py",
        EVALUATION / "choices.py",
        EVALUATION / "controls.py",
    ]
    if learning:
        sources += [EVALUATION / "learning.py", EVALUATION / "transfer.py"]
        sources += sorted((ROOT / "native/src").glob("*.cpp"))
        sources += sorted((ROOT / "native/include").rglob("*.hpp"))
    hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in sources}
    for path in sorted(runtime.rglob("*.py")):
        checksum = digest(path)
        other = installed / path.relative_to(runtime)
        if not other.is_file() or checksum != digest(other):
            raise ValueError("Install the matching reference with python -m pip install -e .")
        hashes[path.relative_to(ROOT).as_posix()] = checksum
    return hashes


def dataset_hashes(manifest, selected):
    return {item["name"]: item["sha256"] for study in selected for item in manifest[study]["files"]}


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def fit_identity(studies):
    return identity(
        {
            key: (
                result["coefficients"],
                {name: v["threshold"] for name, v in result["direction"].items()},
            )
            if key == "again"
            else result["parameters"]
            for key, result in studies.items()
            if key != "choices"
        }
    )


def archived_fit(path, info, *, studies=None):
    previous = json.loads(path.read_bytes())
    keys = ("protocol", "protocol_sha256", "seed", "dataset_sha256")
    if not isinstance(previous, dict) or any(previous.get(k) != info[k] for k in keys):
        raise ValueError("Different protocol, seed or dataset")
    digest = previous.pop("results_sha256", None)
    expected = previous.get("fit_sha256")
    if studies is None:
        fit = previous.get("fit")
        if not isinstance(fit, dict) or identity(previous) != digest or identity(fit) != expected:
            raise ValueError("Invalid archived choice fit")
        return fit, expected

    rows = previous.get("studies")
    if not isinstance(rows, dict) or set(rows) != set(studies) or identity(rows) != digest:
        raise ValueError("Invalid archived studies")
    if any(row.get("status") != "RUN" for row in rows.values()):
        raise ValueError("Expected complete archived studies")
    weights = {}
    for key, row in rows.items():
        if key != "choices":
            weights[key] = row.get("coefficients" if key == "again" else "parameters")
            if not isinstance(weights[key], dict):
                raise ValueError(f"Missing archived fit for {key}")
    if fit_identity(rows) != expected:
        raise ValueError("Invalid archived continuity fit")
    return weights, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?", default="all", choices=("all", "esm", *STUDIES))
    parser.add_argument(
        "--root", type=Path, default=Path.home() / ".cache" / "semblance" / "continuity"
    )
    parser.add_argument(
        "--replay-fit", type=Path, help="Verify and reuse the published training fit"
    )
    parser.add_argument("--smoke", action="store_true", help="Check a small subset of each study")
    parser.add_argument("--again-folder", help="Authorized Drive folder ID for missing AGAIN CSVs")
    args = parser.parse_args()
    import numpy

    if digest(EVALUATION / "protocol.json") != PROTOCOL:
        parser.error("Protocol differs from the evaluation specification")
    try:
        root = external(args.root.expanduser().resolve())
        out = external(root / ("smoke" if args.smoke else "output") / args.study)
        hashes = source_hashes()
    except ValueError as error:
        parser.error(str(error))

    report = dict(
        protocol="continuity-1",
        protocol_sha256=PROTOCOL,
        source_sha256=hashes,
        environment=dict(
            python=platform.python_version(),
            numpy=numpy.__version__,
            system=platform.platform(),
            machine=platform.machine(),
        ),
        seed=41703,
        studies={},
    )
    manifest = json.loads((EVALUATION / "provenance.json").read_text(encoding="utf8"))
    selected = {"all": STUDIES, "esm": SURVEYS}.get(args.study, (args.study,))
    report["dataset_sha256"] = dataset_hashes(manifest, selected)
    reference = {}
    if args.replay_fit:
        if args.smoke:
            parser.error("--replay-fit requires a full run")
        reference, expected = archived_fit(args.replay_fit, report, studies=selected)
    for study in selected:
        try:
            result = execute(
                study, manifest[study], root, args.smoke, args.again_folder, reference.get(study)
            )
        except (OSError, ValueError, KeyError, csv.Error, numpy.linalg.LinAlgError) as exc:
            print(study, exc, file=sys.stderr)
            return 1
        result["status"] = "SMOKE" if args.smoke else "RUN"
        report["studies"][study] = result
        if study == "again":
            for name, row in result["models"].items():
                print(
                    name,
                    f"rank {row['rank']:.5f} direction {row['direction']:.2%} calibrated {row['calibrated_direction']:.2%}",
                )
        elif study == "choices":
            print(study, result["people"], "participants", result["accuracy"])
        else:
            delta = result["paired_mae_gain"]["AR_vs_level"]["mean"]
            print(study, f"MAE gain over personal level {delta:.5f}")

    report["fit_sha256"] = fit_identity(report["studies"])
    if args.replay_fit and report["fit_sha256"] != expected:
        raise ValueError("The refitted calibration or parameters differ from the archive")
    report["results_sha256"] = identity(report["studies"])
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = external(out / "results.json")
    path.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
        newline="\n",
    )
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
