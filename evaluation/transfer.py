"""Read distinct task releases. Expose only chosen, visible feedback to the learner."""

import csv
from collections import defaultdict
from io import BytesIO
from itertools import groupby
from zipfile import ZipFile

from .validate import acquire


def bandit(path):
    seen = set()
    with path.open(newline="") as f:
        for person, rows in groupby(csv.DictReader(f), lambda r: r["id"]):
            block = list(rows)
            if not person or person in seen or len(block) != 150:
                raise ValueError("Invalid bandit participant or chronology")
            seen.add(person)
            trials = []
            for row in block:
                if row["choice"] == "NaN" and row["reward"] == "NaN":
                    yield person, trials
                    trials = []
                    continue
                i = int(row["choice"]) - 1
                reward = int(row["reward"])
                if not (0 <= i < 4 and 0 <= reward <= 100):
                    raise ValueError("Invalid bandit response")
                trials.append((i, reward / 100, reward, 0))
            yield person, trials
    if len(seen) != 965:
        raise ValueError("Unexpected bandit release")


def partial(path):
    from scipy.io import loadmat

    seen = set()
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.startswith("fulldata/fulldata_complete0_") or not name.endswith(".mat"):
                continue
            person = name.split("_")[-1]
            if person in seen:
                raise ValueError("Repeated participant")
            seen.add(person)
            rows = loadmat(BytesIO(archive.read(name)), squeeze_me=True)
            if any(
                rows[key].shape != (144,) for key in ("actions", "blocks", "reward_1", "reward_2")
            ):
                raise ValueError("Invalid partial feedback block")
            for start in (0, 72):
                trials = []
                for t in range(start, start + 72):
                    action = rows["actions"][t]
                    if action not in (1, 2) or rows["blocks"][t] != 1 + start // 72:
                        raise ValueError("Invalid block or response")
                    reward = float(rows[f"reward_{int(action)}"][t])
                    if not 0 < reward < 100:
                        raise ValueError("Invalid observed reward")
                    trials.append((int(action) - 1, reward / 100, reward, 0))
                yield person, trials
    if len(seen) != 230:
        raise ValueError("Unexpected partial feedback release")


def reversal(path):
    with ZipFile(path) as archive:
        binary = archive.read("A_Behav.zip")
    with ZipFile(BytesIO(binary)) as logs:
        seen = set()
        for name in sorted(logs.namelist()):
            if "/GONOGO_trace_" not in name or not name.endswith(".csv"):
                continue
            person = name.split("_")[-1].removesuffix(".csv")
            responses = f"behavior/{person}/GONOGO_shortlog_{person}.txt"
            trace = logs.read(name).decode().splitlines()
            answers = logs.read(responses).decode().splitlines()
            if len(answers) != 216:
                continue
            if person in seen or len(trace) != 216:
                raise ValueError("Invalid reversal task trace")
            seen.add(person)
            states, ages, blocks = {}, {}, defaultdict(list)
            pairs = zip(trace, answers, strict=True)
            for i, (row, answer) in enumerate(pairs, 1):
                cue, season, content = map(int, row.split(","))
                t, stimulus, feedback, go, _ = map(int, answer.replace(":", " ").split())
                if (
                    (i, cue, content) != (t, stimulus, feedback)
                    or not 1 <= cue <= 6
                    or season not in (1, 2)
                    or go not in (0, 1)
                    or content not in (0, 1, 2)
                ):
                    raise ValueError("Misaligned reversal task")
                if cue in states and states[cue] != season:
                    ages[cue] = 1
                elif cue in ages:
                    ages[cue] += 1
                states[cue] = season
                value = (0, 1, -1)[content] if go else None
                blocks[cue].append((go, value, 100 * value if go else None, ages.get(cue, 0)))
            for trials in blocks.values():
                yield person, trials
        if len(seen) != 49:
            raise ValueError("Unexpected reversal release")


READERS = {"bandit": (bandit, 4), "partial": (partial, 2), "reversal": (reversal, 2)}


def sessions(root, study, source):
    folder = acquire(root, study, source)
    path = folder / source["files"][0]["name"]
    for person, trials in READERS[study][0](path):
        yield study, person, trials
