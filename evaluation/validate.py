"""Run from this checkout with Semblance and NumPy installed"""

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

from semblance import backend

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.datasets import EVALUATION, ROOT, acquire, dataset_hashes, digest, external
from evaluation.metrics import contrast
from evaluation.studies import again, choices, continuity

PROTOCOL = "e726c16cf32ee4e49645020ddbb3ed9d7276a2a9d7804cdc0a5de7bb6707351a"
SURVEYS = ("sicorello", "grommisch", "rowland")
STUDIES = ("again", "choices", *SURVEYS)


def token(study, person):
    return hashlib.sha256(f"continuity-1/{study}/{person}".encode()).hexdigest()


def partition(study, people, smoke=False):
    arms = {"train": [], "test": []}
    for key, person in sorted((token(study, p), p) for p in set(people)):
        arms["train" if int(key[:16], 16) % 3 else "test"].append(person)
    if not all(arms.values()):
        raise ValueError("Need independent training and evaluation participants")
    return {arm: ids[:3] for arm, ids in arms.items()} if smoke else arms


def execute(study, source, root, smoke, again_folder=None, reference=None):
    folder = acquire(root, study, source, again_folder)
    if study == "again":
        return again.run(folder, partition, smoke, contrast, reference)
    path = folder / source["files"][0]["name"]
    if study == "choices":
        return choices.run(path, smoke, contrast)

    groups, inventory = continuity.read_esm(study, path)
    split = partition(study, groups, smoke)
    return dict(inventory=inventory, **continuity.evaluate_esm(study, groups, split, reference))


def runtime_identity():
    if backend == "native":
        import _semblance_native

        return dict(backend=backend, extension_sha256=digest(Path(_semblance_native.__file__)))
    return dict(backend=backend)


def source_hashes(*, learning=False):
    import semblance

    runtime = ROOT / "src/semblance"
    installed = Path(semblance.__file__).parent
    native = ROOT / "native"
    sources = [
        EVALUATION / "validate.py",
        EVALUATION / "datasets.py",
        EVALUATION / "metrics.py",
        EVALUATION / "provenance.json",
        ROOT / "CMakeLists.txt",
        native / "python/pyproject.toml",
    ]
    if learning:
        sources.append(EVALUATION / "learning.py")
    sources.extend(
        path
        for path in (EVALUATION / "studies").glob("*.py")
        if learning or path.name != "transfer.py"
    )
    for folder in (native / "src", native / "include/semblance", native / "python"):
        for pattern in ("*.cpp", "*.hpp"):
            sources.extend(folder.glob(pattern))
    hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(sources)}
    for path in sorted(runtime.rglob("*.py")):
        checksum = digest(path)
        other = installed / path.relative_to(runtime)
        if not other.is_file() or checksum != digest(other):
            raise ValueError("Install the matching reference with python -m pip install -e .")
        hashes[path.relative_to(ROOT).as_posix()] = checksum
    return hashes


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

    if digest(EVALUATION / "protocols/continuity.json") != PROTOCOL:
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
            **runtime_identity(),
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
