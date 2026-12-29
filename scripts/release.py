"""Validate the push range and publish versions newer than the latest stable release."""

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import artifacts as art
from artifacts import require, version_tuple
from build import git


def is_main_push(event, ref, payload, head):
    art.check_versions()
    require(git("rev-parse", "HEAD") == head, "Unexpected checkout")
    if event == "pull_request":
        base = payload["pull_request"]["base"]["sha"]
    elif event == "push" and ref == "refs/heads/main":
        base = payload["before"]
        require(payload["after"] == head, "Push and checkout disagree")
    else:
        return False
    require(re.fullmatch("[0-9a-f]{40}", base) and int(base, 16), "Missing comparison revision")
    git("merge-base", "--is-ancestor", base, head)
    previous = tomllib.loads(git("show", f"{base}:pyproject.toml"))["project"]["version"]
    old, new = version_tuple(previous), version_tuple(art.VERSION)
    require(new >= old, f"Version regression from {previous} to {art.VERSION}")
    # An unchanged version may still need a release after a failed build
    return event == "push"


def notes(log):
    sections = {k: [] for k in ("Added", "Changed", "Fixed", "Research", "Breaking Changes")}
    seen = set()
    for commit in log.split("\0"):
        lines = commit.strip().splitlines()
        if not lines:
            continue
        title = lines[0]
        if title.startswith("Merge pull request "):
            title = next((line for line in lines[1:] if line.strip()), "")
        elif title.startswith("Merge "):
            continue
        details = [line for line in lines[1:] if re.match(r"(?i)(research|breaking change):", line)]
        for line in [title, *details]:
            prefix = re.match(r"([\w-]+|BREAKING CHANGE)(?:\([^)]+\))?(!?):\s+", line, re.I)
            text = line[prefix.end() :].strip() if prefix else line.strip()
            if not text:
                continue
            kind = (prefix[1] if prefix else text.split()[0]).lower()
            if (prefix and prefix[2]) or kind in ("breaking", "breaking change", "breaking-change"):
                section = "Breaking Changes"
            elif kind in ("chore", "style", "format", "formatting", "lint", "merge", "bump"):
                continue
            elif kind in ("add", "added", "feat", "feature", "introduce"):
                section = "Added"
            elif kind in ("fix", "fixed", "fixes", "correct", "repair"):
                section = "Fixed"
            elif kind in ("research", "study", "evaluation"):
                section = "Research"
            else:
                section = "Changed"
            key = re.sub(r" \(#\d+\)$", "", text).casefold().rstrip(".")
            if key not in seen:
                sections[section].append(f"- {text}")
                seen.add(key)
    return "\n\n".join(f"## {k}\n" + "\n".join(v) for k, v in sections.items() if v)


def api(path, *, method="GET", data=None, file=None):
    repo = os.environ["GITHUB_REPOSITORY"]
    route = f"repos/{repo}/{path}"
    args = ["gh", "api", "--method", method]
    if file:
        route = f"https://uploads.github.com/{route}?name={file.name}"
        args.extend(["--input", str(file), "-H", "Content-Type: application/octet-stream"])
    elif data:
        args.extend(["--input", "-"])
    elif method == "GET":
        args.extend(["--paginate", "--slurp"])
    response = json.loads(
        subprocess.check_output([*args, route], input=json.dumps(data).encode() if data else None)
    )
    if method == "GET":
        return [item for page in response for item in page]
    return response


def history():
    stable = {}
    current = None
    for release in api("releases?per_page=100"):
        tag = release["tag_name"]
        if tag == art.TAG:
            require(current is None and not release["prerelease"], "Conflicting release")
            current = release
            current["body"] = (current.get("body") or "").replace("\r\n", "\n")
        if not release["draft"] and not release["prerelease"]:
            require(tag.startswith("v"), f"Unknown stable tag {tag}")
            number = version_tuple(re.sub(r"-build\.[0-9a-f]{40}$", "", tag[1:]))
            stable[number] = tag
            if number == version_tuple(art.VERSION):
                require(tag == art.TAG, "Version already published under a historical tag")
    latest = max(stable, default=None)
    return latest, stable.get(latest), current


def tag_target():
    ref = f"refs/tags/{art.TAG}"
    return next(
        (r["object"]["sha"] for r in api(f"git/matching-refs/tags/{art.TAG}") if r["ref"] == ref),
        None,
    )


def verify_uploads(path, assets=None, *, partial=False):
    found = set()
    for item in api(path):
        name = item["name"]
        require(
            name in art.ASSETS
            and name not in found
            and item["state"] == "uploaded"
            and item["size"] > 0
            and re.fullmatch("sha256:[a-f0-9]{64}", item["digest"] or ""),
            f"Unexpected upload: {name}",
        )
        if assets is not None:
            require(
                item["size"] == assets[name]["size"]
                and item["digest"] == "sha256:" + assets[name]["sha256"],
                f"Upload differs from tested asset: {name}",
            )
        found.add(name)
    missing = set(art.ASSETS) - found
    require(partial or not missing, "Incomplete release")
    return missing


def candidate(head, assets=None):
    latest, previous, current = history()
    if latest and latest > version_tuple(art.VERSION):
        git("merge-base", "--is-ancestor", head, f"refs/tags/{previous}")
        print(f"Superseded by {previous}")
        return None
    target = tag_target()
    if current and not current["draft"]:
        require(target and current["name"] == art.TAG, "Invalid published release")
        if target != head:
            require(assets is None, "Version already published")
            git("merge-base", "--is-ancestor", target, head)
        verify_uploads(f"releases/{current['id']}/assets", assets)
        print(f"Already published {art.TAG}")
        return None
    require(target is None, "Existing tag without a matching publication")
    if previous:
        git("merge-base", "--is-ancestor", f"refs/tags/{previous}", head)
    return latest, previous, current


def publish(head, manifest, out):
    require(
        {p.name for p in out.iterdir()} == set(art.ASSETS)
        and all(p.is_file() and not p.is_symlink() for p in out.iterdir()),
        "Unexpected release files",
    )
    expected = art.release_manifest(
        out, head, os.environ["GITHUB_REPOSITORY"], manifest["toolchain"]
    )
    require(expected == manifest, "Tested manifest and downloaded assets disagree")
    art.read_godot(out / art.GODOT, head)
    assets = manifest["assets"]
    git("merge-base", "--is-ancestor", head, "origin/main")
    pending_release = candidate(head, assets)
    if pending_release is None:
        return
    latest, previous, current = pending_release
    start = f"refs/tags/{previous}.." if previous else ""
    body = notes(git("log", "--first-parent", "--reverse", "--format=%B%x00", start + head))
    if not body and previous:
        repo = os.environ["GITHUB_REPOSITORY"]
        body = f"[Full comparison](https://github.com/{repo}/compare/{previous}...{art.TAG})"
    draft = dict(tag_name=art.TAG, name=art.TAG, target_commitish=head, body=body, draft=True)
    if current:
        require(all(current[k] == v for k, v in draft.items()), "Conflicting draft")
    else:
        current = api("releases", method="POST", data=draft)
    path = f"releases/{current['id']}"
    uploads = path + "/assets"
    for name in sorted(verify_uploads(uploads, assets, partial=True)):
        api(uploads, method="POST", file=out / name)
    # Recheck the draft before publishing in case it changed during upload
    newest, _, pending = history()
    require(
        newest == latest
        and pending
        and pending["id"] == current["id"]
        and all(pending[k] == v for k, v in draft.items())
        and tag_target() is None,
        "Release state changed during upload",
    )
    verify_uploads(uploads, assets)
    result = api(path, method="PATCH", data=dict(draft=False, make_latest="true"))
    require(
        not result["draft"]
        and not result["prerelease"]
        and result["tag_name"] == result["name"] == art.TAG
        and tag_target() == head,
        "Published release does not identify the tested commit",
    )
    verify_uploads(uploads, assets)


if __name__ == "__main__":
    env = os.environ
    sha = env["GITHUB_SHA"]
    eligible = is_main_push(
        env["GITHUB_EVENT_NAME"],
        env["GITHUB_REF"],
        json.loads(Path(env["GITHUB_EVENT_PATH"]).read_bytes()),
        sha,
    )
    if sys.argv[1:] == ["check"]:
        eligible = eligible and candidate(sha) is not None
        with open(env["GITHUB_OUTPUT"], "a", encoding="utf8") as output:
            print(
                f"publish={str(eligible).lower()}\nsdk={art.SDK}\nwheel={art.WHEEL}\ngodot={art.GODOT}",
                file=output,
            )
    else:
        require(sys.argv[1:] == ["publish"] and eligible, "Ineligible release")
        out = art.ROOT / "dist"
        manifest = json.loads(env["MANIFEST"])
        require(set(manifest["assets"]) == set(art.SDK_ASSETS), "Invalid Windows manifest")
        manifest["assets"][art.GODOT] = dict(
            size=(out / art.GODOT).stat().st_size, sha256=env["GODOT_SHA256"]
        )
        publish(sha, manifest, out)
