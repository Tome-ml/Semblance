"""Exercise the publication path with local assets and an in-memory GitHub API."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import artifacts as art
import release

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_artifacts import addon_parts

BASE, HEAD = "a" * 40, "b" * 40
MAIN = "refs/heads/main"
PUSH = {"before": BASE, "after": HEAD}


class Policy(unittest.TestCase):
    def test_readme_badges(self):
        readme = (art.ROOT / "README.md").read_text(encoding="utf8")
        self.assertIn("img.shields.io/github/v/release/Tome-ml/Semblance?", readme)
        self.assertNotIn("include_prereleases", readme)
        self.assertIn("github.com/Tome-ml/Semblance/releases/latest", readme)
        self.assertIn("github/actions/workflow/status/Tome-ml/Semblance/ci.yml?branch=main", readme)
        self.assertIn("github.com/Tome-ml/Semblance/actions/workflows/ci.yml", readme)

    def test_push_range(self):
        for new in ("0.9.0", "0.9.1", "0.9.2", "0.10.0", "1.0.0"):
            with self.subTest(new=new), patch.object(art, "VERSION", new):
                with patch.object(
                    release, "git", side_effect=[HEAD, "", '[project]\nversion="0.9.0"']
                ) as git:
                    self.assertTrue(release.is_main_push("push", MAIN, PUSH, HEAD))
                    git.assert_called_with("show", f"{BASE}:pyproject.toml")

    def test_non_publishing_events(self):
        with patch.object(
            release, "git", side_effect=[HEAD, HEAD, HEAD, "", '[project]\nversion="0.0.0"']
        ):
            self.assertFalse(release.is_main_push("workflow_dispatch", MAIN, {}, HEAD))
            self.assertFalse(release.is_main_push("push", "refs/heads/other", PUSH, HEAD))
            event = {"pull_request": {"base": {"sha": BASE}}}
            self.assertFalse(release.is_main_push("pull_request", MAIN, event, HEAD))

    def test_invalid_or_missing_history(self):
        malformed = "1 1.0 v1.2.3 01.2.3 1.02.3 1.2.03 1.2.-1 1.2.3rc 1.2.3+build 1.2.3-rc.1"
        for v in (*malformed.split(), "1.2.3\n", "\uff11.2.3", None):
            self.assertRaises(ValueError, art.version_tuple, v)
        with patch.object(release, "git", return_value=HEAD):
            self.assertRaises(
                ValueError, release.is_main_push, "push", MAIN, dict(PUSH, before="0" * 40), HEAD
            )
        with patch.object(
            release, "git", side_effect=[HEAD, subprocess.CalledProcessError(1, "git")]
        ):
            self.assertRaises(
                subprocess.CalledProcessError, release.is_main_push, "push", MAIN, PUSH, HEAD
            )
        with patch.object(release, "git", side_effect=[HEAD, "", '[project]\nversion="100.0.0"']):
            self.assertRaisesRegex(
                ValueError, "regression", release.is_main_push, "push", MAIN, PUSH, HEAD
            )

    def test_notes(self):
        body = release.notes(
            "feat: Export SDK (#1)\0Add sample\0feat: Export SDK\0style: Spaces\0"
            "Merge pull request #2 from branch\n\nfix(state): Restore sessions\0"
            "Update SDK\n\nResearch: Scores reproduced\nBREAKING CHANGE: Remove old header\0"
        )
        self.assertEqual(
            body,
            "## Added\n- Export SDK (#1)\n- Add sample\n\n## Changed\n- Update SDK"
            "\n\n## Fixed\n- Restore sessions\n\n## Research\n- Scores reproduced"
            "\n\n## Breaking Changes\n- Remove old header",
        )
        self.assertEqual(release.notes("chore: Tidy files\0format: Sources"), "")


class Publication(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, GITHUB_REPOSITORY="fixture/semblance"))
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        parts = Path(self.enterContext(tempfile.TemporaryDirectory()))
        addon_parts(self, parts, HEAD)
        art.package_godot(parts, self.out / art.GODOT, HEAD)
        for name in art.SDK_ASSETS:
            (self.out / name).write_bytes(name.encode())
        tools = dict(
            compiler="MSVC 19.43.1",
            generator="Visual Studio 17 2022",
            cmake="3.31",
            runtime="MD",
            floatingPoint="precise",
        )
        self.manifest = art.release_manifest(self.out, HEAD, "fixture/semblance", tools)
        self.releases = [dict(tag_name=f"v0.1.0-build.{BASE}", draft=False, prerelease=False)]
        self.uploads, self.refs, self.writes = [], [], []
        self.enterContext(patch.object(release, "git", return_value="fix: Correct metadata"))
        self.enterContext(patch.object(release, "api", self.api))

    def api(self, path, *, method="GET", data=None, file=None):
        if method == "GET":
            if path.startswith("git/"):
                return self.refs
            return self.uploads if path.endswith("/assets") else self.releases
        self.writes.append((method, path))
        if file:
            self.assertTrue(self.releases[-1]["draft"])
            self.uploads.append(
                dict(
                    name=file.name,
                    state="uploaded",
                    size=file.stat().st_size,
                    digest="sha256:" + art.digest(file.read_bytes()),
                )
            )
        elif method == "POST":
            self.assertEqual(data["tag_name"], data["name"])
            self.assertEqual(data["target_commitish"], HEAD)
            self.releases.append(dict(data, id=2, prerelease=False))
        else:
            self.assertEqual(data, dict(draft=False, make_latest="true"))
            self.assertCountEqual([i["name"] for i in self.uploads], art.ASSETS)
            self.releases[-1].update(data)
            self.refs.append(dict(ref="refs/tags/" + art.TAG, object=dict(sha=HEAD)))
        return self.releases[-1]

    def publish(self):
        release.publish(HEAD, self.manifest, self.out)

    def test_retry_unchanged_version_until_published(self):
        self.assertEqual(release.history()[0], (0, 1, 0))
        previous = f'[project]\nversion="{art.VERSION}"'
        with patch.object(release, "git", side_effect=[HEAD, "", previous]):
            self.assertTrue(release.is_main_push("push", MAIN, PUSH, HEAD))
        self.assertIsNotNone(release.candidate(HEAD))
        self.assertFalse(self.writes)
        self.publish()
        self.assertIsNone(release.candidate(HEAD))
        later = "c" * 40
        self.assertIsNone(release.candidate(later))
        release.git.assert_called_with("merge-base", "--is-ancestor", HEAD, later)
        self.assertEqual(len(self.writes), 5)

        self.publish()
        self.assertEqual([m for m, _ in self.writes], ["POST", "POST", "POST", "POST", "PATCH"])
        self.refs[0]["object"]["sha"] = BASE
        self.assertRaises(ValueError, self.publish)
        self.assertEqual(len(self.writes), 5)

    def test_existing_and_newer_releases(self):
        self.releases.append(dict(self.releases[0], tag_name=art.TAG + "-build." + BASE))
        self.assertRaises(ValueError, self.publish)
        self.releases[-1]["tag_name"] = "v100.0.0"
        self.publish()
        self.assertFalse(self.writes)

    def test_orphan_tag_and_foreign_draft(self):
        self.refs.append(dict(ref="refs/tags/" + art.TAG, object=dict(sha=BASE)))
        self.assertRaises(ValueError, self.publish)
        self.refs.clear()
        self.releases.append(dict(tag_name=art.TAG, name="other", draft=True, prerelease=False))
        self.assertRaisesRegex(ValueError, "Conflicting draft", self.publish)
        self.assertFalse(self.writes)

    def test_invalid_manifest(self):
        for field in ("repository", "version", "commit"):
            with self.subTest(field=field), patch.dict(self.manifest, {field: "other"}):
                self.assertRaises(ValueError, self.publish)
        assets = self.manifest["assets"]
        for name in art.ASSETS:
            with self.subTest(missing=name), patch.dict(assets):
                del assets[name]
                self.assertRaises(ValueError, self.publish)
            with self.subTest(digest=name), patch.dict(assets[name], sha256="0" * 64):
                self.assertRaises(ValueError, self.publish)
        self.assertFalse(self.writes)

    def test_missing_extra_and_changed_files(self):
        (self.out / "unexpected").touch()
        self.assertRaisesRegex(ValueError, "Unexpected release files", self.publish)
        (self.out / "unexpected").unlink()
        for name in art.ASSETS:
            path = self.out / name
            original = path.read_bytes()
            with self.subTest(changed=name):
                path.write_bytes(b"changed")
                self.assertRaisesRegex(ValueError, "assets disagree", self.publish)
            with self.subTest(missing=name):
                path.unlink()
                self.assertRaisesRegex(ValueError, "Unexpected release files", self.publish)
            path.write_bytes(original)
        self.assertFalse(self.writes)

    def test_draft_retry(self):
        with patch.object(
            release,
            "api",
            side_effect=lambda *a, **kw: (
                None if kw.get("file") and self.uploads else self.api(*a, **kw)
            ),
        ):
            self.assertRaisesRegex(ValueError, "Incomplete", self.publish)
        self.assertTrue(self.releases[-1]["draft"])
        with patch.dict(self.uploads[0], digest="sha256:" + "0" * 64):
            self.assertRaisesRegex(ValueError, "differs", self.publish)
        self.publish()
        self.assertEqual(len(self.writes), 5)

    def test_newer_release_during_upload(self):
        with patch.object(
            release, "history", side_effect=[release.history(), ((100, 0, 0), "v100.0.0", None)]
        ):
            self.assertRaisesRegex(ValueError, "state changed", self.publish)
        self.assertTrue(self.releases[-1]["draft"])
        self.assertFalse(self.refs)


if __name__ == "__main__":
    unittest.main()
