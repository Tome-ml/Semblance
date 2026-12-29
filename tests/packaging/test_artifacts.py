import io
import json
import shutil
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import artifacts as art
from build import copy_outputs, workspace

COMMIT = "a" * 40
REPO = "fixture/semblance"


def addon_parts(test, folder, commit):
    notice = b"godot-cpp license fixture"
    test.enterContext(patch.object(art, "GODOT_CPP_LICENSE", art.digest(notice)))
    for platform, binary in art.LIBRARIES.items():
        root = folder / f"godot-{platform}" / art.ADDON
        (root / "bin").mkdir(parents=True)
        shutil.copy(art.ROOT / "LICENSE", root)
        shutil.copy(art.ROOT / "integrations/godot" / art.DESCRIPTOR, root)
        (root / "godot-cpp-LICENSE.md").write_bytes(notice)
        if platform == "linux":
            header = b"\x7fELF\x02\x01".ljust(16, b"\0") + b"\x03\x00>\x00"
        else:
            header = (
                b"MZ".ljust(60, b"\0")
                + (64).to_bytes(4, "little")
                + b"PE\0\0d\x86".ljust(23, b"\0")
                + b" "
            )
        (root / binary).write_bytes(
            header + f"Semblance {art.VERSION} {commit} Release semblance_init".encode()
        )


class Addon(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.archive = self.root / art.GODOT
        addon_parts(self, self.root, COMMIT)
        art.package_godot(self.root, self.archive, COMMIT)

    def test_reproducible_payload(self):
        data = self.archive.read_bytes()
        art.package_godot(self.root, self.archive, COMMIT)
        self.assertEqual(self.archive.read_bytes(), data)
        with zipfile.ZipFile(self.archive) as z:
            self.assertEqual(
                z.namelist(),
                sorted(
                    art.ADDON + n
                    for n in (
                        "bin/semblance.linux.release.x86_64.so",
                        "bin/semblance.windows.release.x86_64.dll",
                        "LICENSE",
                        "godot-cpp-LICENSE.md",
                        "semblance.gdextension",
                    )
                ),
            )

    def test_mixed_revisions_and_stale_builds(self):
        library = self.root / "godot-linux" / art.ADDON / art.LIBRARIES["linux"]
        data = library.read_bytes()
        for source, wrong in [(COMMIT, "b" * 40), (art.VERSION, "0.0.0"), ("Release", "Debug")]:
            library.write_bytes(data.replace(source.encode(), wrong.encode()))
            self.assertRaisesRegex(
                ValueError, "stale", art.package_godot, self.root, self.archive, COMMIT
            )
        self.assertRaisesRegex(ValueError, "stale", art.read_godot, self.archive, "b" * 40)

    def test_invalid_archive(self):
        with zipfile.ZipFile(self.archive) as z:
            files = [(name, z.read(name)) for name in z.namelist()]
        for i in range(len(files)):
            with self.subTest(missing=files[i][0]):
                self.reject(files[:i] + files[i + 1 :])
        self.reject(files + [("../unrelated", b"extra")])
        self.reject([("extra/" + name, data) for name, data in files])
        with self.assertWarnsRegex(UserWarning, "Duplicate name"):
            self.reject(files + [files[0]])
        self.reject([(name, data.replace(b"./bin/", b"/tmp/")) for name, data in files])
        self.reject(
            [(name, b"missing" if name.endswith("LICENSE.md") else data) for name, data in files]
        )

    def reject(self, files):
        with zipfile.ZipFile(self.archive, "w") as archive:
            for name, data in files:
                archive.writestr(name, data)
        self.assertRaises(ValueError, art.read_godot, self.archive, COMMIT)


class Distribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.release = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        for name in (art.WHEEL, art.SDIST):
            shutil.copyfile(Path("packages") / name, cls.release / name)
        files = dict.fromkeys(art.SDK_FILES.values(), b"fixture")
        files[art.LIB] = b"!<arch>\nexample"
        files[art.HEADER] = (art.ROOT / "native" / art.HEADER).read_bytes()
        files[art.CONFIG + "SemblanceConfigVersion.cmake"] = (
            f'set(PACKAGE_VERSION "{art.VERSION}")'.encode()
        )
        files[art.CONFIG + "LICENSE"] = (art.ROOT / "LICENSE").read_bytes()
        tools = dict(
            compiler="MSVC 19.43.1",
            generator="Visual Studio 17 2022",
            cmake="3.31.0",
            runtime="MD",
            floatingPoint="precise",
        )
        binding = io.BytesIO()
        info = f"{art.DIST_NAME}_native-{art.VERSION}.dist-info/"
        with zipfile.ZipFile(binding, "w") as wheel:
            wheel.writestr("_semblance_native.cp312-win_amd64.pyd", b"MZfixture")
            wheel.writestr(info + "WHEEL", f"Root-Is-Purelib: false\nTag: {art.NATIVE_TAG}\n")
            wheel.writestr(
                info + "METADATA", f"Name: tome-ml-semblance-native\nVersion: {art.VERSION}\n"
            )
            wheel.writestr(info + "RECORD", b"fixture")
            wheel.writestr(
                info + "licenses/NOTICE", (art.ROOT / "native/python/NOTICE").read_bytes()
            )
        art.package_sdk(cls.release / art.SDK, files, binding.getvalue())
        art.write_release(cls.release, COMMIT, REPO, tools)
        cls.pins = cls.release / "semblance-pins.json"

    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = shutil.copytree(self.release, folder / "release")

    def change_sdk(self, change):
        with zipfile.ZipFile(self.release / art.SDK) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        change(files)
        with zipfile.ZipFile(self.out / art.SDK, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)

    def test_release_contents(self):
        root = f"Semblance-{art.VERSION}-windows-x64"
        self.assertEqual(
            art.ASSETS, (root + ".zip", art.WHEEL, f"Semblance-{art.VERSION}-Godot.zip")
        )
        manifest = json.loads((self.out / "release.json").read_bytes())
        self.assertEqual(set(manifest["assets"]), set(art.SDK_ASSETS))
        destination = self.out.parent / "extracted"
        art.verify(self.out, COMMIT, REPO, pins=self.pins, destination=destination)
        self.assertEqual(
            {
                p.relative_to(destination / root).as_posix()
                for p in destination.rglob("*")
                if p.is_file()
            },
            {
                "include/semblance/semblance.hpp",
                "python/" + art.NATIVE_WHEEL,
                "lib/Semblance.lib",
                "lib/cmake/Semblance/SemblanceConfig.cmake",
                "lib/cmake/Semblance/SemblanceConfig-release.cmake",
                "lib/cmake/Semblance/SemblanceConfigVersion.cmake",
                "LICENSE",
            },
        )

    def test_missing_or_ambiguous_asset(self):
        for name in art.SDK_ASSETS:
            with self.subTest(name=name):
                path = self.out / name
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    art.verify(self.out, COMMIT, REPO)
                shutil.copyfile(self.release / name, path)
                extra = self.out / ("other-" + name)
                shutil.copyfile(path, extra)
                with self.assertRaisesRegex(ValueError, "Unexpected release files"):
                    art.verify(self.out, COMMIT, REPO)
                extra.unlink()

    def test_wheel_excludes_internal_files(self):
        with zipfile.ZipFile(self.out / art.WHEEL, "a") as wheel:
            wheel.writestr(art.BASE + ".dist-info/manifest.json", b"{}")
        with self.assertRaisesRegex(ValueError, "Unexpected wheel payload"):
            art.validate_python(self.out)

    def test_sdist_rejects_changed_build_metadata(self):
        with (
            tarfile.open(self.release / art.SDIST) as source,
            tarfile.open(self.out / art.SDIST, "w:gz") as target,
        ):
            for member in source:
                if member.name.endswith("/pyproject.toml"):
                    member.size = 0
                target.addfile(member, source.extractfile(member) if member.isfile() else None)
        self.assertRaisesRegex(ValueError, "Source mismatch", art.validate_python, self.out)

    def test_pair_and_trusted_digests(self):
        art.verify(self.out, COMMIT, REPO, pins=self.pins)
        with (self.out / art.WHEEL).open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "Untrusted asset"):
            art.verify(self.out, COMMIT, REPO, pins=self.pins)

    def test_wrong_commit(self):
        self.assertRaisesRegex(ValueError, "identity", art.verify, self.out, "b" * 40, REPO)

    def test_reject_universal_wheel_in_native_slot(self):
        self.change_sdk(
            lambda files: files.update({art.BUNDLED: (self.out / art.WHEEL).read_bytes()})
        )
        self.assertRaises(ValueError, art.verify, self.out, COMMIT, REPO)

    def test_missing_license(self):
        self.change_sdk(lambda files: files.pop(art.SDK_ROOT + "/LICENSE"))
        self.assertRaisesRegex(
            ValueError, "Unexpected SDK archive", art.verify, self.out, COMMIT, REPO
        )

    def test_modified_file(self):
        self.change_sdk(
            lambda files: files.update({f"{art.SDK_ROOT}/{art.LIB}": b"!<arch>\nchanged"})
        )
        self.assertRaisesRegex(
            ValueError, "Invalid release.json", art.verify, self.out, COMMIT, REPO
        )

    def test_incompatible_sdk(self):
        for key, value in (
            ("architecture", "arm64"),
            ("version", "9.9.9"),
            ("runtime", "MT"),
            ("compiler", "MSVC 19.20.0"),
            ("buildType", "Debug"),
        ):
            with self.subTest(key=key):
                meta = json.loads((self.release / "release.json").read_bytes())
                target = meta if key in meta else meta["toolchain"]
                target[key] = value
                (self.out / "release.json").write_bytes(art.encoded(meta))
                with self.assertRaisesRegex(ValueError, "identity|toolchain"):
                    art.verify(self.out, COMMIT, REPO)

    def test_extra_file_prevents_extraction(self):
        self.change_sdk(lambda files: files.update({"../unexpected": b"private"}))
        destination = self.out / "new"
        self.assertRaisesRegex(
            ValueError,
            "Unexpected SDK archive",
            art.verify,
            self.out,
            COMMIT,
            REPO,
            destination=destination,
        )
        self.assertFalse(destination.exists())

    def test_release_metadata(self):
        (self.out / "release.json").write_text("{}")
        self.assertRaisesRegex(
            ValueError, "Invalid release.json", art.verify, self.out, COMMIT, REPO
        )
        self.assertRaisesRegex(ValueError, "Tag", art.check_versions, "v0.0.1")

    def test_release_tag(self):
        art.check_versions(f"v{art.VERSION}")
        self.assertRaises(ValueError, art.check_versions, f"v{art.VERSION}-build.{COMMIT}")
        self.assertRaises(ValueError, art.identity, COMMIT[:7])

    def test_preserve_unowned_files(self):
        base = self.out.parent
        foreign = base / "semblance-build"
        foreign.mkdir()
        local = foreign / "important"
        local.touch()
        self.assertRaises(ValueError, workspace, base, True)
        self.assertTrue(local.exists())

    def test_invalid_output_preserves_existing_files(self):
        target = self.out.parent
        wheel = target / art.WHEEL
        wheel.write_bytes(b"previous")
        (target / art.SDIST).mkdir()
        with self.assertRaisesRegex(ValueError, "Unexpected output"):
            copy_outputs([self.out / art.WHEEL, self.out / art.SDIST], target)
        self.assertEqual(wheel.read_bytes(), b"previous")

    def test_routine_build_preserves_staged_release(self):
        with self.assertRaisesRegex(ValueError, "preserve"):
            copy_outputs([Path("packages") / art.WHEEL], self.out)
        art.verify(self.out, COMMIT, REPO, pins=self.pins)


if __name__ == "__main__":
    unittest.main()
