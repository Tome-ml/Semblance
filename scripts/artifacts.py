"""Verify Semblance packages using only the Python standard library."""

import argparse
import hashlib
import io
import json
import re
import tarfile
import tomllib
import zipfile
from email import message_from_bytes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
VERSION = PROJECT["version"]
TAG = f"v{VERSION}"
DIST_NAME = PROJECT["name"].replace("-", "_")
BASE = f"{DIST_NAME}-{VERSION}"
WHEEL = BASE + "-py3-none-any.whl"
SDIST = BASE + ".tar.gz"
SDK_ROOT = f"Semblance-{VERSION}-windows-x64"
SDK = SDK_ROOT + ".zip"
NATIVE_TAG = "cp312-cp312-win_amd64"
NATIVE_WHEEL = f"{DIST_NAME}_native-{VERSION}-{NATIVE_TAG}.whl"
BUNDLED = f"{SDK_ROOT}/python/{NATIVE_WHEEL}"
PINS = "semblance-pins.json"
CONFIG = "lib/cmake/Semblance/"
HEADER = "include/semblance/semblance.hpp"
LIB = "lib/Semblance.lib"
SDK_FILES = {
    f"{SDK_ROOT}/{name}": name
    for name in (
        HEADER,
        LIB,
        CONFIG + "SemblanceConfig.cmake",
        CONFIG + "SemblanceConfig-release.cmake",
        CONFIG + "SemblanceConfigVersion.cmake",
    )
} | {f"{SDK_ROOT}/LICENSE": CONFIG + "LICENSE"}
GODOT = f"Semblance-{VERSION}-Godot.zip"
SDK_ASSETS = (SDK, WHEEL)
ASSETS = (*SDK_ASSETS, GODOT)
ADDON = "addons/semblance/"
DESCRIPTOR = "semblance.gdextension"
GODOT_CPP_LICENSE = "26a5b210d90760156ce886267ce9df235787dcc6cebfd7ecd95ef5b6fdcc95bf"
GODOT_FILES = {"LICENSE", "godot-cpp-LICENSE.md", DESCRIPTOR}
LIBRARIES = {
    "linux": "bin/semblance.linux.release.x86_64.so",
    "windows": "bin/semblance.windows.release.x86_64.dll",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def version_tuple(value):
    component = r"(?:0|[1-9][0-9]*)"
    require(
        isinstance(value, str) and re.fullmatch(rf"{component}(?:\.{component}){{2}}", value),
        f"Expected a stable SemVer version, got {value!r}",
    )
    return tuple(map(int, value.split(".")))


def check_versions(tag=None):
    version_tuple(VERSION)
    require(
        PROJECT["name"] == "tome-ml-semblance"
        and PROJECT["license"] == "Apache-2.0"
        and not PROJECT.get("dependencies")
        and PROJECT["requires-python"] == ">=3.12",
        "Unexpected Python package metadata",
    )
    require(tag is None or tag == TAG, "Tag does not match the package version")


def validate_python(out):
    check_versions()
    info = BASE + ".dist-info/"
    sources = {
        p.relative_to(ROOT / "src").as_posix() for p in (ROOT / "src/semblance").rglob("*.py")
    }
    require(
        {"semblance/__init__.py", "semblance/learning/__init__.py"} <= sources,
        "Missing Python package sources",
    )
    with tarfile.open(out / SDIST) as src, zipfile.ZipFile(out / WHEEL) as wheel:
        for data in (src.extractfile(BASE + "/PKG-INFO").read(), wheel.read(info + "METADATA")):
            meta = message_from_bytes(data)
            require(
                meta["Name"] == PROJECT["name"]
                and meta["Version"] == VERSION
                and meta["License-Expression"] == PROJECT["license"]
                and meta.get_all("License-File") == ["LICENSE"]
                and not meta.get_all("Requires-Dist")
                and meta["Requires-Python"] == ">=3.12",
                "Distribution metadata mismatch",
            )
        require(
            b"Root-Is-Purelib: true" in wheel.read(info + "WHEEL"), "Expected a pure Python wheel"
        )
        wheel_files = {"src/" + name: name for name in sources}
        wheel_files["src/semblance/py.typed"] = "semblance/py.typed"
        wheel_files["LICENSE"] = info + "licenses/LICENSE"
        metadata = ("METADATA", "WHEEL", "RECORD", "top_level.txt")
        expected = [*wheel_files.values(), *(info + name for name in metadata)]
        require(sorted(wheel.namelist()) == sorted(expected), "Unexpected wheel payload")

        inputs = {
            *wheel_files,
            "README.md",
            "DESIGN.md",
            "pyproject.toml",
            "MANIFEST.in",
            "tests/__init__.py",
            "tests/python/__init__.py",
            *(p.relative_to(ROOT).as_posix() for p in (ROOT / "tests/python").glob("test_*.py")),
        }
        generated = ("PKG-INFO", "SOURCES.txt", "dependency_links.txt", "top_level.txt")
        sdist = inputs | {"PKG-INFO", "setup.cfg"}
        sdist.update(f"src/{DIST_NAME}.egg-info/{name}" for name in generated)
        for member in src:
            if member.isdir():
                continue
            name = member.name.removeprefix(BASE + "/")
            require(
                member.isfile() and member.name.startswith(BASE + "/") and name in sdist,
                f"Unexpected sdist file {name}",
            )
            sdist.remove(name)
            if name in inputs:
                data = (ROOT / name).read_bytes()
                require(src.extractfile(member).read() == data, f"Source mismatch: {name}")
                if name in wheel_files:
                    require(wheel.read(wheel_files[name]) == data, f"Wheel mismatch: {name}")
        require(not sdist, f"Missing sdist files: {sorted(sdist)}")


def check_sdk(files, windows):
    library = LIB if windows else "lib/libsemblance.a"
    names = {library if name == LIB else name for name in SDK_FILES.values()}
    require(files.keys() == names and all(files.values()), "Unexpected or missing SDK files")
    require(files[library].startswith(b"!<arch>\n"), "Expected a static library")
    require(files[CONFIG + "LICENSE"] == (ROOT / "LICENSE").read_bytes(), "SDK license mismatch")
    require(files[HEADER] == (ROOT / "native" / HEADER).read_bytes(), "SDK header mismatch")
    require(
        f'set(PACKAGE_VERSION "{VERSION}")'.encode()
        in files[CONFIG + "SemblanceConfigVersion.cmake"],
        "SDK version mismatch",
    )


def read_sdk(prefix, windows):
    files = {}
    for path in prefix.rglob("*"):
        require(not path.is_symlink() and not path.is_junction(), f"Unexpected link in SDK: {path}")
        if path.is_file():
            files[path.relative_to(prefix).as_posix()] = path.read_bytes()
    check_sdk(files, windows)
    return files


def toolchain(build):
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    required = {
        f"CMAKE_PROJECT_VERSION:STATIC={VERSION}",
        "CMAKE_GENERATOR_PLATFORM:INTERNAL=x64",
        "BUILD_TESTING:BOOL=ON",
    }
    require(required.issubset(cache), "Expected the tested Windows x64 build")
    (compiler,) = (build / "CMakeFiles").glob("*/CMakeCXXCompiler.cmake")
    settings = compiler.read_text(encoding="utf-8")
    version = re.search(r'set\(CMAKE_CXX_COMPILER_VERSION "([\d.]+)"', settings)
    generator = next(
        line.split("=", 1)[1] for line in cache if line.startswith("CMAKE_GENERATOR:INTERNAL=")
    )
    require(
        version
        and 'set(CMAKE_CXX_COMPILER_ID "MSVC")' in settings
        and tuple(map(int, version[1].split("."))) >= (19, 43),
        "Expected MSVC 19.43 or newer",
    )
    return dict(
        compiler="MSVC " + version[1],
        cmake=compiler.parent.name,
        generator=generator,
        runtime="MD",
        floatingPoint="precise",
    )


def identity(commit):
    require(re.fullmatch("[0-9a-f]{40}", commit), "Expected a full Git commit")
    return dict(
        project="Semblance",
        version=VERSION,
        commit=commit,
        license="Apache-2.0",
        configuration="sdk",
        buildType="Release",
        platform="windows",
        architecture="x64",
    )


def check_binding(data):
    info = f"{DIST_NAME}_native-{VERSION}.dist-info/"
    binary = "_semblance_native.cp312-win_amd64.pyd"
    with zipfile.ZipFile(io.BytesIO(data)) as wheel:
        require(
            sorted(wheel.namelist())
            == sorted(
                [
                    binary,
                    info + "WHEEL",
                    info + "METADATA",
                    info + "RECORD",
                    info + "licenses/NOTICE",
                ]
            )
            and all(0 < i.file_size <= 128 << 20 for i in wheel.infolist()),
            "Unexpected native wheel payload",
        )
        meta = message_from_bytes(wheel.read(info + "METADATA"))
        tags = message_from_bytes(wheel.read(info + "WHEEL"))
        require(
            meta["Version"] == VERSION
            and meta["Name"] == "tome-ml-semblance-native"
            and tags["Root-Is-Purelib"] == "false"
            and tags.get_all("Tag") == [NATIVE_TAG]
            and wheel.read(binary).startswith(b"MZ")
            and wheel.read(info + "licenses/NOTICE")
            == (ROOT / "native/python/NOTICE").read_bytes(),
            "Incompatible native wheel",
        )


def package_sdk(path, files, binding):
    check_binding(binding)
    check_sdk(files, True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(zipfile.ZipInfo(BUNDLED), binding)
        for name, installed in sorted(SDK_FILES.items()):
            archive.writestr(
                zipfile.ZipInfo(name), files[installed], compress_type=zipfile.ZIP_DEFLATED
            )


def read_archive(path):
    with zipfile.ZipFile(path) as archive:
        require(
            sorted(archive.namelist()) == sorted([*SDK_FILES, BUNDLED])
            and all(0 < i.file_size <= 128 << 20 for i in archive.infolist()),
            "Unexpected SDK archive",
        )
        binding = archive.read(BUNDLED)
        check_binding(binding)
        files = {name: archive.read(name) for name in SDK_FILES}
    check_sdk({installed: files[name] for name, installed in SDK_FILES.items()}, True)
    files[BUNDLED] = binding
    return files


def check_godot(files, commit):
    require(files.keys() == GODOT_FILES | set(LIBRARIES.values()), "Unexpected Godot payload")
    descriptor = (ROOT / "integrations/godot" / DESCRIPTOR).read_bytes()
    require(files[DESCRIPTOR] == descriptor, "Invalid Godot descriptor")
    require(files["LICENSE"] == (ROOT / "LICENSE").read_bytes(), "Godot license mismatch")
    require(digest(files["godot-cpp-LICENSE.md"]) == GODOT_CPP_LICENSE, "Invalid godot-cpp license")
    require(re.fullmatch("[a-f0-9]{40}", commit), "Expected a full Git commit")
    stamp = f"Semblance {VERSION} {commit} Release".encode()
    for platform, path in LIBRARIES.items():
        require(f'{platform}.x86_64 = "./{path}"'.encode() in descriptor, "Wrong Godot library")
        data = files[path]
        if platform == "linux":
            valid = data.startswith(b"\x7fELF\x02\x01") and data[16:20] == b"\x03\x00>\x00"
        else:
            pe = int.from_bytes(data[60:64], "little")
            valid = (
                data.startswith(b"MZ")
                and data[pe : pe + 6] == b"PE\0\0d\x86"
                and pe >= 64
                and len(data) >= pe + 24
                and data[pe + 23] & 0x20
            )
        require(
            valid and stamp in data and b"semblance_init" in data,
            f"Incompatible or stale Godot library: {path}",
        )


def read_godot(path, commit):
    with zipfile.ZipFile(path) as archive:
        expected = [ADDON + name for name in GODOT_FILES | set(LIBRARIES.values())]
        require(
            sorted(archive.namelist()) == sorted(expected)
            and all(0 < item.file_size <= 128 << 20 for item in archive.infolist()),
            "Unexpected Godot archive",
        )
        check_godot({name.removeprefix(ADDON): archive.read(name) for name in expected}, commit)


def package_godot(parts, path, commit):
    files = {}
    for platform, binary in LIBRARIES.items():
        root = parts / f"godot-{platform}" / "addons" / "semblance"
        names = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        require(names == GODOT_FILES | {binary}, f"Unexpected {platform} addon files")
        for name in names:
            require(not (root / name).is_symlink(), f"Unexpected addon link: {name}")
            data = (root / name).read_bytes()
            if name in GODOT_FILES:
                data = data.replace(b"\r\n", b"\n")
            require(files.setdefault(name, data) == data, f"Different addon files: {name}")
    check_godot(files, commit)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in sorted(files.items()):
            archive.writestr(zipfile.ZipInfo(ADDON + name), data, zipfile.ZIP_DEFLATED)
    read_godot(path, commit)


def source_digest():
    """Hash Semblance sources in a stable order with normalized line endings."""
    result = hashlib.sha256()
    files = {}
    paths = [
        ROOT / name
        for name in ("CMakeLists.txt", "pyproject.toml", "LICENSE", "README.md", "native", "src")
    ]
    while paths:
        path = paths.pop()
        require(not path.is_symlink() and not path.is_junction(), f"Unexpected source link: {path}")
        if path.is_dir():
            paths.extend(
                child
                for child in path.iterdir()
                if child.name != "__pycache__" and not child.name.endswith(".egg-info")
            )
        else:
            files[path.relative_to(ROOT).as_posix()] = path
    for name, path in sorted(files.items()):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        result.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    return result.hexdigest()


def release_manifest(out, commit, repository, tools, *, trusted=None, sdk_only=False):
    require(
        re.fullmatch(r"MSVC 19\.\d+\.[\d.]+", tools.get("compiler", ""))
        and int(tools["compiler"].split(".")[1]) >= 43
        and tools.get("generator", "").startswith("Visual Studio ")
        and tools.get("cmake")
        and tools.get("runtime") == "MD"
        and tools.get("floatingPoint") == "precise",
        "Incompatible SDK toolchain",
    )
    assets = {}
    for name in SDK_ASSETS if sdk_only else ASSETS:
        path = out / name
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if trusted is not None:
            require(checksum == trusted["assets"][name]["sha256"], f"Untrusted asset: {name}")
        assets[name] = dict(size=path.stat().st_size, sha256=checksum)
    return dict(identity(commit), repository=repository, assets=assets, toolchain=tools)


def describe(out, commit, repository, tools, *, trusted=None):
    # Windows stages the SDK and wheel separately from the combined addon
    manifest = release_manifest(out, commit, repository, tools, trusted=trusted, sdk_only=True)
    assets = manifest["assets"]
    release = encoded(manifest)
    pins = dict(
        repository=repository,
        version=VERSION,
        revision=commit,
        directory=".",
        sha256=source_digest(),
        wheel=WHEEL,
        sdk=SDK,
        assets=assets,
        toolchain=tools,
        manifestSha256=digest(release),
    )
    pin_bytes = encoded(pins)
    sums = {name: detail["sha256"] for name, detail in assets.items()}
    sums[SDIST] = digest((out / SDIST).read_bytes())
    sums.update({"release.json": pins["manifestSha256"], PINS: digest(pin_bytes)})
    checksums = "".join(f"{sha}  {name}\n" for name, sha in sorted(sums.items())).encode()
    return {"release.json": release, PINS: pin_bytes, "SHA256SUMS": checksums}


def write_release(out, commit, repository, tools):
    for name, data in describe(out, commit, repository, tools).items():
        (out / name).write_bytes(data)


def verify(out, commit, repository, *, pins=None, destination=None):
    trusted = json.loads(pins.read_bytes()) if pins else None
    if pins:
        require(
            trusted["revision"] == commit
            and trusted["repository"] == repository
            and trusted["version"] == VERSION,
            "Untrusted release identity",
        )
    manifest = json.loads((out / "release.json").read_bytes())
    require(
        all(manifest.get(k) == v for k, v in identity(commit).items()),
        "Invalid release.json identity",
    )
    expected = describe(out, commit, repository, manifest["toolchain"], trusted=trusted)
    require(
        {p.name for p in out.iterdir()} == {*SDK_ASSETS, SDIST, *expected}
        and all(p.is_file() and not p.is_symlink() for p in out.iterdir()),
        "Unexpected release files",
    )
    files = read_archive(out / SDK)
    validate_python(out)
    for name, data in expected.items():
        require((out / name).read_bytes() == data, f"Invalid {name}")
    if pins:
        require(
            json.loads(expected[PINS]) == trusted,
            "Pins differ from the trusted copy",
        )
    if destination:
        destination.mkdir(parents=True)
        for name, data in files.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing the release files")
    parser.add_argument("--commit", required=True, help="Expected source commit")
    parser.add_argument(
        "--repository", help="Expected owner/repo (omit for a local build without a remote)"
    )
    parser.add_argument("--godot", type=Path, help="Assemble the two tested platform installs")
    parser.add_argument("--tag", help="Check the tag against the project version")
    parser.add_argument("--pins", type=Path, help="Trusted copy of the release pins")
    parser.add_argument("--extract", type=Path, help="Extract the verified SDK here")
    args = parser.parse_args()
    check_versions(args.tag)
    if args.godot:
        archive = args.directory / GODOT
        package_godot(args.godot, archive, args.commit)
        print(digest(archive.read_bytes()))
        raise SystemExit(0)
    if args.extract and not args.pins:
        parser.error("Use --pins with a trusted file before extraction")
    verify(args.directory, args.commit, args.repository, pins=args.pins, destination=args.extract)
    print("Verified Semblance", VERSION, args.commit)
