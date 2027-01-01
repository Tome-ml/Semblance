"""Build and test Semblance without changing the active Python environment."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import artifacts as art

ROOT = art.ROOT
WINDOWS = os.name == "nt"


def run(*command, cwd=ROOT, capture=False):
    return subprocess.run(
        command, cwd=cwd, check=True, text=True, stdout=subprocess.PIPE if capture else None
    ).stdout


def git(*args):
    return run("git", *args, capture=True).strip()


def revision():
    commit = git("rev-parse", "--verify", "HEAD")
    if git("rev-parse", "--show-prefix") or git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Packaging requires a clean standalone Git checkout")
    if os.environ.get("GITHUB_SHA", commit) != commit:
        raise ValueError("Checkout differs from the requested Actions commit")
    return commit


def workspace(base, clean):
    folder = base.resolve() / "semblance-build"
    marker = folder / ".owner"
    if folder.is_symlink() or folder.is_junction() or ROOT.is_relative_to(folder):
        raise ValueError(f"Unsafe build directory: {folder}")
    if folder.exists():
        if (
            marker.is_symlink()
            or not marker.is_file()
            or marker.read_text(encoding="utf-8") != str(ROOT)
        ):
            raise ValueError(f"Refusing to use an unrelated build directory: {folder}")
        if not clean:
            return folder
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    marker.write_text(str(ROOT), encoding="utf-8")
    return folder


def find_cmake(given):
    cmake = shutil.which(given or "cmake")
    if not given and not cmake and WINDOWS:
        vs = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        if vs.is_file():
            path = run(
                vs,
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.CMake.Project",
                "-find",
                "Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe",
                capture=True,
            )
            cmake = path.strip()
    if not cmake:
        raise ValueError("CMake 3.22+ is required. Specify --cmake or add it to PATH")
    return Path(cmake).absolute()


def environment(path):
    venv.create(path, with_pip=False)
    return path / ("Scripts/python.exe" if WINDOWS else "bin/python")


def pip(python, *args, cwd=ROOT):
    run(
        sys.executable,
        "-I",
        "-m",
        "pip",
        "--disable-pip-version-check",
        "--python",
        python,
        *args,
        cwd=cwd,
    )


def check_wheel(python, outside, backend):
    run(python, "-I", "consumer/check.py", art.VERSION, backend, cwd=outside)
    run(python, "-I", "-m", "unittest", "discover", "-s", ROOT / "tests/python", cwd=outside)
    run(python, "-I", ROOT / "tests/packaging/test_tools.py", cwd=outside)


def python_build(work, stage, outside):
    builder = environment(work / "builder")
    pip(
        builder,
        "install",
        "build==1.2.2.post1",
        "setuptools==80.9.0",
        "wheel==0.45.1",
        "packaging==25.0",
        "pyproject-hooks==1.2.0",
        "colorama==0.4.6; sys_platform == 'win32'",
    )
    run(builder, "-I", "-m", "build", "--no-isolation", "--outdir", stage)
    art.validate_python(stage)
    installed = environment(outside / "wheel only")
    pip(installed, "install", "--no-index", "--no-deps", stage / art.WHEEL, cwd=outside)
    pip(installed, "check", cwd=outside)
    check_wheel(installed, outside, "python")
    run(installed, "-I", ROOT / "tests/packaging/test_artifacts.py", cwd=outside)
    return installed


def build_binding(python, outside, generator):
    folder = outside / "native wheel"
    if WINDOWS:
        os.environ["CMAKE_GENERATOR"] = generator or "Visual Studio 17 2022"
        os.environ["CMAKE_GENERATOR_PLATFORM"] = "x64"
    elif "CXX" not in os.environ:
        os.environ["CXX"] = "c++"
    pip(python, "wheel", "--no-deps", "--wheel-dir", folder, ROOT / "native/python", cwd=outside)
    (wheel,) = folder.glob("*.whl")
    pip(python, "install", "--no-index", "--no-deps", wheel, cwd=outside)
    check_wheel(python, outside, "native")
    return wheel


def test_project(ctest, build, expected, *, only=None):
    args = [ctest, "--test-dir", build, "-C", "Release"]
    listing = json.loads(run(*args, "--show-only=json-v1", capture=True))
    enabled = [
        test["name"]
        for test in listing["tests"]
        if not any(p["name"] == "DISABLED" and p["value"] for p in test["properties"])
    ]
    if sorted(enabled) != sorted(expected):
        raise ValueError(f"Expected CTest tests: {sorted(expected)}")
    if only:
        args.extend(["-R", f"^{only}$"])
    run(*args, "--no-tests=error", "--output-on-failure", "--verbose")


def native_build(args, build, prefix, python):
    flags = (
        ["-DBUILD_TESTING=ON", f"-DPython3_EXECUTABLE={python}"]
        if python
        else ["-DBUILD_TESTING=OFF"]
    )
    run(args.cmake, "-S", ROOT, "-B", build, *args.configure, *flags)
    run(args.cmake, "--build", build, "--config", "Release", "--parallel", "3")
    if python:
        test_project(args.ctest, build, {"state", "reference"})
    run(args.cmake, "--install", build, "--config", "Release", "--prefix", prefix)
    files = art.read_sdk(prefix, WINDOWS)
    if WINDOWS and args.package:
        art.require(
            os.fsencode(build.resolve()).lower() not in files[art.LIB].lower(),
            "The SDK library contains its local build directory",
        )
    return files


def consumer(args, outside, prefix):
    for name, version in (
        ("unversioned", ""),
        ("exact", art.VERSION),
        ("wrong", art.VERSION + ".1"),
    ):
        build = outside / name
        cmd = [
            args.cmake,
            "-S",
            outside / "consumer",
            "-B",
            build,
            *args.configure,
            f"-DCMAKE_PREFIX_PATH={prefix}",
        ]
        if version:
            cmd.append(f"-DEXACT_VERSION={version}")
        if name == "wrong":
            result = subprocess.run(
                cmd, cwd=outside, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            if (
                not result.returncode
                or "SemblanceConfig.cmake" not in result.stdout
                or version not in result.stdout
            ):
                raise ValueError("Expected incorrect SDK version to be rejected\n" + result.stdout)
            print("CMake rejected incompatible version", version)
            continue
        run(*cmd, cwd=outside)
        run(args.cmake, "--build", build, "--config", "Release", cwd=outside)
        art.require(
            (build / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes(),
            "SDK license mismatch",
        )
        test_project(args.ctest, build, {"consumer"})


def copy_outputs(files, out):
    outputs = {out / file.name: file for file in files}
    if (out / "release.json").exists() and (out / art.SDK) not in outputs:
        raise ValueError("Choose another --dist-dir to preserve the existing Windows release")
    out.mkdir(exist_ok=True, parents=True)
    for target in outputs:
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"Unexpected output path: {target}")
    for target, file in outputs.items():
        shutil.copyfile(file, target)
        print("Built", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--native-only", action="store_true", help="Skip the Python build and parity tests"
    )
    mode.add_argument("--python-only", action="store_true", help="Build and test only Python")
    parser.add_argument(
        "--clean", action="store_true", help="Recreate this checkout's semblance-build folder"
    )
    parser.add_argument(
        "--bindings", action="store_true", help="Also build and test the optional CPython wheel"
    )
    parser.add_argument(
        "--test", action="store_true", help="Test SDK parity (automatic with both interfaces)"
    )
    parser.add_argument(
        "--package", action="store_true", help="Stage versioned artifacts from a clean commit"
    )
    parser.add_argument("--check-tag", help="Only check this tag against the package version")
    parser.add_argument(
        "--build-dir", type=Path, default=ROOT / "build", help="Parent of the build workspace"
    )
    parser.add_argument(
        "--dist-dir", type=Path, help="Override the Python or release output directory"
    )
    parser.add_argument("--install-prefix", type=Path, help="SDK installation directory")
    parser.add_argument("--cmake", help="Path to the CMake executable")
    parser.add_argument("--generator", help="CMake generator for the SDK and bindings")
    args = parser.parse_args()
    if args.bindings and (args.native_only or args.python_only):
        parser.error("--bindings requires both interfaces")
    if args.native_only and (args.test or args.package):
        parser.error(
            "The tested SDK needs the wheel. Omit --native-only to test or package both interfaces"
        )
    if args.python_only and args.install_prefix:
        parser.error("--install-prefix requires a native build")
    if sys.version_info < (3, 12):
        parser.error("Use Python 3.12 or later")
    for key in (
        "SEMBLANCE_BACKEND",
        "PYTHONPATH",
        "PYTHONHOME",
        "Semblance_DIR",
        "Semblance_ROOT",
        "SEMBLANCE_ROOT",
        "CMAKE_PREFIX_PATH",
    ):
        os.environ.pop(key, None)
    if args.check_tag is not None:
        art.check_versions(args.check_tag)
        return
    art.check_versions()
    commit = revision() if args.package else None
    if commit:
        os.environ["SOURCE_DATE_EPOCH"] = git("show", "-s", "--format=%ct", commit)
    work = workspace(args.build_dir, args.clean)
    if not args.python_only:
        args.cmake = find_cmake(args.cmake)
        args.ctest = args.cmake.with_name("ctest" + args.cmake.suffix)
        args.configure = ["-G", args.generator] if args.generator else []
        args.configure += ["-A", "x64"] if WINDOWS else ["-DCMAKE_BUILD_TYPE=Release"]
    with tempfile.TemporaryDirectory(prefix="Semblance test ") as tmp:
        outside = Path(tmp).resolve()
        if outside.is_relative_to(ROOT):
            raise ValueError("Use a temporary directory outside the checkout")
        shutil.copytree(ROOT / "tests/consumer", outside / "consumer")
        stage = outside / "packages"
        python = None if args.native_only else python_build(work, stage, outside)
        if not args.python_only:
            build = work / ("native" if python else "native-only")
            sdk = outside / "original sdk"
            files = native_build(args, build, sdk, python)
            moved = outside / "relocated sdk"
            if args.bindings or (WINDOWS and commit):
                binding = build_binding(python, outside, args.generator)
                test_project(args.ctest, build, {"state", "reference"}, only="reference")
            if WINDOWS and commit:
                art.require(
                    binding.name == art.NATIVE_WHEEL, "Windows releases require CPython 3.12 x64"
                )
                art.package_sdk(stage / art.SDK, files, binding.read_bytes())
                repository = os.environ.get("GITHUB_REPOSITORY")
                art.write_release(stage, commit, repository, art.toolchain(build))
                art.verify(stage, commit, repository, destination=moved)
                moved /= art.SDK_ROOT
            else:
                sdk.rename(moved)
            consumer(args, outside, moved)
            prefix = args.install_prefix.resolve() if args.install_prefix else work / "sdk"
            run(args.cmake, "--install", build, "--config", "Release", "--prefix", prefix)
            for name, data in files.items():
                art.require((prefix / name).read_bytes() == data, f"Installed file differs: {name}")
        if commit and revision() != commit:
            raise ValueError("Checkout changed during packaging")
        if python:
            default = ROOT / "dist" if args.package else work / "python"
            copy_outputs(stage.iterdir(), (args.dist_dir or default).resolve())
            if args.bindings and not args.package:
                copy_outputs([binding], work / "bindings")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(exc, file=sys.stderr)
        sys.exit(exc.returncode)
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
