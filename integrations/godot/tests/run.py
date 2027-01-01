import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOWS = sys.platform == "win32"
PLATFORM = "windows" if WINDOWS else "linux"
SCENE = ("project.godot", "runtime.gd", "runtime.tscn")


def run(*args, cwd, standalone=False):
    print(cwd.name, *args, flush=True)
    env = os.environ.copy()
    if standalone:
        for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            env.pop(key, None)
        env["PATH"] = str(Path(env["SYSTEMROOT"]) / "System32") if WINDOWS else "/usr/bin:/bin"
    try:
        result = subprocess.run(
            args,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(f"Timed out: {exc.cmd}\n{exc.stdout}") from exc
    print(result.stdout, end="")
    code = result.returncode
    if code:
        reason = f"signal {-code}" if code < 0 else f"exit {code} ({code:#x})"
        raise SystemExit(f"{args[0]} failed with {reason}")
    if any(msg in result.stdout for msg in ("ERROR:", "leaked at exit", "still in use", "CRASH:")):
        raise SystemExit(f"{args[0]} reported an error or leaked resources")
    return result.stdout


def exercise(program, folder, mode):
    output = run(
        program, "--headless", "--quit-after", "2", cwd=folder, standalone=mode != "editor"
    )
    counts = re.findall(rf"^Semblance checks passed {mode} (\d+)$", output, re.MULTILINE)
    if counts != ["1296"]:
        raise SystemExit(f"Incomplete {mode} checks: {counts}")


def exercise_guide(editor, project):
    guide = (HERE.parent / "README.md").read_text(encoding="utf-8")
    examples = re.findall(r"^```gdscript\n(.*?)^```$", guide, re.MULTILINE | re.DOTALL)
    if not examples:
        raise SystemExit("Missing GDScript examples")
    script = project.parent / "guide.gd"
    body = "\n".join(examples) + 'print("Semblance guide passed")\n'
    script.write_text(
        "extends MainLoop\n\nfunc _initialize():\n" + textwrap.indent(body, "    "),
        encoding="utf-8",
    )
    output = run(editor, "--headless", "--quit-after", "1", "--script", script, cwd=project)
    if "Semblance guide passed" not in output.splitlines():
        raise SystemExit("Incomplete GDScript examples")


def export(editor, project, templates):
    platform = "Windows Desktop" if WINDOWS else "Linux"
    suffix = ".exe" if WINDOWS else ".x86_64"
    with zipfile.ZipFile(templates) as archive:
        version = archive.read("templates/version.txt").decode().strip()
        if version != "4.7.2.stable":
            raise SystemExit(f"Unexpected export templates: {version}")
        print("Exporting", platform, version)
        for mode in ("debug", "release"):
            name = f"windows_{mode}_x86_64.exe" if WINDOWS else f"linux_{mode}.x86_64"
            template = Path(archive.extract("templates/" + name, project.parent))
            template.chmod(0o755)
            (project / "export_presets.cfg").write_text(
                f'''[preset.0]
name="Desktop"
platform="{platform}"
runnable=true
export_filter="all_resources"
include_filter="*.txt,*.bin"
exclude_filter=""

[preset.0.options]
custom_template/{mode}="{template.as_posix()}"
binary_format/architecture="x86_64"
debug/export_console_wrapper=0
application/modify_resources=false
''',
                encoding="utf-8",
            )
            output = project.parent / mode
            output.mkdir()
            program = output / ("check" + suffix)
            run(editor, "--headless", "--export-" + mode, "Desktop", program, cwd=project)
            binary = f"semblance.{PLATFORM}.release.x86_64" + (".dll" if WINDOWS else ".so")
            (library,) = output.rglob(binary)
            if library.read_bytes() != (project / "addons/semblance/bin" / binary).read_bytes():
                raise SystemExit("Exported library differs from the installed addon")
    shutil.rmtree(project)
    with tempfile.TemporaryDirectory(prefix="Relocated exports ") as destination:
        for mode in ("debug", "release"):
            folder = Path(shutil.move(project.parent / mode, Path(destination) / mode))
            exercise(folder / ("check" + suffix), folder, mode)


def verify(args, root):
    editor = args.editor.resolve()
    version = run(editor, "--version", cwd=root).strip()
    print(PLATFORM, version)
    if not re.match(r"4\.7(?:\.\d+)?\.stable\.official\.", version):
        raise SystemExit("Expected an official standard Godot 4.7 editor")
    project = root / "First project"
    project.mkdir()
    for name in SCENE:
        shutil.copy(HERE / name, project)
    settings = (project / "project.godot").read_bytes()
    if args.install:
        cmake, build, config = args.install
        run(
            cmake,
            "--install",
            build,
            "--config",
            config,
            "--component",
            "godot",
            "--prefix",
            project,
            cwd=root,
        )
        fixtures = root / "fixtures"
        fixtures.mkdir()
        data = run(args.reference.resolve(), cwd=fixtures)
        (fixtures / "reference.txt").write_text(data, encoding="utf-8", newline="\n")
        stage = Path(build) / "stage"
        shutil.copytree(fixtures, stage / "fixtures", dirs_exist_ok=True)
        shutil.copytree(project / "addons", stage / "addons", dirs_exist_ok=True)
    else:
        fixtures = args.reference
        if hashlib.sha256(args.archive.read_bytes()).hexdigest() != args.digest:
            raise SystemExit("Unexpected addon digest")
        with zipfile.ZipFile(args.archive) as archive:
            archive.extractall(project)
    shutil.copytree(fixtures, project, dirs_exist_ok=True)
    if (project / ".godot").exists() or (project / "project.godot").read_bytes() != settings:
        raise SystemExit("Installation modified the project")
    run(editor, "--headless", "--import", cwd=project)
    exercise_guide(editor, project)
    exercise(editor, project, "editor")
    project = project.rename(root / "Relocated project")
    run(editor, "--headless", "--editor", "--quit", cwd=project)
    exercise(editor, project, "editor")
    shutil.rmtree(project / ".godot")
    run(editor, "--headless", "--import", cwd=project)
    exercise(editor, project, "editor")
    if args.install:
        return

    clean = root / "Clean checkout"
    shutil.copytree(project, clean, ignore=shutil.ignore_patterns(".godot"))
    shutil.rmtree(project)
    run(editor, "--headless", "--editor", "--quit", cwd=clean)
    exercise(editor, clean, "editor")
    with zipfile.ZipFile(args.archive) as archive:
        archive.extractall(clean)
    run(editor, "--headless", "--editor", "--quit", cwd=clean)
    exercise(editor, clean, "editor")
    if args.templates:
        if not version.startswith("4.7.2."):
            raise SystemExit("Editor and export templates must match")
        export(editor, clean, args.templates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("editor", type=Path)
    parser.add_argument("reference", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--install", nargs=3, metavar=("CMAKE", "BUILD", "CONFIG"))
    mode.add_argument("--archive", type=Path)
    parser.add_argument("--digest")
    parser.add_argument("--templates", type=Path)
    with tempfile.TemporaryDirectory(prefix="Semblance test ") as temp:
        verify(parser.parse_args(), Path(temp))
