import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run(*args, cwd):
    result = subprocess.run(
        args,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    print(result.stdout, end="")
    result.check_returncode()
    if any(message in result.stdout for message in ("ERROR:", "leaked at exit", "still in use")):
        raise SystemExit("Godot reported an error or leaked resources")
    return result.stdout


cmake, build, config, godot, reference = sys.argv[1:]
with tempfile.TemporaryDirectory() as tmp:
    project = Path(tmp)
    for name in ("project.godot", "runtime.gd"):
        shutil.copy(Path(__file__).with_name(name), project)
    run(
        cmake,
        "--install",
        build,
        "--config",
        config,
        "--component",
        "godot",
        "--prefix",
        tmp,
        cwd=tmp,
    )
    (project / "reference.txt").write_text(run(reference, cwd=tmp), encoding="utf-8", newline="\n")
    run(godot, "--headless", "--import", cwd=tmp)
    output = run(godot, "--headless", "--script", "res://runtime.gd", "--quit-after", "2", cwd=tmp)
    if "Semblance checks passed" not in output.splitlines():
        raise SystemExit("Godot tests did not finish")
