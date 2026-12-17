"""Install Milfoil from main with the production runtime. Optional per-user macOS timer."""

import argparse
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path.home() / ".local/share/milfoil"
REPO = "https://github.com/autonomio/Milfoil.git"
LABEL = "io.autonom.milfoil.sync"


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def installed_cli():
    return Path(output("uv", "tool", "dir", "--bin")) / "milfoil"


def install(source, commit):
    versions = dict(re.findall(r"^ARG (\w+)_VERSION=([\d.]+)$", (source / "Dockerfile").read_text(), re.M))
    python = versions["PYTHON"]
    if subprocess.run(["uv", "python", "find", python], stdout=subprocess.DEVNULL).returncode:
        subprocess.check_call(["uvx", "--from", "uv", "uv", "python", "install", "--no-bin", python])
    interpreter = output("uv", "python", "find", python)
    runtime = ROOT / "runtime"
    packages = [f"@openai/codex@{versions['CODEX']}", f"@anthropic-ai/claude-code@{versions['CLAUDE']}"]
    subprocess.check_call(["npm", "install", "--prefix", runtime, "--include=optional",
                           "--no-fund", "--no-audit", *packages])
    for name in ("codex", "claude"):
        if versions[name.upper()] not in output(runtime / "node_modules/.bin" / name, "--version").split():
            raise RuntimeError(f"Unexpected {name} version")

    release = ROOT / "releases" / commit[:12]
    release.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["uv", "build", "--quiet", "--wheel", "--python", interpreter, "--out-dir", release, source])
    wheel, = release.glob("milfoil-*.whl")
    subprocess.check_call(["uv", "tool", "install", "--force", "--python", interpreter,
                           "--constraints", source / "constraints.txt", f"{wheel}[solvers]"])
    cli = installed_cli()
    if output(cli, "--version") != "Milfoil " + wheel.name.split("-")[1]:
        raise RuntimeError("The installed version differs from the built wheel")
    subprocess.check_call([cli, "--install-skill"])
    if (ROOT / "sync_local.py").exists():
        temp = ROOT / "sync_local.new"
        shutil.copyfile(source / "scripts/sync_local.py", temp)
        temp.replace(ROOT / "sync_local.py")
    (ROOT / "installed-main").write_text(commit + "\n")


def sync():
    # Never pull into a developer's working tree or build from an unmerged branch.
    commit = output("git", "ls-remote", "--exit-code", REPO, "refs/heads/main").split()[0]
    marker = ROOT / "installed-main"
    if marker.is_file() and marker.read_text().strip() == commit and installed_cli().is_file():
        return
    with TemporaryDirectory() as folder:
        source = Path(folder) / "Milfoil"
        subprocess.check_call(["git", "clone", "--quiet", "--depth=1", "--branch=main", REPO, source])
        install(source, output("git", "-C", source, "rev-parse", "HEAD"))


def schedule(enable):
    if sys.platform != "darwin":
        raise SystemExit("Use the one-shot sync on this platform.")
    domain = f"gui/{os.getuid()}"
    plist = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")
    if plist.exists():
        subprocess.run(["launchctl", "bootout", domain, plist], stderr=subprocess.DEVNULL)
        plist.unlink()
    if not enable:
        return
    script = ROOT / "sync_local.py"
    if Path(__file__).resolve() != script:
        shutil.copyfile(__file__, script)
    paths = []
    for cmd in ("uv", "npm", "node", "rustc", "git"):
        binary = shutil.which(cmd)
        if not binary:
            raise SystemExit(f"Install {cmd} before enabling automatic updates.")
        paths.append(str(Path(binary).parent))
    log = str(ROOT / "sync.log")
    job = dict(Label=LABEL, ProgramArguments=[sys.executable, str(script)], RunAtLoad=True, StartInterval=300,
               EnvironmentVariables=dict(PATH=":".join([*paths, "/usr/bin", "/bin", "/usr/sbin", "/sbin"])),
               StandardOutPath=log, StandardErrorPath=log)
    plist.parent.mkdir(parents=True, exist_ok=True)
    plist.write_bytes(plistlib.dumps(job))
    subprocess.check_call(["launchctl", "bootstrap", domain, plist])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--enable", action="store_true", help="Sync now and every five minutes on macOS")
    actions.add_argument("--disable", action="store_true", help="Stop automatic updates")
    args = parser.parse_args()
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.enable or args.disable:
        schedule(args.enable)
    else:
        sync()
