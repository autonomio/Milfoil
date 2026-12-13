"""Install links to the Codex skills shipped in this wheel."""

import os
from pathlib import Path

import formalgen


def install_skill(name):
    """Keep local edits intact and allow repeated installs from the same environment."""
    if name not in ("solvergen", "world-model"):
        raise ValueError(f"Unknown skill {name!r}")
    source = Path(formalgen.__file__).resolve().parent / "skills" / name
    if not (source / "SKILL.md").is_file() or not (source / "agents/openai.yaml").is_file():
        raise ValueError(f"This SolverGen installation is missing the {name} skill")
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    target = home / "skills" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.resolve() != source:
        target.symlink_to(source, target_is_directory=True)
    return target
