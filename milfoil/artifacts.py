"""Materialize generated text files from an inquiry without executing their contents."""

import ast
from hashlib import sha256
import json
import re
import warnings

from pydantic import field_validator

from .manifest import Record, canonical


class Artifact(Record):
    path: str
    content: str

    @field_validator("path")
    @classmethod
    def safe_path(cls, path):
        # Keep names portable, including on case-insensitive checkouts.
        if len(path) > 240:
            raise ValueError("File paths must fit in 240 characters")
        for part in path.split("/"):
            if (not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", part) or part.endswith(".")
                    or re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", part.split(".")[0], re.I)):
                raise ValueError("Use relative file names with letters, digits, underscores, dots and hyphens")
        return path

    @field_validator("content")
    @classmethod
    def text_only(cls, content):
        if "\0" in content or len(content.encode()) > 1024**2:
            raise ValueError("Each generated file must be UTF-8 text up to 1 MiB")
        return content


def validate_files(files: list[Artifact]) -> None:
    paths = {}
    for file in files:
        parts = file.path.split("/")
        for n in range(1, len(parts) + 1):
            name = "/".join(parts[:n])
            key = name.lower()
            if key in paths and (n == len(parts) or paths[key] != name):
                raise ValueError("Use distinct file paths with consistent directory names")
            paths[key] = name if n < len(parts) else None
    if sum(len(file.content.encode()) for file in files) > 4 * 1024**2:
        raise ValueError("Generated files must fit in 4 MiB per turn")


_EXTENSIONS = {"python": "py", "python3": "py", "javascript": "js", "typescript": "ts",
               "shell": "sh", "bash": "sh", "rust": "rs", "markdown": "md", "c++": "cpp",
               "c#": "cs", "ruby": "rb", "text": "txt"}
_FENCE = re.compile(r" {0,3}(```+|~{3,})([^`]*)")


def _fenced(text):
    """Only complete Markdown fences qualify. Preserve original whitespace and line endings."""
    fence = None
    body = []
    for line in text.splitlines(keepends=True):
        match = _FENCE.fullmatch(line.rstrip("\r\n"))
        if fence is None:
            if match:
                fence, info = match.groups()
                language = (info.split() or ["txt"])[0].lower()
        elif match and match[1].startswith(fence) and not match[2].strip():
            extension = _EXTENSIONS.get(language, language)
            yield extension if re.fullmatch("[a-z0-9]{1,10}", extension) else "txt", "".join(body)
            fence = None
            body = []
        else:
            body.append(line)


def _python_source(text):
    if not re.search(r"^(?:class|(?:async\s+)?def)\s+\w+", text, re.M):
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(text)
        return any(isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) for node in tree.body)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return False


def files_for(answer: dict | None, *, legacy_empty=False) -> list[dict]:
    """Recover older answers without changing the saved turn or its digest."""
    if not answer:
        return []
    if "files" in answer and not (legacy_empty and answer["files"] == []):
        files = [Artifact.model_validate(item) for item in answer["files"]]
        validate_files(files)
        return [file.model_dump() for file in files]

    files = []
    source = []
    groups = blocks = 0
    passages = [{"text": answer.get("insight", "")}, *answer.get("elements", []),
                {"text": answer.get("question", "")}]
    for part in passages:
        text = part.get("text", "")
        if part.get("kind") == "text" and _python_source(text):
            source.append(text)
            continue
        if source:
            groups += 1
            name = "generated.py" if groups == 1 else f"generated-{groups:02}.py"
            files.append(dict(path=name, content="\n\n".join(source)))
            source = []
        for extension, content in _fenced(text):
            blocks += 1
            files.append(dict(path=f"block-{blocks:02}.{extension}", content=content))
    return files


def build_folder(document: dict, *, legacy=False) -> dict[str, bytes]:
    """Return one deterministic repository folder for a validated portable inquiry."""
    thread = document["thread"]
    folder = {"inquiry.milfoil": canonical(document).encode()}
    version = document["milfoil_version"]
    title = " ".join(thread["title"].split())[:240]
    lines = ["# Milfoil inquiry", "", f"    {title}", "",
             f"Milfoil {version} · {len(thread['turns'])} turns · `{thread['id']}`", ""]
    if origin := thread.get("origin"):
        action = "Forked" if origin["kind"] == "fork" else "Imported"
        lines += [f"{action} from `{origin['thread']}` at turn {origin['turn']}.", ""]
    lines += ["Open [inquiry.milfoil](inquiry.milfoil) in Milfoil as a new copy.",
              "Run `milfoil verify inquiry.milfoil` to check the saved history.",
              "For trusted calculations, add `--replay` with the recorded version and solvers installed.",
              "", "## Generated files", ""]
    for number, turn in enumerate(thread["turns"], 1):
        # Reconstruct the original folder bytes when verifying a dev7 archive.
        for file in files_for(turn["answer"], legacy_empty=version == "0.1.0.dev7"):
            path = f"turns/{number:04}/files/{file['path']}"
            folder[path] = file["content"].encode()
            lines.append(f"- Turn {number} · [`{file['path']}`]({path})")
    if len(folder) == 1:
        lines.append("No generated files in this inquiry.")
    if not legacy:
        from .world import continuation

        # Reconstruct the original checksums when verifying or extending a dev25/26 folder.
        old = version.partition("+")[0] in ("0.1.0.dev25", "0.1.0.dev26")
        state = continuation(thread, legacy=old)
        folder["research-state.json"] = json.dumps(state, ensure_ascii=False,
                                                   sort_keys=True, allow_nan=False).encode()
        lines += ["", "[Research state](research-state.json) contains the latest completed turn's continuation."]
    lines += ["", "[File checksums](manifest.json) cover the saved inquiry, this page and all generated files.", ""]
    folder["README.md"] = "\n".join(lines).encode()
    manifest = dict(version="milfoil/thread-folder/v1" if legacy else "milfoil/thread-folder/v2",
                    milfoil_version=version, thread=thread["id"],
                    origin=thread.get("origin"), file_id=document["file_id"],
                    files={path: "sha256:" + sha256(data).hexdigest() for path, data in folder.items()})
    folder["manifest.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    return folder
