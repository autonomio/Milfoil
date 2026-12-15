"""Commit portable research folders to one pinned private GitHub repository."""

from base64 import b64decode, b64encode
from hashlib import sha1
import json
import re
import subprocess
from urllib.parse import quote

from .manifest import canonical, unique


def _api(path, method="GET", **body):
    args = ["gh", "api", "--hostname", "github.com", "--method", method, path]
    data = None
    if body:
        args += ["--input", "-"]
        data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    try:
        # Keep research content off the command line and out of error reports.
        result = subprocess.run(args, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=45, check=True)
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise RuntimeError("GitHub request failed. Check gh authentication and repository access, then retry.") from None


def _repository(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[\w-][\w.-]{0,99}", name, re.ASCII):
        raise RuntimeError("Use a GitHub repository name in owner/repository form.")
    repo = _api(f"repos/{name}")
    if (not isinstance(repo, dict) or type(repo.get("id")) is not int or repo["id"] <= 0
            or str(repo.get("full_name")).lower() != name.lower() or repo.get("private") is not True
            or repo.get("visibility") != "private" or repo.get("archived") or repo.get("disabled")
            or not isinstance(repo.get("permissions"), dict) or repo["permissions"].get("push") is not True):
        raise RuntimeError("Milfoil requires write access to the named private repository.")
    return repo


def resolve(name: str) -> int:
    return _repository(name)["id"]


def _blob_id(data):
    obj = sha1(f"blob {len(data)}\0".encode(), usedforsecurity=False)
    obj.update(data)
    return obj.hexdigest()


def _previous(root, sha, incoming):
    """Accept an exact history prefix, including any checks on an unfinished turn."""
    from .artifacts import build_folder
    from .portable import unpack

    blob = _api(f"{root}/git/blobs/{sha}")
    raw = b64decode(blob["content"])
    if blob["encoding"] != "base64" or _blob_id(raw) != sha:
        raise RuntimeError("GitHub returned an invalid inquiry blob.")
    document = json.loads(raw, object_pairs_hook=unique)
    old = unpack(document)[0]
    turns = incoming["turns"]
    if (old["id"] != incoming["id"] or old.get("origin") != incoming.get("origin")
            or len(old["turns"]) > len(turns)):
        raise RuntimeError("The repository contains a newer or different inquiry.")
    for prior, current in zip(old["turns"], turns):
        if prior["answer"] is None:
            current = current | dict(answer=None, checks=current["checks"][:len(prior["checks"])])
            if "sources" in prior:
                current["sources"] = current.get("sources", [])[:len(prior["sources"])]
            else:
                current.pop("sources", None)
            for key in ("id", "formulation", "limits", "no_run", "replayed"):
                if key not in prior:
                    current.pop(key, None)
        if canonical(current) != canonical(prior):
            raise RuntimeError("The repository contains different turns. Its history was preserved.")
    return build_folder(document)


def _changes(root, entries, key, files):
    from .portable import unpack

    thread = unpack(json.loads(files["inquiry.milfoil"], object_pairs_hook=unique))[0]
    if not re.fullmatch("[a-f0-9]{24}", key) or thread["id"] != key:
        raise RuntimeError("The inquiry ID does not match the repository folder.")
    prefix = f"threads/{key}/"
    previous = None
    for path, data in files.items():
        name = prefix + path
        parts = name.split("/")
        if ("\\" in path or any(not p or p.startswith(".") for p in parts)
                or any(entries.get("/".join(parts[:i]), {}).get("type", "tree") != "tree"
                       for i in range(1, len(parts)))):
            raise RuntimeError("Invalid or conflicting inquiry file path.")
        entry = entries.get(name)
        if entry:
            if entry["mode"] != "100644" or entry["type"] != "blob":
                raise RuntimeError("An inquiry file conflicts with a repository entry.")
            if _blob_id(data) == entry["sha"]:
                continue
            if previous is None:
                saved = entries[prefix + "inquiry.milfoil"]
                previous = _previous(root, saved["sha"], thread)
            if path not in previous or _blob_id(previous[path]) != entry["sha"]:
                raise RuntimeError("An inquiry file was edited in GitHub. Its changes were preserved.")
        yield dict(path=name, type="blob", mode="100644", content=data)


def _tree(root, base, changes, confirm):
    # Use one tree request for small updates. Large files go through Git's
    # blob endpoint first and are referenced by their verified object IDs.
    budget = 6 * 1024**2
    for item in changes:
        data = item["content"]
        if len(data) > 100 * 1024**2:
            raise RuntimeError("A file exceeds GitHub's 100 MiB Git blob limit.")
        text = data.decode()
        size = len(json.dumps(text, ensure_ascii=False).encode()) if len(data) <= budget else len(data)
        if size <= budget:
            item["content"] = text
            budget -= size
        else:
            confirm()
            sha = _api(f"{root}/git/blobs", "POST", encoding="base64", content=b64encode(data).decode())["sha"]
            if sha != _blob_id(data):
                raise RuntimeError("GitHub did not store the file intact. Sync stopped.")
            item.pop("content")
            item["sha"] = sha
    confirm()
    return _api(f"{root}/git/trees", "POST", base_tree=base, tree=changes)["sha"]


def publish(name: str, repo_id: int, folders: dict[str, dict[str, bytes]]) -> str:
    """Append one fast-forward commit or return the existing tip if nothing changed."""
    repo = _repository(name)
    if type(repo_id) is not int or repo["id"] != repo_id:
        raise RuntimeError("The private repository ID changed. Sync stopped.")
    root = f"repositories/{repo_id}"
    branch = repo.get("default_branch")
    if not branch:
        raise RuntimeError("Initialize the private repository before syncing.")

    def confirm():
        current = _repository(name)
        if current["id"] != repo_id or current["default_branch"] != branch:
            raise RuntimeError("The private repository or its default branch changed. Sync stopped.")

    try:
        head = _api(f"{root}/branches/{quote(branch, safe='')}")["commit"]
        base = head["commit"]["tree"]["sha"]
        result = _api(f"{root}/git/trees/{base}?recursive=1")
        if result["truncated"] is not False:
            raise RuntimeError("GitHub returned an incomplete file listing. Sync stopped.")
        entries = {item["path"]: item for item in result["tree"]}
        changes = [item for key, files in folders.items() for item in _changes(root, entries, key, files)]
        if not changes:
            return head["sha"]
        tree = _tree(root, base, changes, confirm)
        if tree == base:
            return head["sha"]
        commit = _api(f"{root}/git/commits", "POST", message="Save Milfoil inquiries",
                      tree=tree, parents=[head["sha"]])["sha"]
        confirm()
        ref = _api(f"{root}/git/refs/heads/{quote(branch)}", "PATCH", sha=commit, force=False)
        if ref["object"]["sha"] != commit:
            raise RuntimeError("Could not confirm the new GitHub commit.")
        return commit
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError, OverflowError):
        raise RuntimeError("Invalid inquiry data or unexpected GitHub response. Sync stopped.") from None
