"""Commit portable research folders to one pinned private GitHub repository."""

from base64 import b64decode, b64encode
from hashlib import sha1
from http.client import HTTPSConnection, HTTPException
import json
import re
import subprocess
from urllib.parse import quote

from .manifest import canonical, unique


class NotFound(RuntimeError):
    """GitHub also hides private repositories that the caller cannot see."""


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
    except subprocess.CalledProcessError as error:
        try:
            response = json.loads(error.stdout or b"{}")
        except ValueError:
            response = {}
        if isinstance(response, dict) and str(response.get("status")) == "404":
            raise NotFound("Repository not found or inaccessible.") from None
        raise RuntimeError("GitHub request failed. Check gh authentication and repository access, then retry.") from None
    except (OSError, ValueError, subprocess.SubprocessError):
        raise RuntimeError("GitHub request failed. Check gh authentication and repository access, then retry.") from None


def client(token):
    """Hosted requests use only this member's credentials, without redirects or CLI fallback."""
    if not isinstance(token, str) or not re.fullmatch(r"[a-zA-Z0-9_]{10,512}", token):
        raise ValueError("Provide a GitHub access token.")

    def request(path, method="GET", **body):
        connection = HTTPSConnection("api.github.com", timeout=45)
        try:
            connection.request(method, "/" + path, json.dumps(body).encode() if body else None, headers={
                "Authorization": "Bearer " + token, "User-Agent": "Milfoil", "Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status == 404:
                raise NotFound("Repository not found or inaccessible.")
            if not 200 <= response.status < 300:
                raise RuntimeError("GitHub rejected the request. Check token permissions and repository access.")
            return json.loads(response.read())
        except (HTTPException, OSError, ValueError):
            raise RuntimeError("Could not reach GitHub. Try again.") from None
        finally:
            connection.close()

    return request


def _repository(name, api=None):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[\w-][\w.-]{0,99}", name, re.ASCII):
        raise RuntimeError("Use a GitHub repository name in owner/repository form.")
    repo = (api or _api)(f"repos/{name}")
    if (not isinstance(repo, dict) or type(repo.get("id")) is not int or repo["id"] <= 0
            or str(repo.get("full_name")).lower() != name.lower() or repo.get("private") is not True
            or repo.get("visibility") != "private" or repo.get("archived") or repo.get("disabled")
            or not isinstance(repo.get("permissions"), dict) or repo["permissions"].get("push") is not True):
        raise RuntimeError("Milfoil requires write access to the named private repository.")
    return repo


def resolve(name: str) -> int:
    return _repository(name)["id"]


def inspect(name, api):
    try:
        repo = _repository(name, api)
    except NotFound:
        return None
    if not repo.get("default_branch"):
        raise ValueError("Initialize the private repository with a README first.")
    if repo.get("size") == 0:
        try:
            api(f"repositories/{repo['id']}/branches/{quote(repo['default_branch'], safe='')}")
        except NotFound:
            raise ValueError("Initialize the private repository with a README first.") from None
    return repo["id"]


def create(name, api):
    """Only invoked after explicit confirmation. Never adopt a concurrently created repository."""
    if inspect(name, api) is not None:
        raise ValueError("The repository now exists. Check it again before connecting.")
    owner, slug = name.split("/")
    personal = api("user")["login"].lower() == owner.lower()
    path = "user/repos" if personal else f"orgs/{owner}/repos"
    created = api(path, "POST", name=slug, private=True, auto_init=True)
    if (created.get("private") is not True or type(created.get("id")) is not int
            or created["id"] != inspect(name, api)):
        raise ValueError("Could not verify the new private repository. Check it again.")
    return created["id"]


def _blob_id(data):
    obj = sha1(f"blob {len(data)}\0".encode(), usedforsecurity=False)
    obj.update(data)
    return obj.hexdigest()


def _previous(root, sha, incoming, api, legacy):
    """Accept an exact history prefix, including any checks on an unfinished turn."""
    from .artifacts import build_folder
    from .portable import unpack

    blob = api(f"{root}/git/blobs/{sha}")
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
            if "justifications" in prior:
                current["justifications"] = current.get("justifications", [])[:len(prior["justifications"])]
            if "pauses" in prior:
                # A pause that waited then may have been answered since.
                current["pauses"] = [now if before["accepted"] or before["reply"] else
                                     now | {k: before[k] for k in ("accepted", "reply")}
                                     for before, now in zip(prior["pauses"], current.get("pauses", []))]
            for key in ("id", "formulation", "limits", "broken", "no_run", "replayed", "justifications", "follow_up", "pauses"):
                if key not in prior:
                    current.pop(key, None)
        if canonical(current) != canonical(prior):
            raise RuntimeError("The repository contains different turns. Its history was preserved.")
    return build_folder(document, legacy=legacy)


def _changes(root, entries, key, files, api):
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
                previous = _previous(root, saved["sha"], thread, api, prefix + "research-state.json" not in entries)
            if path not in previous or _blob_id(previous[path]) != entry["sha"]:
                raise RuntimeError("An inquiry file was edited in GitHub. Its changes were preserved.")
        yield dict(path=name, type="blob", mode="100644", content=data)


def _removals(entries):
    """Every file in a deleted inquiry's folder. Earlier commits keep them."""
    for path, entry in entries.items():
        if entry["type"] == "tree":
            continue
        if entry["type"] != "blob":
            raise RuntimeError("A deleted inquiry's folder holds an entry Milfoil cannot remove.")
        yield dict(path=path, type="blob", mode=entry["mode"], sha=None)


def _tree(root, base, changes, confirm, api=None):
    # Use one tree request for small updates. Large files go through Git's
    # blob endpoint first and are referenced by their verified object IDs.
    api = api or _api
    budget = 6 * 1024**2
    for item in changes:
        if "content" not in item:
            continue  # A removal carries no content.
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
            sha = api(f"{root}/git/blobs", "POST", encoding="base64", content=b64encode(data).decode())["sha"]
            if sha != _blob_id(data):
                raise RuntimeError("GitHub did not store the file intact. Sync stopped.")
            item.pop("content")
            item["sha"] = sha
    confirm()
    return api(f"{root}/git/trees", "POST", base_tree=base, tree=changes)["sha"]


def publish(name: str, repo_id: int, folders: dict[str, dict[str, bytes] | None], *, api=None) -> str:
    """Append one fast-forward commit or return the existing tip if nothing changed.
    A folder given as None belongs to a deleted inquiry and leaves the tip."""
    api = api or _api
    repo = _repository(name, api)
    if type(repo_id) is not int or repo["id"] != repo_id:
        raise RuntimeError("The private repository ID changed. Sync stopped.")
    root = f"repositories/{repo_id}"
    branch = repo.get("default_branch")
    if not branch:
        raise RuntimeError("Initialize the private repository before syncing.")

    def confirm():
        current = _repository(name, api)
        if current["id"] != repo_id or current["default_branch"] != branch:
            raise RuntimeError("The private repository or its default branch changed. Sync stopped.")

    try:
        head = api(f"{root}/branches/{quote(branch, safe='')}")["commit"]
        base = head["commit"]["tree"]["sha"]
        # A recursive listing of the whole repository would truncate large libraries.
        result = api(f"{root}/git/trees/{base}")
        if result["truncated"] is not False:
            raise RuntimeError("GitHub returned an incomplete file listing. Sync stopped.")
        parent = next((entry for entry in result["tree"] if entry["path"] == "threads"), None)
        if parent and parent["type"] != "tree":
            raise RuntimeError("The threads path is not a directory.")
        changes = []
        for key, files in folders.items():
            if not re.fullmatch("[a-f0-9]{24}", key):
                raise RuntimeError("Invalid thread ID.")
            entries = {}
            if parent:
                try:
                    subtree = api(f"{root}/git/trees/{head['sha']}:threads/{key}?recursive=1")
                except NotFound:
                    pass  # First save of this thread.
                else:
                    if subtree["truncated"] is not False:
                        raise RuntimeError("GitHub returned an incomplete thread listing. Sync stopped.")
                    entries = {f"threads/{key}/" + item["path"]: item for item in subtree["tree"]}
            changes.extend(_removals(entries) if files is None else _changes(root, entries, key, files, api))
        if not changes:
            return head["sha"]
        tree = _tree(root, base, changes, confirm, api)
        if tree == base:
            return head["sha"]
        removed = all(item.get("sha", "") is None for item in changes)
        message = "Remove Milfoil inquiries" if removed else "Save Milfoil inquiries"
        commit = api(f"{root}/git/commits", "POST", message=message, tree=tree, parents=[head["sha"]])["sha"]
        confirm()
        ref = api(f"{root}/git/refs/heads/{quote(branch)}", "PATCH", sha=commit, force=False)
        if ref["object"]["sha"] != commit:
            raise RuntimeError("Could not confirm the new GitHub commit.")
        return commit
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError, OverflowError):
        raise RuntimeError("Invalid inquiry data or unexpected GitHub response. Sync stopped.") from None
