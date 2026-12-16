"""Portal-only Milfoil. The edge authenticates every request on a private network."""

from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import re
from secrets import token_hex
from threading import RLock
from typing import Literal

from pydantic import Field

from .inquiry import Inquiry
from .manifest import Record, canonical
from .providers import Providers
from .research_models import ASTRA, FABLE, MODELS, label, model_args
from .sharing import Shares, members
from .sync import Repositories
from .workbench import Conflict, Handler, Workbench

HOST = "milfoil.autonom.io"


class Preferences(Record):
    provider: Literal["codex", "claude"] = "codex"
    effort: Literal["low", "medium", "high", "xhigh", "max", "ultra"] = "ultra"
    model: str = Field(default=ASTRA, pattern=r"^([a-zA-Z0-9][a-zA-Z0-9._-]{0,95}(\[1m\])?)?$")
    language: str = Field(default="", max_length=80)
    instructions: str = Field(default="", max_length=4000)
    theme: Literal["light", "dark"] = "dark"
    motion: Literal["system", "reduced"] = "system"


class Workspace:
    hosted = True
    home = "index.html"

    def __init__(self, path, shares):
        self.shares = shares
        path.mkdir(mode=0o700, exist_ok=True)
        self.user = path.name
        self.providers = Providers(path / "accounts")
        self.file = path / "settings.json"
        self.prefs = Preferences.model_validate_json(self.file.read_bytes()) if self.file.exists() else Preferences()
        # Resolve legacy aliases and retired IDs only when loading old settings.
        choices = MODELS[self.prefs.provider]
        if self.prefs.model not in choices:
            old = self.prefs.model.lower().removeprefix("claude-")
            fable = old == "fable" or old.startswith(("fable-", "fable["))
            self.prefs.model = FABLE if FABLE in choices and fable else next(iter(choices))
        if "effort" not in self.prefs.model_fields_set:
            self.prefs.effort = choices[self.prefs.model]["effort"]
        model_args(self.prefs.provider, self.prefs.model, self.prefs.effort)
        self.revision = token_hex(12)
        self.inquiry = Inquiry(path / "desk.sqlite", responder=self, monitored=True)
        self.repositories = Repositories(self.inquiry, path / "desk.sqlite", self.user)
        self.inquiry.agent_label = self.label
        self.inquiry.layout["theme"] = self.prefs.theme
        self.workbench = Workbench(events=self.inquiry.events)

    @property
    def label(self):
        return label(MODELS[self.prefs.provider][self.prefs.model]["name"], self.prefs.effort)

    def selection(self):
        return self.prefs.model_dump(include={"provider", "model", "effort"})

    def __call__(self, context):
        prefs = self.prefs
        context = context | {"researcher_preferences": dict(language=prefs.language,
                                                            instructions=prefs.instructions)}
        return self.providers.turn(prefs.provider, prefs.model, context, effort=prefs.effort,
                                   activity=self.inquiry.activity)

    def settings(self):
        with self.inquiry.lock:
            member = members(self.shares.data).get(self.user)
            label = "@" + member["login"] if member else "GitHub"
            return dict(revision=self.revision, user=label + " · " + self.user,
                        models={k: list(v) for k, v in MODELS.items()},
                        model_options={k: v for choices in MODELS.values() for k, v in choices.items()},
                        agent=self.label,
                        login=self.providers.login(), accounts=self.providers.accounts(),
                        api_keys=True, repository=self.inquiry.repository(), **self.prefs.model_dump())

    def apply(self, request):
        with self.inquiry.lock:
            if not isinstance(request, dict) or request.get("revision") != self.revision:
                raise Conflict("Refresh your settings before changing them.")
            action = request.get("action")
            if action == "save":
                changes = request["changes"]
                if not isinstance(changes, dict):
                    raise ValueError
                values = self.prefs.model_dump()
                prefs = Preferences.model_validate(values | changes)
                choices = MODELS[prefs.provider]
                if prefs.provider != self.prefs.provider and "model" not in changes:
                    prefs.model = next(iter(choices))
                if prefs.model not in choices:
                    raise ValueError("Choose a supported model for this provider.")
                if prefs.model != self.prefs.model and "effort" not in changes:
                    prefs.effort = choices[prefs.model]["effort"]
                model_args(prefs.provider, prefs.model, prefs.effort)
                if (self.inquiry.book["phase"] in ("thinking", "checking")
                        and (changes.keys() - {"theme", "motion"})):
                    raise Conflict("Wait for the current response to finish.")
                tmp = self.file.with_suffix(".tmp")
                try:
                    tmp.write_text(canonical(prefs.model_dump()), encoding="utf-8")
                    tmp.chmod(0o600)
                    tmp.replace(self.file)
                except OSError:
                    raise RuntimeError("Could not save your settings.") from None
                self.prefs = prefs
                self.inquiry.agent_label = self.label
                self.inquiry.layout = self.inquiry.layout | {"theme": prefs.theme}
                self.inquiry.revision = token_hex(12)
            else:
                provider = request["provider"]
                if provider not in MODELS:
                    raise ValueError
                if self.inquiry.book["phase"] in ("thinking", "checking"):
                    raise Conflict("Wait for the current response to finish.")
                if action == "connect":
                    self.providers.start(provider)
                elif action == "cancel":
                    self.providers.cancel()
                elif action == "disconnect":
                    self.providers.disconnect(provider)
                elif action in ("key", "submit"):
                    method = self.providers.key if action == "key" else self.providers.submit
                    method(provider, request["value"])
                else:
                    raise ValueError
            self.revision = token_hex(12)
            return self.settings()


class PortalHandler(Handler):
    def local(self):
        ids = self.headers.get_all("X-Portal-User-ID", [])
        if (len(ids) != 1 or not re.fullmatch(r"[1-9][0-9]{0,19}", ids[0])
                or self.headers.get_all("Host") != [HOST]
                or self.headers.get_all("Origin", ["https://" + HOST]) != ["https://" + HOST]
                or (self.command == "POST"
                    and self.headers.get_all("Sec-Fetch-Site", ["same-origin"]) != ["same-origin"])):
            return False
        self.workspace = self.server.workspace(ids[0])
        return True

    def end_headers(self):
        if hasattr(self, "workspace"):
            self.send_header("X-Milfoil-User", self.workspace.user)
        super().end_headers()


class PortalServer(ThreadingHTTPServer):
    def __init__(self, address, data):
        self.data = Path(data)
        self.shares = Shares(self.data)
        self.users = {}
        self.lock = RLock()
        super().__init__(address, PortalHandler)

    def workspace(self, user):
        with self.lock:
            if user not in self.users:
                self.users[user] = Workspace(self.data / user, self.shares)
            return self.users[user]

    def server_close(self):
        super().server_close()
        self.shares.db.close()
        for workspace in self.users.values():
            workspace.providers.cancel()
            workspace.repositories.close()
            workspace.inquiry.db.close()


if __name__ == "__main__":
    os.umask(0o077)
    with PortalServer(("0.0.0.0", 8766), "/data") as server:
        server.serve_forever()
