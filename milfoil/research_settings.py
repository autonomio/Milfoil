"""One research configuration and provider call for desktop and hosted turns."""

from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import Field

from .manifest import Record, canonical
from .research_models import ASTRA, FABLE, MODELS, label, model_args


class Preferences(Record):
    provider: Literal["codex", "claude"] = "codex"
    effort: Literal["low", "medium", "high", "xhigh", "max", "ultra"] = "ultra"
    model: str = Field(default=ASTRA, pattern=r"^([a-zA-Z0-9][a-zA-Z0-9._-]{0,95}(\[1m\])?)?$")
    language: str = Field(default="", max_length=80)
    instructions: str = Field(default="", max_length=4000)
    theme: Literal["light", "dark"] = "dark"
    motion: Literal["system", "reduced"] = "system"


class Research:
    hosted = False

    def __init__(self, path, providers):
        self.providers = providers
        self.file = path / "settings.json"
        self.prefs = self.attempt = self._load()
        self.revision = token_hex(12)

    @classmethod
    def local(cls):
        from .providers import Providers

        path = Path.home() / ".local/share/milfoil"
        return cls(path, Providers(path / "accounts", local=True))

    def account_label(self):
        return "Local workbench"

    def _load(self):
        prefs = Preferences.model_validate_json(self.file.read_bytes()) if self.file.exists() else Preferences()
        # Resolve legacy aliases and retired IDs only when loading old settings.
        choices = MODELS[prefs.provider]
        if prefs.model not in choices:
            old = prefs.model.lower().removeprefix("claude-")
            fable = old == "fable" or old.startswith(("fable-", "fable["))
            prefs.model = FABLE if FABLE in choices and fable else next(iter(choices))
        # An effort the model no longer offers falls back to its default, as a retired model does.
        if "effort" not in prefs.model_fields_set or prefs.effort not in choices[prefs.model]["efforts"]:
            prefs.effort = choices[prefs.model]["effort"]
        model_args(prefs.provider, prefs.model, prefs.effort)
        return prefs

    def _apply(self, prefs):
        self.prefs = prefs
        self.inquiry.agent_label = self.label
        self.inquiry.layout = self.inquiry.layout | {"theme": prefs.theme}
        self.inquiry.revision = token_hex(12)
        self.revision = token_hex(12)

    def refresh(self):
        # Desktop chats and workbenches share preferences across processes.
        if not self.hosted:
            prefs = self._load()
            if prefs != self.prefs:
                self._apply(prefs)

    @property
    def label(self):
        return label(MODELS[self.prefs.provider][self.prefs.model]["name"], self.prefs.effort)

    def selection(self):
        self.refresh()
        self.attempt = self.prefs
        return dict(route="hosted" if self.hosted else "local",
                    **self.prefs.model_dump(include={"provider", "model", "effort"}))

    def __call__(self, context):
        return self.answer(context, self.inquiry.activity)

    def answer(self, context, activity):
        prefs = self.attempt
        context = context | {"researcher_preferences": dict(language=prefs.language,
                                                            instructions=prefs.instructions)}
        return self.providers.turn(prefs.provider, prefs.model, context, effort=prefs.effort,
                                   activity=activity)

    def settings(self):
        with self.inquiry.lock:
            self.refresh()
            return dict(revision=self.revision, user=self.account_label(), local=not self.hosted,
                        models={k: list(v) for k, v in MODELS.items()},
                        model_options={k: v for choices in MODELS.values() for k, v in choices.items()},
                        agent=self.label,
                        login=self.providers.login(), accounts=self.providers.accounts(),
                        api_keys=True, repository=self.inquiry.repository(), **self.prefs.model_dump())

    def apply(self, request):
        from .workbench import Conflict

        with self.inquiry.lock:
            self.refresh()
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
                try:
                    with TemporaryDirectory(dir=self.file.parent) as folder:
                        tmp = Path(folder) / "settings.json"
                        tmp.write_text(canonical(prefs.model_dump()), encoding="utf-8")
                        tmp.chmod(0o600)
                        tmp.replace(self.file)
                except OSError:
                    raise RuntimeError("Could not save your settings.") from None
                self._apply(prefs)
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
