"""One researcher's private Codex and Claude CLI connections."""

import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory, TemporaryFile
from threading import RLock, Thread
from time import monotonic
from urllib.parse import parse_qsl, urlsplit

from formalgen.codex_client import stop_codex
from . import library
from .inquiry import INSTRUCTIONS, Recall, Reply, _Completion, parse_reply
from .manifest import canonical
from .research_models import MODELS, model_args
from .turn_stream import TurnStream

_LOGIN_SECONDS = 600
_OUTPUT_LIMIT = 8 * 1024 * 1024
_LOGIN = {"codex": ["login", "--device-auth"], "claude": ["auth", "login", "--claudeai"]}
_DEVICE = "https://auth.openai.com/codex/device"
_AUTHORIZE = {
    "https://claude.com/cai/oauth/authorize", "https://claude.ai/oauth/authorize",
    "https://claude.com/oauth/authorize", "https://console.anthropic.com/oauth/authorize",
    "https://platform.claude.com/oauth/authorize",
}


def _authorize(url):
    """Accept the pinned CLI's short sign-in link or the full PKCE request."""
    if re.fullmatch(r"https://claude\.ai/oauth/authorize\?[A-Za-z0-9_-]{45}", url):
        return True
    if len(url) > 4096 or url.partition("?")[0] not in _AUTHORIZE or "#" in url:
        return False
    pairs = parse_qsl(urlsplit(url).query, keep_blank_values=True)
    fields = dict(pairs)
    if len(fields) != len(pairs) or fields.keys() - {
        "code", "client_id", "response_type", "redirect_uri", "scope",
        "code_challenge", "code_challenge_method", "state",
    }:
        return False
    return (fields.get("code") == "true" and fields.get("response_type") == "code"
            and fields.get("code_challenge_method") == "S256"
            and all(fields.get(k) for k in ("state", "code_challenge", "client_id"))
            and fields.get("redirect_uri") in {
                "https://platform.claude.com/oauth/code/callback",
                "https://platform.claude.com/auth/code/callback",
                "https://console.anthropic.com/oauth/code/callback",
            })


def _challenge(provider, buf):
    text = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", buf.decode("utf8", "replace"))
    urls = re.findall(r"https://[^\s\x00-\x1f]+(?=\s)", text)
    if provider == "codex" and _DEVICE in urls:
        match = re.search(r"(?m)^[ \t]*([A-Z0-9]{4,5}-[A-Z0-9]{4,5})[ \t]*\r?$", text)
        if match:
            return dict(url=_DEVICE, code=match[1], needs_input=False,
                        message="Enter this code at OpenAI only if you started this sign-in. "
                                "It authorizes Codex for this Milfoil account.")
    if provider == "claude":
        for url in urls:
            if _authorize(url):
                return dict(url=url, needs_input=True,
                            message="Sign in to Claude and paste the code here to authorize "
                                    "Claude for this Milfoil account.")
    return {}


def _stop(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


class Providers:
    """The host supplies a private, persistent home distinct from thread storage."""

    def __init__(self, home: Path, *, local=False):
        self.home = Path(home).resolve()
        self.local = local
        self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._key = self.home / "claude" / "api-key"
        self._lock = RLock()
        self._cache = {}
        self._process = self._login = None
        self._active = set()

    def _executable(self, provider):
        if self.local:
            if provider == "codex" and os.environ.get("MILFOIL_CODEX"):
                return os.environ["MILFOIL_CODEX"]
            binary = self.home.parent / "runtime/node_modules/.bin" / provider
            if binary.is_file():
                return str(binary)
        return provider

    def _desktop_auth(self):
        """A Milfoil account takes precedence over an existing desktop Codex login."""
        if self.local and not (self.home / "codex/.codex/auth.json").exists():
            home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex").resolve()
            if (home / "auth.json").is_file():
                return home

    def _root(self, provider):
        if not isinstance(provider, str) or provider not in _LOGIN:
            raise ValueError("Choose Codex or Claude.")
        root = self.home / provider
        root.mkdir(mode=0o700, exist_ok=True)
        return root

    def _launch(self, provider, args, stdout, *, cwd=None, merge=False, key=False, stderr=subprocess.DEVNULL):
        root = self._root(provider)
        config = root / ("." + provider)
        config.mkdir(mode=0o700, exist_ok=True)
        temp = root / ".tmp"
        temp.mkdir(mode=0o700, exist_ok=True)
        # Never pass the server's environment, credentials, proxy or working directory.
        env = dict(PATH=os.environ.get("PATH", os.defpath), LANG="C.UTF-8", HOME=str(root),
                   TMPDIR=str(temp), XDG_CONFIG_HOME=str(root / ".config"),
                   XDG_CACHE_HOME=str(root / ".cache"), NO_COLOR="1", TERM="dumb",
                   BROWSER="/bin/false", DISABLE_AUTOUPDATER="1", DISABLE_TELEMETRY="1")
        if provider == "codex":
            # Only status checks and turns can borrow a desktop login. Sign-in,
            # key replacement and logout always operate on Milfoil's own account.
            if cwd and (args[0] == "app-server" or args == ["login", "status"]):
                auth = self._desktop_auth()
                if auth:
                    config = Path(cwd) / "config"
                    config.mkdir(mode=0o700)
                    for name in ("auth.json", "auth.json.lock"):
                        (config / name).symlink_to(auth / name)
            env["CODEX_HOME"] = str(config)
        else:
            env.update(CLAUDE_CONFIG_DIR=str(config), CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
            if key:
                env["ANTHROPIC_API_KEY"] = self._key.read_text()
        try:
            return subprocess.Popen([self._executable(provider), *args], env=env, cwd=cwd or root,
                                    stdin=subprocess.PIPE, stdout=stdout,
                                    stderr=subprocess.STDOUT if merge else stderr,
                                    bufsize=0, umask=0o077, start_new_session=True)
        except OSError:
            raise RuntimeError("The provider CLI is unavailable.") from None

    def _run(self, provider, args, data="", *, timeout=10, **options):
        with TemporaryDirectory(dir=self._root(provider)) as folder, TemporaryFile(dir=folder) as output:
            process = self._launch(provider, args, output, cwd=folder, **options)
            try:
                process.communicate(data.encode(), timeout=timeout)
            except subprocess.TimeoutExpired:
                _stop(process)
                raise RuntimeError("The provider timed out. Try again.") from None
            finally:
                process.stdin.close()
            output.seek(0)
            raw = output.read(_OUTPUT_LIMIT + 1)
            if len(raw) > _OUTPUT_LIMIT:
                raise RuntimeError("The provider response was too large.")
            return process.returncode, raw.decode("utf8", "replace")

    def _account(self, provider):
        if provider in self._cache:
            until, account = self._cache[provider]
            if until > monotonic():
                return account.copy()
        account = dict(installed=bool(shutil.which(self._executable(provider))), connected=False, identity="",
                       version="", detail="CLI unavailable")
        if account["installed"]:
            try:
                rc, version = self._run(provider, ["--version"])
                match = re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,5}\b", version)
                if rc or not match:
                    raise RuntimeError
                account.update(version=match[0], detail="Signed out")
                if provider == "codex":
                    rc, text = self._run(provider, ["login", "status"], merge=True)
                    if not rc and re.search(r"^Logged in using ChatGPT\b", text, re.M):
                        account.update(connected=True, detail="Signed in with ChatGPT")
                    elif not rc and re.search(r"^Logged in using an API key\b", text, re.M):
                        account.update(connected=True, detail="OpenAI API key configured")
                    if account["connected"] and self._desktop_auth():
                        account.update(external=True, detail="Signed in through the Codex CLI")
                elif self._key.is_file():
                    account.update(connected=True, detail="Anthropic API key configured")
                else:
                    rc, text = self._run(provider, ["auth", "status", "--json"])
                    status = json.loads(text)
                    if (not rc and isinstance(status, dict) and status.get("loggedIn") is True
                            and status.get("authMethod") == "claude.ai"
                            and status.get("apiProvider") == "firstParty"):
                        email = status.get("email")
                        if isinstance(email, str) and re.fullmatch(r"[\w.+-]{1,64}@[\w.-]{1,189}", email):
                            account.update(identity=email)
                        account.update(connected=True, detail="Claude subscription")
            except (OSError, ValueError, RuntimeError):
                account.update(detail="Could not check the connection.")
        self._cache[provider] = monotonic() + 15, account
        return account.copy()

    def accounts(self):
        with self._lock:
            return {provider: self._account(provider) for provider in _LOGIN}

    def login(self):
        with self._lock:
            return self._login.copy() if self._login else None

    def _check_idle(self, provider, *, answering=False):
        self._root(provider)
        if provider in self._active:
            raise ValueError("Wait for the current response to finish.")
        if self._process and (not answering or self._login["provider"] == provider):
            raise ValueError("Finish or cancel the current sign-in.")

    def start(self, provider):
        with self._lock:
            self._check_idle(provider)
            process = self._launch(provider, _LOGIN[provider], subprocess.PIPE, merge=True)
            self._process = process
            self._login = dict(provider=provider, url="", code="", needs_input=False,
                               status="pending", message="Preparing sign-in…")
            Thread(target=self._watch, args=(provider, process), daemon=True).start()
            return self.login()

    def _watch(self, provider, process):
        deadline = monotonic() + _LOGIN_SECONDS
        initial = monotonic() + 45
        message = "Sign-in failed. Try connecting again."
        buf = b""
        try:
            challenge = {}
            while True:
                left = (deadline if challenge else min(initial, deadline)) - monotonic()
                if left <= 0 or not select.select([process.stdout], [], [], left)[0]:
                    raise TimeoutError
                chunk = os.read(process.stdout.fileno(), 4096)
                if not chunk:
                    break
                if challenge:
                    continue
                buf = (buf + chunk)[-32768:]
                challenge = _challenge(provider, buf)
                with self._lock:
                    if process is not self._process:
                        return
                    self._login.update(challenge)
            process.wait(timeout=max(0, deadline - monotonic()))
        except (TimeoutError, subprocess.TimeoutExpired):
            message = ("Sign-in expired. Start a new connection." if challenge else
                       "No verified sign-in link was received. Try connecting again.")
            _stop(process)
        except (OSError, ValueError):
            _stop(process)
        finally:
            process.stdout.close()
            with self._lock:
                process.stdin.close()
                if process is self._process:
                    self._process = None
                    self._cache.pop(provider, None)
                    success = bool(challenge) and process.returncode == 0
                    if success:
                        if provider == "claude":
                            self._key.unlink(missing_ok=True)
                        success = self._account(provider)["connected"]
                    self._login.update(status="complete" if success else "error",
                                       message="Connected." if success else message,
                                       url="", code="", needs_input=False)

    def submit(self, provider, code):
        with self._lock:
            if not (provider == "claude" and self._process and self._login["needs_input"]):
                raise ValueError("Start a Claude sign-in first.")
            if not isinstance(code, str) or not re.fullmatch(r"[A-Za-z0-9._~+/#=-]{1,1024}", code):
                raise ValueError("Paste only the authorization code from Claude.")
            try:
                self._process.stdin.write((code + "\n").encode())
                self._process.stdin.flush()
            except OSError:
                raise ValueError("This sign-in has expired. Try again.") from None
            self._login.update(url="", needs_input=False, message="Checking the code…")
            return self.login()

    def cancel(self):
        with self._lock:
            if self._process:
                _stop(self._process)
                self._cache.pop(self._login["provider"], None)
            self._process = self._login = None

    def disconnect(self, provider):
        with self._lock:
            if self._login and self._login["provider"] == provider:
                self.cancel()
            self._check_idle(provider)
            self._cache.pop(provider, None)
            if provider == "claude":
                self._key.unlink(missing_ok=True)
            args = ["logout"] if provider == "codex" else ["auth", "logout"]
            rc, _ = self._run(provider, args)
            if rc and self._account(provider)["connected"]:
                raise RuntimeError("Could not disconnect. Try again.")

    def key(self, provider, value):
        with self._lock:
            self._check_idle(provider)
            if (not isinstance(value, str) or not re.fullmatch(r"sk-[\w-]{16,512}", value, re.ASCII)
                    or value.startswith("sk-ant-") != (provider == "claude")):
                raise ValueError("Check the API key and selected provider.")
            if not shutil.which(self._executable(provider)):
                raise RuntimeError("The provider CLI is unavailable.")
            if provider == "codex":
                rc, _ = self._run(provider, ["login", "--with-api-key"], value + "\n")
                if rc:
                    raise RuntimeError("Could not save the OpenAI API key.")
            else:
                # The destination and the temporary file both stay private, even
                # when storage fills up before the atomic rename.
                with TemporaryDirectory(dir=self._key.parent) as tmp:
                    with NamedTemporaryFile(dir=tmp, delete=False) as f:
                        f.write(value.encode())
                    os.replace(f.name, self._key)
            self._login = None
            self._cache.pop(provider, None)

    def turn(self, provider, model, context, *, effort=None, activity=None) -> Reply | Recall:
        if activity:
            activity.report("connecting")
            activity.check()
        with self._lock:
            self._check_idle(provider, answering=True)
            options = model_args(provider, model, effort)
            account = self._account(provider)
            connected = account["connected"]
            if connected:
                self._active.add(provider)
        if not connected:
            if activity:
                activity.report("disconnected")
            if not account.get("installed", True):
                raise RuntimeError(f"The {provider.title()} CLI is unavailable. Install it and retry.")
            raise RuntimeError("Connect your model in Settings and retry.")
        try:
            with TemporaryDirectory(dir=self._root(provider)) as tmp:
                if activity:
                    activity.check()
                stream = TurnStream(model, effort or MODELS[provider][model]["effort"], activity,
                                    interpreting=bool(context.get("checks")))
                return self._answer(provider, options, context, Path(tmp), stream)
        finally:
            with self._lock:
                self._active.remove(provider)

    def _answer(self, provider, options, context, root, stream):
        prompt = library.instructions(INSTRUCTIONS) + "\n" + json.dumps(context, ensure_ascii=False, allow_nan=False)
        schema = _Completion.model_json_schema()
        if provider == "codex":
            args = options
            key = False
        else:
            key = self._key.is_file()
            args = ["--print", "--bare" if key else "--safe-mode", "--no-session-persistence",
                    "--disable-slash-commands", *(["--tools", ""] if library.lenses() else ["--tools", "WebSearch", "--allowedTools", "WebSearch"]),
                    "--strict-mcp-config",
                    "--permission-mode", "dontAsk", "--setting-sources", "",
                    "--settings", canonical(dict(switchModelsOnFlag=False, availableModels=[stream.model])),
                    "--json-schema", canonical(schema), "--verbose", "--include-partial-messages",
                    "--input-format", "stream-json", "--output-format", "stream-json", *options]
        try:
            process = self._launch(provider, args, subprocess.PIPE, cwd=root, key=key, stderr=subprocess.PIPE)
        except RuntimeError:
            stream.report("launch_failed")
            raise
        with process:
            try:
                result = stream.read(process, prompt, schema=schema if provider == "codex" else None)
            except (TypeError, KeyError, AttributeError, RecursionError):
                stream.fail("protocol")
            finally:
                stop_codex(process)
        try:
            if provider == "codex":
                raw = result
            else:
                raw = result.get("structured_output") or json.loads(result["result"])
            return parse_reply(raw, context)
        except (OSError, ValueError, AttributeError, KeyError, TypeError):
            raise ValueError("Return a valid structured Milfoil reply with a lead visual, a journal entry, "
                             "a question and four distinct short choices without A–D prefixes.") from None
