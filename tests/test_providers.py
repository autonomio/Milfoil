"""Private provider homes, constrained login challenges and pinned model settings."""

import json
import os
import sqlite3
from threading import RLock, Timer
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from milfoil.activity import Activity, Cancelled, EventLog
from milfoil.providers import Providers, _challenge
from test_inquiry import RPC

DEVICE = "https://auth.openai.com/codex/device"
CLAUDE_URL = ("https://claude.com/cai/oauth/authorize?code=true&client_id=dummy&response_type=code"
              "&redirect_uri=https%3A%2F%2Fplatform.claude.com%2Foauth%2Fcode%2Fcallback"
              "&scope=user%3Aprofile&code_challenge=test&code_challenge_method=S256&state=fake")
OPENAI = "sk-" + "x" * 24
ANTHROPIC = "sk-ant-" + "y" * 24
CLI = RPC + r'''
import json, os, sys, time
from pathlib import Path

name = Path(sys.argv[0]).name
args = sys.argv[1:]
root = Path(os.environ["HOME"])
assert root.name == name and Path.cwd().is_relative_to(root)
config = "CODEX_HOME" if name == "codex" else "CLAUDE_CONFIG_DIR"
assert Path(os.environ[config]) == root / ("." + name)
assert not {"OPENAI_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "SERVER_SECRET"} & os.environ.keys()
assert OPENAI not in str(args) and ANTHROPIC not in str(args) and "synthetic input" not in str(args)
state = root / "state"
login = state.read_text() if state.exists() else ""
if args == ["--version"]:
    print("0.177.3 Secret")
elif args == ["login", "status"]:
    print("Logged in using " + login if login else "Not logged in", file=sys.stderr)
    sys.exit(0 if login else 1)
elif args == ["auth", "status", "--json"]:
    print(json.dumps(dict(loggedIn=bool(login), authMethod=login, apiProvider="firstParty",
                          email="researcher@example.org", token="Secret")))
    sys.exit(0 if login else 1)
elif args == ["login", "--device-auth"]:
    print("Secret\n\x1b[34m" + DEVICE + "\x1b[0m\n   ABCD-EFGHJ", file=sys.stderr, flush=True)
    while not (root / "authorized").exists():
        time.sleep(0.01)
    state.write_text("ChatGPT")
elif args == ["auth", "login", "--claudeai"]:
    print("Secret\n" + CLAUDE_URL + "\nPaste code here if prompted:", flush=True)
    if input() != "provided#state":
        print("Secret")
        sys.exit(1)
    state.write_text("claude.ai")
elif args in (["auth", "logout"], ["logout"]):
    state.unlink(missing_ok=True)
elif args == ["login", "--with-api-key"]:
    assert sys.stdin.read().strip() == OPENAI
    state.write_text("an API key - " + OPENAI)
else:
    def option(key):
        return args[args.index(key)+1]
    if name == "claude":
        assert option("--input-format") == option("--output-format") == "stream-json"
        assert "--include-partial-messages" in args
        assert json.loads(option("--settings")) == dict(switchModelsOnFlag=False, availableModels=[option("--model")])
        assert json.loads(input())["request"]["subtype"] == "initialize"
        assert json.loads(input())["request"]["subtype"] == "get_settings"
        applied = dict(model=option("--model"), effort="low" if (root/"cap").exists() else option("--effort"))
        print(json.dumps(dict(type="control_response",response=dict(
            request_id="settings",response=dict(applied=applied)))),flush=True)
        prompt = json.loads(input())["message"]["content"]
    else:
        model, prompt, schema = start()
    assert "synthetic input" in prompt and "answer.visual" in prompt
    if name == "claude":
        model = option("--model")
        assert args.count("--model") == 1
    ctx = json.loads(prompt.splitlines()[-1])
    expected = ctx.get("expected_model")
    assert not expected or model == expected
    if name == "codex":
        effort = ctx.get("effort", {"gpt-6.3-astra": "ultra", "gpt-6.2-sol": "max"}[model])
        assert [v for v in args if v.startswith("model_reasoning_effort=")] == [f'model_reasoning_effort="{effort}"']
        assert args[args.index(f'model_reasoning_effort="{effort}"') - 1] == "-c"
    else:
        assert model in ("claude-opus-5-5", "claude-fable-5-2")
        assert args.count("--effort") == 1 and option("--effort") == ctx.get("effort","max")
    if ctx.get("mode") == "offline":
        print("TimeoutError: Secret", file=sys.stderr)
        sys.exit(1)
    if ctx.get("mode") == "quota":
        print(json.dumps(dict(type="result", is_error=True, api_error_status=429, result="Secret")))
        sys.exit(1)
    if ctx.get("mode") == "quiet":
        for i in range(3):
            probe = json.loads(input())
            if name == "codex":
                assert probe["method"] == "thread/read"
                emit(id=probe["id"], result=dict(thread=dict(id="thread", status=dict(type="active"))))
            else:
                assert probe["request"]["subtype"] == "get_settings"
                emit(type="control_response", response=dict(request_id=probe["request_id"],
                                                            response=dict(applied=applied)))
    if ctx.get("mode") == "active":
        for i in range(7):
            if name == "codex":
                event("item/reasoning/textDelta", delta="Secret")
            else:
                print(json.dumps(dict(type="stream_event",event=dict(
                    type="content_block_delta",delta=dict(thinking="Secret")))), flush=True)
            time.sleep(.08)
    if "fail" in prompt.splitlines()[-1]:
        print("Secret", file=sys.stderr)
        sys.exit(1)
    if "timeout" in prompt.splitlines()[-1]:
        time.sleep(30)
    visual = dict(kind="visual", title="Tank", description="Illustration", basis="illustrative",
                  form="balance", unit="L", x_label="", y_label="", labels=[], items=[],
                  parameters=[5, 2, 1, 10])
    reply = dict(checks=[], answer=dict(title="A", insight="B", elements=[], drawings=[], files=[], derivations=[],
                question="What should change?", choices=["Raise inflow", "Lower outflow", "Extend the run",
                                                         "Change starting volume"], context="C", visual=visual,
                reasons=["More inflow tests the upper limit.", "Less outflow tests the lower limit.",
                         "A longer run shows the trend.", "Another start shows the sensitivity."],
                journal=dict(principle="Volume balance", remark="A net inflow adds to storage."),
                proposal=dict(lenses=[], solvers=[], rubric="")))
    if "malformed" in prompt.splitlines()[-1]:
        reply = dict(answer="Secret")
    if name == "codex":
        assert "mcp_servers={}" in args and 'web_search="live"' in args
        disabled = [args[i+1] for i, a in enumerate(args) if a == "--disable"]
        assert ("multi_agent" in disabled) == (effort != "ultra")
        assert {"apps", "plugins", "hooks", "memories", "shell_tool", "unified_exec"} <= set(disabled)
        assert "ANTHROPIC_API_KEY" not in os.environ
        finish(reply)
    else:
        assert option("--tools") == option("--allowedTools") == "WebSearch"
        assert option("--permission-mode") == "dontAsk"
        assert "--no-session-persistence" in args and "--strict-mcp-config" in args
        assert "--disable-slash-commands" in args and option("--setting-sources") == ""
        schema = json.loads(option("--json-schema"))
        if "--bare" in args:
            assert os.environ["ANTHROPIC_API_KEY"] == ANTHROPIC
        else:
            assert "--safe-mode" in args and "ANTHROPIC_API_KEY" not in os.environ
        print(json.dumps(dict(type="result", structured_output=reply, result="Secret")))
    assert "answer" in schema["required"]
    assert "journal" in schema["$defs"]["_Canvas"]["required"]
    assert "derivations" in schema["$defs"]["_Canvas"]["required"]
    choices = schema["$defs"]["_Canvas"]["properties"]["choices"]
    assert "four" in choices["description"]
    assert "minItems" not in choices and "maxItems" not in choices
'''


class ProviderTests(unittest.TestCase):
    def test_local_claude_account_and_preferences_are_used_by_the_next_process(self):
        from milfoil.inquiry import Inquiry, codex_turn

        with patch.dict(os.environ, HOME=str(self.home), CODEX_HOME=str(self.home / ".codex")):
            desk = Inquiry(responder=codex_turn)
            self.addCleanup(desk.db.close)
            research = desk.research
            research.apply(dict(action="key", provider="claude", value=ANTHROPIC, revision=research.revision))
            research.apply(dict(action="save", revision=research.revision, changes=dict(
                provider="claude", language="English", instructions="Use SI", theme="light")))
            other = Inquiry(responder=codex_turn)
            self.addCleanup(other.db.close)
            self.assertEqual(other.agent_label, "Opus 5.5 · Max")
            self.assertEqual(other.layout["theme"], "light")
            self.assertTrue(codex_turn(dict(input="synthetic input", expected_model="claude-opus-5-5")).answer)
            self.assertNotIn(ANTHROPIC, research.file.read_text())
            self.assertNotIn(ANTHROPIC, json.dumps(research.settings()))
            self.assertFalse(self.p.accounts()["claude"]["connected"])

    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())).resolve()
        for provider in ("codex", "claude"):
            executable = self.home / provider
            executable.write_text(f"#!{sys.executable}\nDEVICE={DEVICE!r}\nCLAUDE_URL={CLAUDE_URL!r}\n"
                                  f"OPENAI={OPENAI!r}\nANTHROPIC={ANTHROPIC!r}\n" + CLI)
            executable.chmod(0o700)
        self.enterContext(patch.dict(os.environ, PATH=str(self.home), SERVER_SECRET="Secret",
                                     OPENAI_API_KEY="Secret", ANTHROPIC_API_KEY="Secret",
                                     CLAUDE_CODE_OAUTH_TOKEN="Secret"))
        self.p = Providers(self.home / "alice")
        self.addCleanup(self.p.cancel)

    def wait(self, **expected):
        deadline = monotonic() + 5
        while monotonic() < deadline:
            value = self.p.login()
            self.assertNotIn("Secret", json.dumps(value))
            if value and expected.items() <= value.items():
                return value
            sleep(.01)
        self.fail(f"Expected {expected}, got {value}")

    def test_device_sign_in_is_private_and_persistent(self):
        self.assertFalse(any(a["connected"] for a in self.p.accounts().values()))
        self.p.start("codex")
        self.wait(url=DEVICE, code="ABCD-EFGHJ", needs_input=False)
        with self.assertRaises(ValueError):
            self.p.submit("codex", "provided#state")
        (self.p.home / "codex" / "authorized").touch()
        self.wait(status="complete", code="", url="")
        self.assertTrue(self.p.accounts()["codex"]["connected"])
        self.assertFalse(Providers(self.home / "bob").accounts()["codex"]["connected"])
        reopened = Providers(self.p.home)
        reply = reopened.turn("codex", "gpt-6.3-astra", {"input": "synthetic input"})
        self.assertEqual(reply.answer.elements[0].form, "balance")
        reopened.disconnect("codex")
        self.assertFalse(reopened.accounts()["codex"]["connected"])

    def test_claude_paste_is_one_shot(self):
        self.p.start("claude")
        self.wait(url=CLAUDE_URL, needs_input=True)
        for value in ("bad\nline", "x" * 2048, ""):
            with self.assertRaises(ValueError):
                self.p.submit("claude", value)
        self.p.submit("claude", "provided#state")
        with self.assertRaises(ValueError):
            self.p.submit("claude", "provided#state")
        self.wait(status="complete", url="", needs_input=False)
        status = self.p.accounts()["claude"]
        self.assertEqual(status["identity"], "researcher@example.org")
        self.assertNotIn("Secret", json.dumps(status))
        reply = self.p.turn("claude", "claude-fable-5-2", {"input": "synthetic input"})
        self.assertEqual(reply.answer.elements[0].form, "balance")
        self.p.disconnect("claude")
        self.assertFalse(self.p.accounts()["claude"]["connected"])

    def test_rejected_login_cancel_and_expiry(self):
        self.p.start("claude")
        self.wait(needs_input=True)
        self.p.submit("claude", "wrong")
        self.wait(status="error", url="", code="")
        self.p.start("codex")
        self.wait(url=DEVICE)
        with self.assertRaises(ValueError):
            self.p.start("claude")
        self.p.cancel()
        self.assertIsNone(self.p.login())
        with patch("milfoil.providers._LOGIN_SECONDS", .05):
            self.p.start("codex")
            self.wait(status="error", url="", code="")
        self.assertFalse(self.p.accounts()["codex"]["connected"])

    def test_connecting_another_account_does_not_interrupt_the_active_model(self):
        self.p.key("codex", OPENAI)
        self.p.start("claude")
        self.wait(needs_input=True)
        reply = self.p.turn("codex", "gpt-6.2-sol", {"input": "synthetic input"})
        self.assertEqual(reply.answer.elements[0].form, "balance")
        with self.assertRaises(ValueError):
            self.p.turn("claude", "claude-opus-5-5", {})
        self.assertTrue(self.p.login()["needs_input"])

    def test_api_keys_stay_private_with_all_four_model_presets(self):
        self.p.key("codex", OPENAI)
        self.p.key("claude", ANTHROPIC)
        key = self.p.home / "claude" / "api-key"
        self.assertEqual(key.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("sk-", json.dumps(self.p.accounts()))
        for provider, models in (("codex", ("gpt-6.3-astra", "gpt-6.2-sol")),
                                 ("claude", ("claude-opus-5-5", "claude-fable-5-2"))):
            self.assertTrue(self.p.accounts()[provider]["connected"])
            for model in models:
                result = self.p.turn(provider, model, dict(input="synthetic input", expected_model=model))
                self.assertEqual(result.answer.elements[0].kind, "visual")
                self.assertEqual(result.answer.journal.principle, "Volume balance")
            self.p.disconnect(provider)
            self.assertFalse(self.p.accounts()[provider]["connected"])
        self.assertFalse(key.exists())

    def test_refuse_untrusted_urls_and_leaked_tokens(self):
        challenge = _challenge("codex", (DEVICE + "\nABCD-EFGH\n").encode())
        self.assertEqual(challenge["code"], "ABCD-EFGH")
        short = "https://claude.ai/oauth/authorize?" + "a" * 45
        self.assertEqual(_challenge("claude", (short + "\n").encode())["url"], short)
        for url in (short + "&extra=1", short[:-1], short.replace(".ai", ".ai.evil.example"),
                    CLAUDE_URL.replace("claude.com", "claude.com.evil.example"),
                    CLAUDE_URL.replace("https:", "http:"),
                    CLAUDE_URL + "&token=Secret", CLAUDE_URL + "&code=Secret",
                    CLAUDE_URL.replace("platform.claude.com", "bad.example")):
            self.assertFalse(_challenge("claude", (url + "\n").encode()))
        self.assertFalse(_challenge("codex", (DEVICE + "?token=Secret\nABCD-EFGH\n").encode()))

    def test_turn_errors_redact_output_and_recover(self):
        with self.assertRaises(ValueError):
            self.p.start("../codex")
        with self.assertRaises(RuntimeError):
            self.p.turn("codex", "gpt-6.3-astra", {})
        with self.assertRaises(ValueError):
            self.p.key("codex", ANTHROPIC)
        self.p.key("claude", ANTHROPIC)
        with self.assertRaises(ValueError):
            self.p.turn("claude", "--injected", {})
        for mode, error in (("fail", RuntimeError), ("malformed", ValueError)):
            with self.assertRaises(error) as failure:
                self.p.turn("claude", "claude-opus-5-5", dict(input="synthetic input", mode=mode))
            self.assertNotIn("Secret", str(failure.exception))
        self.assertTrue(self.p.turn("claude", "claude-opus-5-5", dict(input="synthetic input")).answer)

    def test_heartbeat_does_not_limit_active_turns_and_effort_is_explicit(self):
        self.p.key("codex", OPENAI)
        self.p.key("claude", ANTHROPIC)
        for provider, model in (("codex", "gpt-6.3-astra"), ("claude", "claude-opus-5-5")):
            ctx = dict(input="synthetic input", effort="medium", mode="active")
            with patch("milfoil.turn_stream._HEARTBEAT", .1):
                self.assertTrue(self.p.turn(provider, model, ctx, effort="medium").answer)
        (self.p.home / "claude" / "cap").touch()
        with self.assertRaisesRegex(RuntimeError, "could not honor"):
            self.p.turn("claude", "claude-opus-5-5", ctx, effort="medium")

    def test_quiet_provider_controls_do_not_invent_activity(self):
        self.p.key("codex", OPENAI)
        self.p.key("claude", ANTHROPIC)
        for provider, model, expected in (("codex", "gpt-6.3-astra", "active"),
                                          ("claude", "claude-opus-5-5", "responding")):
            db = sqlite3.connect(":memory:")
            self.addCleanup(db.close)
            log = EventLog(db, RLock())
            activity = Activity(log, dict(id="test", turns=[{}]), {}, "turn")
            with patch("milfoil.turn_stream._HEARTBEAT", .1):
                reply = self.p.turn(provider, model, dict(input="synthetic input", mode="quiet"), activity=activity)
            self.assertTrue(reply.answer)
            beats = [e["worker"] for e in log.read() if e["status"] == "heartbeat" and e["worker"]["state"] == expected]
            self.assertGreaterEqual(len(beats), 2)
            self.assertGreater(beats[-1]["heartbeat_at"], beats[0]["heartbeat_at"])
            self.assertEqual(beats[-1]["last_activity_at"], beats[0]["last_activity_at"])
            self.assertNotIn("worker", activity.snapshot())
            self.assertNotIn("synthetic input", json.dumps(log.read()))

    def test_provider_errors_are_classified_and_cancel_stops_a_silent_process(self):
        self.p.key("claude", ANTHROPIC)
        db = sqlite3.connect(":memory:", check_same_thread=False)
        self.addCleanup(db.close)
        log = EventLog(db, RLock())
        activity = Activity(log, dict(id="test",turns=[{}]), {}, "turn")
        def run(mode):
            self.p.turn("claude", "claude-opus-5-5", dict(input="synthetic input",mode=mode), activity=activity)
        with self.assertRaisesRegex(RuntimeError, "usage limit"):
            run("quota")
        event = log.read()[-1]
        self.assertEqual((event["reason"],event["http_status"],event["exit_code"]), ("quota",429,1))
        with self.assertRaisesRegex(RuntimeError, "connection"):
            run("offline")
        self.assertEqual(log.read()[-1]["reason"], "connection")
        self.assertNotIn("Secret",json.dumps(log.read()))
        self.assertNotIn("synthetic input",json.dumps(log.read()))
        start = monotonic()
        timer = Timer(.3,activity.cancel)
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaises(Cancelled):
            run("timeout")
        self.assertLess(monotonic()-start, 4)
        self.assertFalse(self.p._active)
