"""Consume provider JSONL without retaining prompts, reasoning, tool inputs or raw errors."""

import json
import os
import re
import subprocess
from selectors import DefaultSelector, EVENT_READ, EVENT_WRITE
from time import monotonic

from .codex_session import CodexSession
from .manifest import canonical

_HEARTBEAT = 5
_LIMIT = 8 * 1024 * 1024

_MESSAGES = {
    "authentication": "Sign in again in Settings and retry.",
    "quota": "The provider's usage limit was reached. Check your allowance before retrying.",
    "billing": "The provider requires credits for this request. Check your billing settings.",
    "access": "The provider denied access to the selected model or effort. Check Settings.",
    "request": "The provider rejected the request. Check the model, effort and input size.",
    "overloaded": "The provider is temporarily unavailable. Try again later.",
    "connection": "The connection to the provider failed. Check connectivity and retry.",
    "selection": "The provider could not honor the selected model and effort. Review Settings.",
    "output_limit": "The provider response was too large.",
    "protocol": "The provider sent an unreadable status. Check the client version.",
    "stalled": "Codex twice confirmed the turn was no longer active without returning a result. Retry to continue.",
    "provider": "The model could not answer. Check your connection, model access and usage limits.",
}


def _diagnosis(error):
    # CLI diagnostics can include the entire request, headers or a credential.
    # Only emit known categories and numeric HTTP statuses.
    text = str(error)[:8192].lower()
    match = re.search(r"(?:status|http|error|response)[^0-9]{0,16}([45]\d\d)\b", text)
    code = int(match[1]) if match else None
    if code == 401 or re.search("authentication|not logged in|invalid.api.key|unauthorized", text):
        kind = "authentication"
    elif code == 429 or re.search("rate.limit|usage.limit|quota|hit your limit|out of.*usage", text):
        kind = "quota"
    elif code == 402 or re.search("credits?|billing", text):
        kind = "billing"
    elif code in (403, 404) or re.search("permission.denied|access.denied|not supported|not available", text):
        kind = "access"
    elif code in (400, 413, 422) or "invalid_request" in text:
        kind = "request"
    elif (code and code >= 500) or "overloaded" in text:
        kind = "overloaded"
    elif re.search("disconnect|connection|network|timed?[ _-]?out", text):
        kind = "connection"
    else:
        kind = "provider"
    return dict(reason=kind, http_status=code)


class TurnStream:
    def __init__(self, model, effort, activity, *, messages=_MESSAGES, interpreting=False):
        self.model, self.effort = model, effort
        self.activity = activity
        self.interpreting = interpreting
        self.messages = messages
        self.result = None
        self.failure = None
        self.failed = False
        self.verified = False
        self.probe = 0
        self.responding = False
        self.stage = "receiving"

    def report(self, status, **fields):
        if self.activity:
            self.activity.report(status, **fields)

    def fail(self, reason, **fields):
        self.report("provider_error", reason=reason, **fields)
        raise RuntimeError(self.messages[reason])

    def error(self, data, *, retry=False):
        reason = _diagnosis(data)
        if retry:
            self.report("provider_warning", **reason)
        else:
            self.fail(**reason)

    def _claude_event(self, data):
        kind = data.get("type")
        if kind == "control_response":
            response = data["response"]
            request_id = response.get("request_id")
            initial = request_id == "settings" and not self.verified
            if initial or request_id == f"health-{self.probe}":
                if not initial and response.get("subtype") == "error":
                    return
                applied = response.get("response", {}).get("applied", {})
                if applied.get("model") != self.model or applied.get("effort") != self.effort:
                    self.fail("selection", field="model" if applied.get("model") != self.model else "effort")
                self.responding = True
                if initial:
                    self.verified = True
                    self.report("verified")
            return
        if kind in ("error", "turn.failed") or data.get("is_error"):
            diagnosis = _diagnosis(data)
            if not self.failure or diagnosis["reason"] != "provider":
                self.failure = diagnosis
            self.report("provider_warning", **self.failure)
            self.failed = self.failed or kind != "error"
        elif kind == "rate_limit_event":
            info = data.get("rate_limit_info", {})
            status = info.get("status")
            if status in ("allowed", "allowed_warning", "rejected"):
                reset = info.get("resetsAt")
                self.report("rate_limit", limit_status=status, reset=reset if type(reset) is int else None)
                if status == "rejected":
                    self.failure = dict(reason="quota")
        elif kind == "result":
            if any(name != self.model for name in data.get("modelUsage", {})):
                self.fail("selection")
            self.result = data
            self.report("received")
        elif kind == "stream_event":
            event = data["event"]
            if event["type"] == "content_block_start":
                block = event["content_block"]
                self.stage = ("searching" if block.get("name") == "WebSearch" else
                              "reasoning" if block["type"] == "thinking" else "writing")
                self.report(self.stage)
            elif event["type"] == "content_block_delta":
                self.report(self.stage)
            elif event["type"] == "message_delta":
                tokens = event.get("usage", {}).get("output_tokens")
                self.report("response_part", tokens=tokens if type(tokens) is int else None)
        elif kind in ("assistant", "user", "system"):
            if data.get("model", self.model) != self.model or data.get("effort", self.effort) != self.effort:
                self.fail("selection")
            self.report("working")

    def _claude_check(self, pending):
        if not self.verified:
            return "starting"
        state = "responding" if self.responding else "unconfirmed"
        if not pending and not self.result and not self.failed:
            self.probe += 1
            self.responding = False
            request = dict(type="control_request", request_id=f"health-{self.probe}",
                           request=dict(subtype="get_settings"))
            pending.extend((canonical(request) + "\n").encode())
        return state

    def _frames(self, pipe, stderr, buffer, poll):
        """Decode complete JSON lines only. Diagnostics never enter the event payload."""
        chunk = os.read(pipe.fileno(), 65536)
        if not chunk:
            poll.unregister(pipe)
        buffer.extend(chunk)
        while buffer:
            end = buffer.find(b"\n")
            if end < 0:
                if len(buffer) > _LIMIT:
                    self.fail("output_limit")
                if chunk:
                    break
                end = len(buffer)
            if end > _LIMIT:
                self.fail("output_limit")
            line = bytes(buffer[:end])
            del buffer[:end+1]
            if not line:
                continue
            if pipe is stderr:
                diagnosis = _diagnosis(line)
                if not self.failed and diagnosis["reason"] != "provider":
                    self.failure = diagnosis
                continue
            try:
                data = json.loads(line)
            except ValueError:
                continue
            if isinstance(data, dict):
                yield data

    def _message(self, data, codex, pending, prompt):
        if codex:
            codex.event(data)
            return
        verified = self.verified
        self._claude_event(data)
        if self.verified and not verified:
            message = dict(type="user", message=dict(role="user", content=prompt))
            pending.extend((canonical(message) + "\n").encode())

    def read(self, process, prompt, *, schema=None):
        """Keep reading during writes, including while a large request is in flight."""
        self.report("starting")
        codex = CodexSession(self, prompt, schema) if schema is not None else None
        pending = codex.outbox if codex else bytearray()
        if not codex:
            for name, action in (("init", "initialize"), ("settings", "get_settings")):
                pending.extend((canonical(dict(type="control_request", request_id=name,
                                               request=dict(subtype=action))) + "\n").encode())
        heartbeat = monotonic() + _HEARTBEAT
        buffers = {process.stdout: bytearray(), process.stderr: bytearray()}
        with DefaultSelector() as poll:
            for pipe in buffers:
                poll.register(pipe, EVENT_READ)
            os.set_blocking(process.stdin.fileno(), False)
            while True:
                if self.activity:
                    self.activity.check()
                code = process.poll()
                if code is not None:
                    # A final reply or error may still be buffered after exit.
                    pending.clear()
                    if not process.stdin.closed and process.stdin in poll.get_map():
                        poll.unregister(process.stdin)
                if monotonic() >= heartbeat and code is None:
                    state = codex.check() if codex else self._claude_check(pending)
                    if self.activity:
                        self.activity.heartbeat(state)
                    heartbeat = monotonic() + _HEARTBEAT
                if pending and process.stdin not in poll.get_map():
                    poll.register(process.stdin, EVENT_WRITE)
                ready = poll.select(.25 if code is None else 0)
                for key, mode in ready:
                    pipe = key.fileobj
                    if mode == EVENT_WRITE:
                        if pipe.closed:
                            continue
                        try:
                            del pending[:os.write(pipe.fileno(), pending)]
                        except BrokenPipeError:
                            self.fail("connection")
                        if not pending:
                            poll.unregister(pipe)
                        continue
                    for data in self._frames(pipe, process.stderr, buffers[pipe], poll):
                        self._message(data, codex, pending, prompt)
                        if codex and self.result is not None:
                            self.report("provider_complete")
                            return self.result
                        if (self.result or self.failed) and not process.stdin.closed:
                            pending.clear()
                            if process.stdin in poll.get_map():
                                poll.unregister(process.stdin)
                            process.stdin.close()
                # A child may inherit the pipes. Drain available frames, but never
                # wait indefinitely after the owner has exited or stdout has closed.
                if code is not None and not ready:
                    break
                if process.stdout not in poll.get_map() and code is None:
                    try:
                        process.wait(timeout=.25)
                    except subprocess.TimeoutExpired:
                        self.fail("connection")
        if code or self.failed or codex or not (self.verified and self.result):
            self.fail(**(self.failure or dict(reason="connection" if codex else "provider")), exit_code=code)
        self.report("provider_complete", exit_code=code)
        return self.result
