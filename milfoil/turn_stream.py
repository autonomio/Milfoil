"""Consume provider JSONL without retaining prompts, reasoning, tool inputs or raw errors."""

import json
import os
import re
from selectors import DefaultSelector, EVENT_READ, EVENT_WRITE
from time import monotonic

from .manifest import canonical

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
    "idle": "No provider activity for five minutes. Retry to continue.",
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
    def __init__(self, model, effort, activity, *, messages=_MESSAGES):
        self.model, self.effort = model, effort
        self.activity = activity
        self.messages = messages
        self.result = None
        self.failure = None
        self.failed = False
        self.verified = False
        self.stage = "receiving"

    def report(self, status, **fields):
        if self.activity:
            self.activity.report(status, **fields)

    def fail(self, reason, **fields):
        self.report("provider_error", reason=reason, **fields)
        raise RuntimeError(self.messages[reason])

    def event(self, data):
        kind = data.get("type")
        if kind == "control_response":
            response = data["response"]
            if response.get("request_id") == "settings" and not self.verified:
                applied = response.get("response", {}).get("applied", {})
                if applied.get("model") != self.model or applied.get("effort") != self.effort:
                    self.fail("selection", field="model" if applied.get("model") != self.model else "effort")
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
        elif kind in ("item.started", "item.updated", "item.completed"):
            item = data.get("item", {}).get("type")
            self.report({"web_search": "searching", "reasoning": "reasoning",
                         "agent_message": "writing"}.get(item, "working"))
        elif kind in ("model.rerouted", "model/rerouted", "model_rerouted"):
            self.fail("selection")
        elif kind in ("thread.started", "turn.started", "turn.completed", "assistant", "user", "system"):
            if data.get("model", self.model) != self.model or data.get("effort", self.effort) != self.effort:
                self.fail("selection")
            self.report("received" if kind == "turn.completed" else "working")
        else:
            return False
        return True

    def read(self, process, prompt, timeout, limit, *, claude):
        # Never block on a large stdin write while the CLI is emitting events.
        if claude:
            pending = b"".join((canonical(dict(type="control_request", request_id=name,
                                              request=dict(subtype=action))) + "\n").encode()
                               for name, action in (("init", "initialize"), ("settings", "get_settings")))
        else:
            pending = prompt.encode()
        self.report("starting")
        last = monotonic()
        buffers = {process.stdout: b"", process.stderr: b""}
        with DefaultSelector() as poll:
            for pipe in buffers:
                poll.register(pipe, EVENT_READ)
            os.set_blocking(process.stdin.fileno(), False)
            poll.register(process.stdin, EVENT_WRITE)
            while poll.get_map() or process.poll() is None:
                if self.activity:
                    self.activity.check()
                left = timeout - (monotonic() - last)
                if left <= 0:
                    self.fail("idle", idle_seconds=round(timeout, 2))
                for key, mode in poll.select(min(.25, left)):
                    pipe = key.fileobj
                    if mode == EVENT_WRITE:
                        try:
                            pending = pending[os.write(pipe.fileno(), pending):]
                        except BrokenPipeError:
                            pending = b""
                        if not pending:
                            poll.unregister(pipe)
                            if not claude or self.verified:
                                pipe.close()
                        continue
                    chunk = os.read(pipe.fileno(), 65536)
                    if not chunk:
                        poll.unregister(pipe)
                    lines = (buffers[pipe] + chunk).split(b"\n")
                    buffers[pipe] = lines.pop() if chunk else b""
                    if len(buffers[pipe]) > limit:
                        self.fail("output_limit")
                    for line in lines:
                        if not line:
                            continue
                        if pipe is process.stderr:
                            diagnosis = _diagnosis(line)
                            if not self.failed and diagnosis["reason"] != "provider":
                                self.failure = diagnosis
                            continue
                        if len(line) > limit:
                            self.fail("output_limit")
                        try:
                            data = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(data, dict):
                            continue
                        was_verified = self.verified
                        if self.event(data):
                            last = monotonic()
                        if claude and not was_verified and self.verified:
                            last = monotonic()
                            pending = (canonical(dict(type="user", message=dict(role="user", content=prompt)))+"\n").encode()
                            poll.register(process.stdin, EVENT_WRITE)
        code = process.wait()
        if code or self.failed or (claude and not (self.verified and self.result)):
            self.fail(**(self.failure or dict(reason="provider")), exit_code=code)
        self.report("provider_complete", exit_code=code)
        return self.result
