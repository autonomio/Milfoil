"""One private Codex app-server thread per structured provider call."""

import json
import re
from time import monotonic

from .manifest import canonical


_WRITING_SECONDS = 180
_PAUSE_SECONDS = 10  # Allow jitter between five-second worker observations.
_FILES = re.compile(r'"files"\s*:\s*\[\s*\{')


class CodexSession:
    """Track only our thread and turn. Control replies are separate from model activity."""

    def __init__(self, stream, prompt, schema):
        self.stream = stream
        self.prompt = prompt
        self.schema = schema
        self.thread = self.turn = None
        self.answer = None
        self.probe = 3
        self.pending = False
        self.idle = False
        self.state = "starting"
        self._start_message()
        self.outbox = bytearray()
        self.send("initialize", dict(clientInfo=dict(name="milfoil", version="1")), 1)

    def send(self, method, params, number=None):
        request = dict(method=method, params=params)
        if number is not None:
            request["id"] = number
        self.outbox.extend((canonical(request) + "\n").encode())

    def check(self):
        if self.pending:
            self.state = "unconfirmed"
            self.idle = False
        if self.turn and not self.outbox:
            self.probe += 1
            self.send("thread/read", dict(threadId=self.thread, includeTurns=False), self.probe)
            self.pending = True
        return self.state

    def _start_message(self, phase=None):
        self.watch_answer = self.stream.interpreting and phase != "commentary"
        self.last_delta = None
        self.writing_seconds = self.characters = 0
        self.tail = ""

    def _writing(self, delta):
        """Only charge time between closely spaced fragments of one interpretation."""
        if not self.watch_answer:
            return
        # A requested file can legitimately take much longer than an explanation.
        # Match across fragments without accumulating the unfinished answer.
        window = self.tail + delta
        if _FILES.search(window):
            self.watch_answer = False
            self.tail = ""
            return
        self.tail = window[-64:]
        self.characters += len(delta)
        now = monotonic()
        if self.last_delta is not None and now - self.last_delta <= _PAUSE_SECONDS:
            self.writing_seconds += now - self.last_delta
        self.last_delta = now
        if self.writing_seconds >= _WRITING_SECONDS:
            self.stream.report("provider_warning", reason="unfinished_answer",
                               writing_seconds=int(self.writing_seconds), characters=self.characters)
            # The inquiry's bounded correction loop starts a fresh worker with
            # the saved receipts. Never accept or forward partial provider text.
            raise ValueError("Codex kept writing without finishing. Retry with a concise answer from the "
                             "saved checks. Keep the required findings and use one relevant plot if available.")

    def _status(self, status, *, probe=False):
        kind = status["type"]
        if kind == "active":
            self.state = "waiting" if status.get("activeFlags") else "active"
            self.idle = False
        elif kind == "systemError":
            # The error event carries the cause and whether Codex will retry.
            self.idle = False
            self.state = "unconfirmed"
        elif kind in ("idle", "notLoaded") and probe:
            # An idle notification normally precedes turn/completed. Only two
            # independent reads confirming the missing turn establish a stall.
            if self.idle:
                self.stream.fail("stalled")
            self.idle = True
            self.state = "unconfirmed"

    def _turn(self, turn):
        if self.turn is None:
            self.turn = turn["id"]
            if not isinstance(self.turn, str) or not self.turn:
                self.stream.fail("protocol")
            self.state = "active"
            self.stream.report("working")
        if turn["id"] != self.turn:
            return
        status = turn["status"]
        if status == "inProgress":
            return
        if status != "completed":
            self.stream.error(turn.get("error") or status)
        if self.answer is None:
            self.stream.fail("protocol")
        self.stream.report("received")
        try:
            self.stream.result = json.loads(self.answer)
        except ValueError:
            raise ValueError("Return the structured Milfoil reply as your final message.") from None
        if not isinstance(self.stream.result, dict):
            raise ValueError("Return a JSON object as the final message.")

    def _response(self, data):
        number = data["id"]
        if number == self.probe and self.pending:
            self.pending = False
            if "error" in data:
                self.state = "unconfirmed"
                self.idle = False
                return
            thread = data["result"]["thread"]
            if thread["id"] != self.thread:
                self.stream.fail("protocol")
            self._status(thread["status"], probe=True)
            return
        if number not in (1, 2, 3):
            return
        if "error" in data:
            self.stream.error(data["error"])
        result = data["result"]
        if number == 1:
            self.send("initialized", {})
            self.send("thread/start", dict(ephemeral=True, model=self.stream.model, approvalPolicy="never",
                                           sandbox="read-only"), 2)
        elif number == 2:
            if result["model"] != self.stream.model or result["reasoningEffort"] != self.stream.effort:
                self.stream.fail("selection")
            sandbox = result["sandbox"]
            if sandbox["type"] != "readOnly" or sandbox.get("networkAccess") or result["approvalPolicy"] != "never":
                self.stream.fail("protocol")
            self.thread = result["thread"]["id"]
            if not isinstance(self.thread, str) or not self.thread:
                self.stream.fail("protocol")
            self.send("turn/start", dict(threadId=self.thread, model=self.stream.model, effort=self.stream.effort,
                                         input=[dict(type="text", text=self.prompt, text_elements=[])],
                                         outputSchema=self.schema), 3)
        else:
            self._turn(result["turn"])

    def event(self, data):
        if "id" in data:
            if "method" in data:
                # A non-interactive turn cannot grant permissions or answer questions.
                self.stream.fail("request")
            self._response(data)
            return
        method = data.get("method")
        params = data.get("params", {})
        if not self.thread or params.get("threadId") != self.thread:
            return
        if method in ("turn/started", "turn/completed"):
            self._turn(params["turn"])
        elif method == "thread/closed":
            self.stream.fail("connection")
        elif method == "thread/status/changed":
            self._status(params["status"])
        elif method == "model/rerouted":
            self.stream.fail("selection")
        elif self.turn and params.get("turnId") == self.turn:
            self.idle = False
            if method == "error":
                self._start_message()
                self.stream.error(params["error"], retry=params["willRetry"])
            elif method in ("item/started", "item/completed"):
                item = params["item"]
                kind = item["type"]
                self.last_delta = None
                if kind == "agentMessage" and method == "item/started":
                    self._start_message(item.get("phase"))
                if kind == "agentMessage" and method == "item/completed" and item.get("phase") != "commentary":
                    self.answer = item["text"]
                self.stream.report({"webSearch": "searching", "reasoning": "reasoning",
                                    "agentMessage": "writing"}.get(kind, "working"))
            elif method == "item/agentMessage/delta":
                self._writing(params["delta"])
                self.stream.report("writing")
            elif method in ("item/reasoning/summaryTextDelta", "item/reasoning/textDelta"):
                self.last_delta = None
                self.stream.report("reasoning")
