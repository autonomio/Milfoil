"""clingo: what follows from the rules in every case that is still possible, and which unknown fact turns it over.

The agent writes facts, rules and exceptions in clingo's own language, each with its source, and declares as an unknown
every fact nobody has stated that could matter. clingo works through every combination of the unknowns. A fact that is
neither stated nor declared counts as not so, which is the main risk, so every result names the facts a rule read that
way and says whether any of them would change the answer.

The program runs in a process of its own that can open no file, with its memory watched from here. clingo's own parser
reads it there, and nothing is grounded until every statement has passed the checks in _clingo_run. Limits count steps,
never seconds: ground statements with each combination of values a rule goes through, conflicts, models, and the atoms
read from them or, with their terms, for their numbers. So a repeat gives the same answer, byte for byte, however busy
the computer is.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import selectors
import signal
import site
import subprocess
import sys
import tempfile
import time

from .. import usage
from ..solver_evidence import Claim, Evidence
from . import Card


NAME, KIND, ORDER = "clingo", "consequence", 60
ASKS = "What follows from the rules?"
ALWAYS = "Always works out what follows in every case still possible, and which unknown fact turns the answer over."
CANNOT = "Can't know a fact nobody stated."
# Reaching the memory or the computing limit is an error, so neither ever changes an answer.
MEMORY, SECONDS, GROUND, CONFLICTS, MODELS, NAMED = 1 << 30, 120, 200_000, 400_000, 300_000_000, 4_000_000
# Seconds the process may sleep without computing anything, which only a fault could cause. A process that waits for
# the computer or the disk is never stopped for it: a busy computer only slows it down.
WAITING = 300
STARVED = 3_600  # seconds the process may get no time on the computer at all, whatever it waits for: a backstop for faults
ANSWER, SAID = 16 << 20, 600  # bytes read from the process at most, and characters kept of what it says went wrong
# Reads from its pipes once the process has ended. What it wrote is in them already, a pipe's worth at most, so a few
# reads take it all. Only something it left behind could keep them full, and it is not waited for.
DRAINED = 64
UNKNOWNS, ENTRIES, TEXT, TOTAL, SHOWS = 10, 80, 600, 30_000, 256 << 10
LISTED, WORDS = 8, 240  # atoms named in a list of what follows, as a sentence names them, and characters for one atom's words
CHILD = Path(__file__).with_name("_clingo_run.py")

FORMAT = (
    '{"facts":[{"text":"...","source":"..."}],"unknowns":[{"text":"{ ... }.","means":"..."}],"rules":[{"text":"...","means":"...",'
    '"source":"..."}],"ask":["name/arity"],"words":{"name/arity":"... {0} ... {1}"}}, each text in clingo\'s own language, plain ASCII. '
    'Names of things start with a small letter, variables with a capital. facts are what someone stated as so: atoms with a full '
    'stop, such as married(husband). or child(aunt,(son;daughter)). for both children at once; without the inner brackets a ; splits '
    'the whole list. Several may share one entry and its source. rules hold one rule '
    'each, with means, what it says in plain words, and source, where it comes from: a law and its section, a policy, what the person '
    'said, or "usual" for what is usual in the world. Write an exception with not in the rule it overrides, as in spouse(H) :- married(H), '
    'not separated(H). An amount with an exception is two rules: pay(220) :- owed, not halved. and pay(110) :- owed, halved. '
    'Write what is forbidden as a rule without a head, as in :- works(anna,7,_). A choice such as { works(P,D) : person(P) } = 2 :- '
    'day(D). is a rule too. Every variable in a rule needs its value from an atom in that rule that is not under not, or from =, as in '
    'Y = X*2. unknowns are the '
    'facts nobody has stated that could change the answer, one atom without variables each, written as a choice: { court_separation }. '
    'or, when it can only be so sometimes, { adopted(aunt,son) } :- step(aunt,son). Their means reads after "whether", such as "a court made a '
    'separation order". Add "usual":true to one that is usually so. Declare up to 10, so at most 1,024 combinations, and Milfoil works '
    'out every one of them in advance. Anything neither stated nor declared counts as not so, so declare whatever could matter. No fact '
    'or rule may make an unknown true, and every atom a rule reads must be stated, made by a rule or declared. ask lists the predicates '
    'that answer the question, as name/arity such as gets/2, or is [] to ask only whether the rules can all hold at once; then, where '
    'they cannot, the result names the fewest facts or rules to give up. words, optional, puts any predicate into plain words, with '
    '{0}, {1} for its arguments, as in "gets/2":"{0} gets £{1}". claim, optional, is one atom the person expects to follow, such as '
    'most(husband). The result then says whether it follows in every case, in some or in none. Add "fixed":true to a fact or rule '
    'nobody could change, such as who is in the group or the days of the week, so it is never offered to give up. Numbers are whole, below 100,000,000. Write '
    'money in whole units, such as pounds, and name the unit in words. A division drops its remainder. #include, #script, @functions, '
    '#show, #const, #external, #program, #minimize and theory atoms are refused, and names that start with _ are kept for Milfoil. '
    'Ordering terms nested deep, such as a list built by recursion, with <, <=, >, >=, #min or #max, costs clingo the square of '
    'their depth and stops at a count: compare a number instead, such as the step. For '
    'example: {"facts":[{"text":"bird(tweety;pingu).","source":"the question"},{"text":"penguin(pingu).","source":"the question"}],'
    '"unknowns":[{"text":"{ injured(tweety) }.","means":"Tweety is injured"}],"rules":[{"text":"flies(X) :- bird(X), not penguin(X), '
    'not injured(X).","means":"birds fly unless they are penguins or injured","source":"usual"}],"ask":["flies/1"],'
    '"words":{"flies/1":"{0} flies"}}')
GUIDE = (
    "It asks what follows from the rules in every case still possible, and which unknown fact turns the answer over. "
    "Find out first the rules really in force, with their exceptions, each with its source: the law and its section, the policy, "
    "or what the people themselves agreed. Then list every fact the answer could turn on that nobody has stated, and declare each "
    "as an unknown, because clingo counts anything unstated as not so. Before sending, ask the doubter's question yourself: which "
    "fact or rule does this answer take for granted? Declare it, or state it with its source. Go as deep as every combination of "
    "the unknowns, and, where no case fits, the fewest rules to give up. Bring back what follows in every case and in some, the "
    "unknown that turns it over with the answer either way, and details.silent: the facts nobody stated that a rule read as not "
    "so. If one would change the answer, find out whether it is so, or ask the person, and run again with it as a fact. Going "
    "through the motions is writing the answer in as a fact, declaring no unknowns or only ones that cannot matter, leaving out "
    "sources, and leaving a fact the answer hangs on to the closed world. clingo cannot know a fact nobody stated, and a count of "
    "cases is never a chance.")
_LIMITATIONS = (
    "Anything nobody stated counts as not so.",
    "It checks the rules as written. It cannot tell whether they are the rules in force.",
    "Its numbers are whole, and a division drops its remainder.",
)
_SIGNATURE = re.compile(r"-?[a-z][A-Za-z0-9_']*/(0|[1-9][0-9]?)")
_PLACE = re.compile(r"\{(\d)\}")


# The binding, checked before anything runs.

def _words(value, what, high=200):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= high or any(c in value for c in "\n\r\t"):
        size = f" It has {len(value):,}." if isinstance(value, str) and len(value.strip()) > high else ""
        raise ValueError(f"{what} must be one line of plain words, up to {high} characters.{size} Say it shorter")
    return " ".join(value.split())


def _clingo(value, what):
    """Text in clingo's language: plain characters only, so what clingo reads is what anyone reads."""
    if not isinstance(value, str) or not 2 <= len(value.strip()) <= TEXT:
        raise ValueError(f"{what} must be clingo text of 2 to {TEXT} characters")
    if not all(" " <= c <= "~" or c in "\n\t" for c in value):
        bad = next(c for c in value if not (" " <= c <= "~" or c in "\n\t"))
        raise ValueError(f"{what} holds {bad!r}. clingo text takes plain characters only. Put words for the reader in means")
    return value.replace("\t", " ").strip()


def _entries(value, what, low, high, keys, optional):
    if not isinstance(value, list) or not low <= len(value) <= high:
        raise ValueError(f"{what} must be a list of {low} to {high} entries")
    found = []
    for number, entry in enumerate(value):
        where = f"{what}[{number}]"
        if not isinstance(entry, dict) or not set(keys) <= set(entry) or not set(entry) <= {*keys, *optional}:
            extra = f", and may have {', '.join(optional)}" if optional else ""
            raise ValueError(f"{where} needs {', '.join(keys)}{extra}, and nothing else")
        row = dict(text=_clingo(entry["text"], f"{where}.text"))
        for key in ("means", "source"):
            if key in entry:
                row[key] = _words(entry[key], f"{where}.{key}")
        for key in ("fixed", "usual"):
            if key in entry:
                if type(entry[key]) is not bool:
                    raise ValueError(f"{where}.{key} must be true or false")
                if entry[key]:
                    row[key] = True
        found.append(row)
    return found


def binding(parameters):
    """The agent's binding, checked: the job for clingo, with what the reader needs beside it."""
    known = {"facts", "unknowns", "rules", "ask", "words", "claim"}
    if not isinstance(parameters, dict) or not {"facts", "unknowns", "rules", "ask"} <= set(parameters) <= known:
        given = sorted(set(parameters) - known) if isinstance(parameters, dict) else []
        raise ValueError("clingo needs facts, unknowns, rules and ask, and may have words and claim" +
                         (f". It does not know {', '.join(given)}" if given else ""))
    facts = _entries(parameters["facts"], "facts", 0, ENTRIES, ("text", "source"), ("means", "fixed"))
    unknowns = _entries(parameters["unknowns"], "unknowns", 0, UNKNOWNS, ("text", "means"), ("source", "usual"))
    for row in unknowns:  # means reads after "whether", so a "whether" of its own would be said twice
        if row["means"].lower().startswith("whether ") and len(row["means"]) > 8:
            row["means"] = row["means"][8:]
    rules = _entries(parameters["rules"], "rules", 1, ENTRIES, ("text", "means", "source"), ("fixed",))
    if sum(len(row["text"]) for row in (*facts, *unknowns, *rules)) > TOTAL:
        raise ValueError(f"facts, unknowns and rules hold up to {TOTAL:,} characters together. Split the question")
    ask = parameters["ask"]
    if not isinstance(ask, list) or len(ask) > 12 or not all(isinstance(item, str) and _SIGNATURE.fullmatch(item) for item in ask) \
            or len(set(ask)) != len(ask):
        raise ValueError('ask lists up to 12 different predicates as name/arity, such as ["gets/2"], or is [] to ask only '
                         'whether the rules can all hold')
    words = parameters.get("words", {})
    if not isinstance(words, dict) or len(words) > 24:
        raise ValueError('words maps up to 24 predicates to plain words, such as {"gets/2":"{0} gets £{1}"}')
    checked = {}
    for signature, text in words.items():
        if not _SIGNATURE.fullmatch(signature):
            raise ValueError(f"words names {signature[:40]!r}. Name a predicate as name/arity, such as gets/2")
        text = _words(text, f"words[{signature!r}]", 120)
        arity = int(signature.rsplit("/", 1)[1])
        places = _PLACE.findall(text)
        if any(int(n) >= arity for n in places) or {"{", "}"} & set(_PLACE.sub("", text)):
            raise ValueError(f"words[{signature!r}] may use " + (f"{{0}} to {{{arity - 1}}}" if arity else "no braces") +
                             f" for the arguments of {signature}, and no other braces")
        checked[signature] = text
    claim = parameters.get("claim")
    if claim is not None:
        claim = _clingo(claim, "claim").removesuffix(".").strip()
    return dict(facts=facts, unknowns=unknowns, rules=rules, ask=list(ask), words=dict(sorted(checked.items())), claim=claim)


# The process.

def _clock(shown):
    """Seconds from the time ps prints: 1:02.50, 01:02:03 or 2-01:02:03."""
    days, _, rest = shown.rpartition("-")
    seconds = 0.0
    for part in rest.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds + int(days or 0) * 86_400


_READY = {"R", "D", "U"}  # runnable, or waiting on the disk: D on Linux, U on macOS. Anything else waits on nothing it needs.


def _usage(pid):
    """What a process holds now, in bytes, how many seconds it has computed so far, and whether it waits only for the
    computer: runnable, or waiting on the disk, which on a busy computer can last minutes without a second computed.
    None for what cannot be read.

    Linux gives a thread's state in its own /proc/PID/task/TID/stat, and the process is ready if any thread is. On macOS
    usage.darwin reads each thread's state from libproc, and ps, where that cannot be read, gives that of the readiest."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        held = int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
        seconds = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, IndexError, ValueError):
        if (seen := usage.darwin(pid)) is not None:
            return seen.held, seen.seconds, seen.running or seen.disk
        shown = usage.shown(pid, "rss=,time=,state=")
        try:
            return int(shown[0]) * 1024, _clock(shown[1]), shown[2][:1] in _READY
        except (IndexError, ValueError):
            return 0, None, None
    states = {fields[0][:1]}
    try:
        for task in Path(f"/proc/{pid}/task").iterdir():
            states.add(task.joinpath("stat").read_text().rsplit(")", 1)[1].split()[0][:1])
    except (OSError, IndexError):
        pass  # A thread that ended while it was read. The process's own state stands.
    return held, seconds, bool(states & _READY)


class _Watched:
    """A process of its own, with everything it starts, stopped at most once, and why."""

    def __init__(self, process):
        self.process, self.why, self.stopped = process, None, False

    def stop(self, why=None):
        if self.stopped:
            return
        self.stopped, self.why = True, why
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # It has ended already, and may not have been waited for yet.


def _isolated(job):
    """Run a job in a process of its own, with none of this one's settings, keys or files, and its memory watched from here.

    Nothing here counts the time a process takes: a busy computer only slows it down. One clock runs only while the
    process sleeps without computing anything, which only a fault could cause: a process that waits for the computer or
    the disk is never stopped by it. Another stops a process that gets no time on the computer at all for an hour, so
    a computer too busy ever to run it cannot hold this one for good. Both read the real time. At most ANSWER bytes are
    read of what the process answers, and the last few thousand of what it says beside it. Once it has ended, or been
    stopped, nothing waits on its pipes, whatever it left behind holding them open."""
    with tempfile.TemporaryDirectory(prefix="milfoil-") as box:
        env = dict(PATH="/usr/bin:/bin", HOME=box, TMPDIR=box, LANG="C.UTF-8", PYTHONUSERBASE=site.getuserbase())
        process = subprocess.Popen([sys.executable, "-B", "-P", str(CHILD)], cwd=box, env=env, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        watched = _Watched(process)
        given = json.dumps(job | dict(limits=dict(ground=GROUND, conflicts=CONFLICTS, models=MODELS, named=NAMED, seconds=SECONDS,
                                                  answer=ANSWER))).encode()
        out, problem, sent, ended, drained = bytearray(), bytearray(), 0, False, 0
        computed, look = None, 0.0
        since = starved = time.monotonic()  # when it last did anything but sleep, and when it last computed
        try:
            with selectors.DefaultSelector() as selector:
                for pipe, event in ((process.stdin, selectors.EVENT_WRITE), (process.stdout, selectors.EVENT_READ),
                                    (process.stderr, selectors.EVENT_READ)):
                    os.set_blocking(pipe.fileno(), False)
                    selector.register(pipe, event)
                while selector.get_map() and watched.why is None:  # Once it is stopped, nothing it says changes why.
                    events = selector.select(timeout=0.1)
                    for key, _ in events:
                        if key.fileobj is process.stdin:
                            try:
                                sent += os.write(key.fd, given[sent:sent + (1 << 16)])
                            except BlockingIOError:
                                continue
                            except BrokenPipeError:
                                sent = len(given)  # It stopped reading. What it says, or its end, tells why.
                            if sent >= len(given):
                                selector.unregister(process.stdin)
                                process.stdin.close()
                            continue
                        try:
                            chunk = os.read(key.fd, 1 << 16)
                        except BlockingIOError:
                            continue
                        if not chunk:
                            selector.unregister(key.fileobj)
                        elif key.fileobj is process.stdout:
                            out += chunk
                            if len(out) > ANSWER:
                                selector.unregister(process.stdout)
                                watched.stop("answer")
                        else:
                            problem += chunk
                            del problem[:-4096]
                    if ended:
                        drained += 1
                        if not events or drained > DRAINED:
                            break  # All it wrote has been read. Only something it left behind could hold the pipes open.
                        continue
                    if process.poll() is not None:
                        ended = True
                        watched.stop()  # Anything it left behind in its group would hold the pipes open.
                        if not process.stdin.closed:
                            selector.unregister(process.stdin)  # Nothing is left to read what it was given.
                            process.stdin.close()
                        continue
                    now = time.monotonic()
                    if now < look:
                        continue
                    look = now + 0.1  # often enough that memory cannot grow far past MEMORY between two looks
                    held, seconds, ready = _usage(process.pid)
                    if held > MEMORY:
                        watched.stop("memory")
                    if seconds is not None and seconds != computed:
                        computed, since, starved = seconds, now, now
                    elif ready:
                        since = now  # It waits for the computer or the disk, as on a busy computer, and is not stuck.
                    if now - since > WAITING:
                        watched.stop("waiting")
                    elif now - starved > STARVED:
                        watched.stop("starved")
        finally:
            if process.poll() is None:
                watched.stop("ended")
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass  # Killed, but not yet given the time to end. It ends when it is, and nothing here waits for it.
            for pipe in (process.stdin, process.stdout, process.stderr):
                if not pipe.closed:
                    pipe.close()
    if watched.why == "waiting":
        raise ValueError(f"clingo's process computed nothing for {WAITING} second{'s' if WAITING != 1 else ''} and was stopped")
    if watched.why == "starved":
        raise ValueError(f"clingo's process got no time on the computer for {STARVED:,} second{'s' if STARVED != 1 else ''} and was "
                         "stopped. Run it again when the computer is less busy")
    if watched.why == "memory":
        raise ValueError(f"clingo needed more than {MEMORY >> 20:,} MB of memory. Narrow the ranges, such as 1..1000, or split the question")
    if watched.why == "answer":
        raise ValueError(f"clingo's answer ran past {_in_bytes(ANSWER)}, more than Milfoil reads. Ask about fewer predicates, or split "
                         "the question")
    if process.returncode in (-signal.SIGXCPU, -signal.SIGKILL):
        raise ValueError(f"clingo was stopped after {SECONDS} second{'s' if SECONDS != 1 else ''} of computing. Narrow the ranges or "
                         "declare fewer unknowns")
    crashed = {-signal.SIGSEGV: "SIGSEGV", -signal.SIGBUS: "SIGBUS"}.get(process.returncode)
    if crashed:  # Its own stack can run out on a term nested very deep, wherever it goes through one; nothing says where it was.
        raise ValueError(f"clingo itself crashed ({crashed}). Terms nested very deep can do this, when rules build a term on itself "
                         "step after step. Nest the terms less deeply" +
                         (". A fault outside the rules can end it so too, such as clingo's own files changing while it runs"
                          if crashed == "SIGBUS" else ""))
    said = " ".join(problem.decode("utf-8", "replace").split())
    if process.returncode or not out.strip():
        if not said:
            raise ValueError("clingo's process ended without an answer" + (f", with code {process.returncode}" if process.returncode else ""))
        raise ValueError(f"clingo could not run. {said[-300:]}")
    try:
        got = json.loads(out)
    except (ValueError, RecursionError):  # RecursionError: nested deeper than json can follow
        got = None
    if not isinstance(got, dict):
        raise ValueError("clingo's process gave an answer Milfoil cannot read")
    return got


# What the run found, in the reader's words. Nothing here searches: it reads what clingo returned.

def _value(part):
    kind, value = part
    if kind == "n":
        return f"{value:,}" if abs(value) >= 10_000 else str(value)
    if kind == "c":
        return value.replace("_", " ")
    return value


def _listed(items, last="and", count=None):
    """Items as a sentence lists them: the first LISTED, or one fewer and how many more. count is how many there are,
    where items holds only the first of them, so only what is named needs putting into words."""
    items = list(items)
    count = len(items) if count is None else count
    if count > LISTED:
        items = [*items[:LISTED - 1], f"{count - LISTED + 1} more"]
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} {last} {items[-1]}"


def _upper(text):
    return text[:1].upper() + text[1:]


def _cut(text, most=WORDS):
    """Text no longer than most characters, cut where it would run past them."""
    return text if len(text) <= most else text[:most - 1] + "…"


def _bits(mask):
    return mask.bit_count()


class _Answer(tuple):
    """One answer as the process lists it, what must hold and what may, each kept as a set too, for looking an atom up,
    and with its hash worked out once. Looking an atom up in the tuples instead took the atoms that may hold times those
    that must, for each sentence. What a reading makes of an answer the reading keeps, for it is that reading's own."""

    def __new__(cls, must, may):
        answer = super().__new__(cls, (tuple(must), tuple(may)))
        answer.musts, answer.mays, answer.kept = frozenset(answer[0]), frozenset(answer[1]), {}
        return answer

    def __hash__(self):
        found = self.kept.get("hash")
        if found is None:
            found = self.kept["hash"] = tuple.__hash__(self)
        return found


class _Reading:
    """What one run found, with each answer and case put into words."""

    def __init__(self, job, got, numbers=None):
        self.job, self.got = job, got
        # The claim as clingo writes it, so gets(son, 220) is the atom gets(son,220) of the answers
        self.atoms, self.words, self.claim = got.get("atoms", {}), job["words"], got.get("claim", job["claim"])
        self.asked = set(job["ask"])
        self.unknowns = job["unknowns"]
        self.answers = [_Answer(row["must"], row["may"]) for row in got["answers"]]
        self.combos = {mask: (opened, answer) for mask, opened, answer in got["combos"]}
        self.cases = {mask: answer for mask, (_, answer) in self.combos.items() if answer >= 0}
        self.usual = sum(1 << k for k, row in enumerate(self.unknowns) if row.get("usual"))
        self.reference = min(self.combos, key=lambda mask: (_bits(mask ^ self.usual), mask)) if self.combos else None
        self._outcomes, self._asked, self._numbers = {}, {}, {}  # each combination's outcome, and each answer's asked and number
        # Each distinct outcome as a number. A number stands for an outcome only among the readings that share this table,
        # so readings whose outcomes are set beside each other are given one table, as the push's two are.
        self._judged = {} if numbers is None else numbers

    def answer(self, mask):
        """The answer of one combination: what must hold and what may, or None where the rules rule it out."""
        index = self.combos[mask][1]
        return self.answers[index] if index >= 0 else None

    def template(self, atom):
        """The words given for an atom's predicate, or None."""
        signature, _ = self.atoms.get(atom, (None, []))
        if signature is None and "(" not in atom:
            signature = f"{atom}/0"  # An atom without arguments needs no reading to find its words.
        return self.words.get(signature)

    def say(self, atom):
        """An atom in words, no longer than WORDS characters, however long its arguments or however often its words
        name them."""
        template = self.template(atom)
        if template is None:
            return _cut(atom)
        values = [_cut(_value(part)) for part in self.atoms.get(atom, (None, []))[1]]
        return _cut(_PLACE.sub(lambda match: values[int(match[1])], template))

    def claimed(self, answer):
        """The claim, and whether it holds in a case, in words."""
        truth = self.truth(answer)
        if truth == "ruled out":
            return "no case fits the rules"
        words = self.say(self.claim)
        return {"yes": words, "no": f"it is not so that {words}", "open": f"{words} or not, as the case goes"}[truth]

    def zero(self):
        """The atoms without arguments that were asked about: a yes or no each, so their no is said too."""
        return [signature.removesuffix("/0") for signature in self.job["ask"] if signature.endswith("/0")]

    def shown(self, atoms):
        return tuple(atom for atom in atoms if self.atoms.get(atom, [None])[0] in self.asked)

    def asked_of(self, answer):
        """What was asked of an answer: what must hold, and what may hold besides, worked out once for each answer."""
        found = self._asked.get(answer)
        if found is None:
            musts = answer.musts
            found = self._asked[answer] = (self.shown(answer[0]), self.shown(atom for atom in answer[1] if atom not in musts))
        return found

    def holds(self, answer):
        return [self.say(atom) for atom in self.asked_of(answer)[0]]

    def also(self, answer):
        return [self.say(atom) for atom in self.asked_of(answer)[1]]

    def told(self, answer, against=None):
        """An answer in words: what holds in the case, what may hold as well, and what no longer holds of what held in
        the answer it is set against."""
        if answer is None:
            return "no case fits the rules"
        if not self.asked:
            return "the rules can all hold"
        musts, mays = self.asked_of(answer)  # only the atoms a sentence names are put into words
        holds, also = [self.say(atom) for atom in musts[:LISTED]], [self.say(atom) for atom in mays[:LISTED]]
        gone = [atom for atom in self.zero() if atom not in answer.mays]
        if against is not None and not musts and not mays:
            named = set(gone)
            for atom in self.asked_of(against)[0]:
                if atom not in answer.mays and atom not in named:
                    gone.append(atom)
                    named.add(atom)
        nots = [self.say(atom) for atom in gone[:LISTED]]  # as many named as any list names, not every one gone
        if len(gone) > LISTED:
            nots[LISTED - 1:] = [f"any of {len(gone) - LISTED + 1} more holds"]
        parts = [_listed(holds, count=len(musts))] if musts else []
        if mays:
            parts.append(also[0] + " may hold" if len(mays) == 1 else f"any of these may hold: {_listed(also, 'or', len(mays))}")
            if musts:
                parts[-1] = parts[-1].replace(" hold", " hold as well", 1)
        if nots:
            parts.append("it is not so that " + " nor that ".join(nots))
        return ", and ".join(parts) if parts else "none of what was asked holds"

    def besides(self, answer):
        """What else that was asked holds in a case, beside the claim, in words, or nothing."""
        if answer is None:
            return ""
        musts, mays = (tuple(atom for atom in atoms if atom != self.claim) for atoms in self.asked_of(answer))
        holds, also = [self.say(atom) for atom in musts[:LISTED]], [self.say(atom) for atom in mays[:LISTED]]
        parts = [_listed(holds, count=len(musts))] if musts else []
        if mays:
            parts.append((also[0] + " may hold" if len(mays) == 1 else f"any of these may hold: {_listed(also, 'or', len(mays))}") +
                         (" as well" if musts else ""))
        return ", and ".join(parts)

    def truth(self, answer):
        """Whether the claim holds in a case: yes, no, open (in some ways the case can go and not others), or ruled out."""
        if answer is None:
            return "ruled out"
        return "yes" if self.claim in answer.musts else "open" if self.claim in answer.mays else "no"

    def judged(self, answer):
        """What counts as an answer: whether the claim holds in it, or else all that was asked, as a number that two
        answers share where all that was asked is the same in both, worked out once for each answer. Two readings' numbers
        are the same outcome only where the readings share their table."""
        if self.claim:
            return self.truth(answer)
        if answer is None:
            return None
        found = self._numbers.get(answer)
        if found is None:
            asked = (self.shown(answer[0]), self.shown(answer[1]))
            found = self._numbers[answer] = self._judged.setdefault(asked, len(self._judged))
        return found

    def outcome(self, mask):
        """What counts as the answer of a combination, worked out once for each."""
        if mask not in self._outcomes:
            self._outcomes[mask] = self.judged(self.answer(mask))
        return self._outcomes[mask]

    def ways(self):
        """The combinations an unknown is weighed across: those the rules allow, or, when the only question is whether
        the rules can all hold, every combination that can arise."""
        return self.cases if (self.asked or self.claim) else self.combos

    def turns(self):
        """For each unknown: in how many of the ways the others can fall it changes the answer, out of how many."""
        ways, found = self.ways(), []
        for k in range(len(self.unknowns)):
            bit = 1 << k
            pairs = [(mask, mask | bit) for mask in ways if not mask & bit and mask | bit in ways]
            found.append((sum(self.outcome(a) != self.outcome(b) for a, b in pairs), len(pairs)))
        return found

    def turning(self, k):
        """The pair of combinations nearest the reference, without and with one unknown, where it changes the answer."""
        bit, ways = 1 << k, self.ways()
        pairs = [mask for mask in ways if not mask & bit and mask | bit in ways and self.outcome(mask) != self.outcome(mask | bit)]
        if not pairs or self.reference is None:
            return None
        base = min(pairs, key=lambda mask: (_bits(mask ^ (self.reference & ~bit)), mask))
        return base, base | bit

    def either(self, k):
        """The combination nearest the reference, without and with one unknown, or None if it is never both.
        Combinations the rules allow come first."""
        bit = 1 << k
        if self.reference is None:
            return None
        for ways in (self.ways(), self.combos):
            pairs = [mask for mask in ways if not mask & bit and mask | bit in ways]
            if pairs:
                base = min(pairs, key=lambda mask: (_bits(mask ^ (self.reference & ~bit)), mask))
                return base, base | bit
        return None

    def tour(self):
        """Every combination once, from the reference, each step to the nearest one not yet seen."""
        if self.reference is None:
            return []
        left, path = set(self.combos) - {self.reference}, [self.reference]
        while left:
            here = path[-1]
            step = min(left, key=lambda mask: (_bits(mask ^ here), mask))
            path.append(step)
            left.discard(step)
        return path

    def entry(self, ident):
        """A fact, rule or unknown as the reader knows it: its means, or a fact's own text without its full stop."""
        section = {"f": "facts", "r": "rules", "u": "unknowns"}[ident[0]]
        row = self.job[section][int(ident[1:]) - 1]
        return dict(means=row.get("means") or " ".join(row["text"].split()).removesuffix("."), source=row.get("source", ""))

    def where(self, mask):
        """A combination in words: which unknowns are so in it."""
        n = len(self.unknowns)
        named = [self.unknowns[k]["means"] for k in range(n) if mask >> k & 1]
        if not named:
            return f"if none of the {n} unknowns is so" if n > 1 else f"unless {self.unknowns[0]['means']}" if n else ""
        if len(named) == n:
            return f"if {_listed(named)}"
        if n - len(named) == 1:
            return f"if {_listed(named)}, but not {next(self.unknowns[k]['means'] for k in range(n) if not mask >> k & 1)}"
        return f"if {_listed(named)}, and none of the other unknowns is so"


# Where the search for what to give up ran out: it grounds the rules once more, within what the whole job may still
# spend. The living form says the same.
_RAN_OUT = "The search ran out before it found the fewest rules or facts to give up."


def _give_up_words(reading, found):
    """The fewest rules or facts to give up so a case fits, and a set that cannot all hold, in words. found: what the
    process worked out of them, or None where it did not, as where the search ran out before it had."""
    if found is None:
        return [_RAN_OUT] if reading.got.get("give_up_left") == "stopped" else []
    parts = []
    sets = found.get("give_up") or []
    if sets:
        size = len(sets[0])
        means = [[reading.entry(ident)["means"] for ident in ids] for ids in sets]
        if size == 1:
            fit = "a case fit" if reading.unknowns else "the rest hold"
            parts.append(f"Giving up any one of these would let {fit}: {_listed((m[0] for m in means), 'or')}" +
                         (", among others." if found.get("more") else "."))
        else:
            parts.append(f"The fewest to give up are {size} at a time: " + "; or ".join(_listed(m) for m in means) +
                         ("; among others." if found.get("more") else "."))
    if found.get("clash"):
        parts.append(f"These cannot all hold together: {_listed(reading.entry(ident)['means'] for ident in found['clash'])}.")
    return parts


def _silent(reading):
    """Each fact nobody stated that a rule read as not so, tried as if it were so: its answer in each combination of the
    unknowns it was tried in, and the combinations where that is not the answer the rules give without it."""
    got = reading.got
    same = {answer: answer for answer in reading.answers}  # each answer that is the same as another is that very answer
    answers = [same.setdefault(answer, answer) for answer in (_Answer(row["must"], row["may"]) for row in got.get("silent_answers", []))]
    found = []
    for row in got.get("silent", []):
        tried = {mask: answers[index] if index >= 0 else None for mask, index in row["at"]}
        changes_at = [mask for mask in tried if mask in reading.combos and reading.judged(tried[mask]) != reading.outcome(mask)]
        found.append(dict(atom=row["atom"], by=row["by"], tried=tried, changes_at=changes_at, changes=bool(changes_at)))
    return found


def _lean(reading, silent):
    """What the answer leans on: anything nobody stated counted as not so, and exactly what the run tried of that, where."""
    got, lean = reading.got, "It counts anything nobody stated as not so"
    read = got.get("silent_read", len(silent))
    if not read:
        return lean + "."
    facts = f"{read:,} such fact{'s' if read != 1 else ''}"
    left = got.get("silent_left")
    if left in ("numbers", "grew"):
        why = ("a number could then grow past what clingo's numbers hold" if left == "numbers" else
               f"the rules would then grow past {GROUND:,} ground statements")
        return f"{lean}. Rules read {facts} and none could be tried as so, for {why}."
    if left == "stopped" and not silent and not got.get("silent_wrapped"):
        return f"{lean}. Rules read {facts}, and the search ran out before any could be tried as so."
    tried, wrapped, combos, within = len(silent), got.get("silent_wrapped", 0), len(reading.combos), got.get("silent_in", 0)
    if not combos:
        return f"{lean}. Rules read {facts}, and none was tried as so, for no combination of the unknowns can arise."
    if combos <= 1:
        where = ""
    elif within >= combos:
        where = f", in each of the {combos} combinations of the unknowns"
    elif within == 1:
        where = f", only {reading.where(got['doubted_at'])}"
    else:
        named = reading.where(got["doubted_at"])  # with more than two combinations there are two unknowns or more, so "if …"
        where = (f", in the {within} of the {combos} combinations of the unknowns nearest the one where {named.removeprefix('if ')}"
                 if named.startswith("if ") else f", in {within} of the {combos} combinations of the unknowns")
    which = ("it was" if read == 1 else "each was") if tried == read else f"{tried:,} {'was' if tried == 1 else 'were'}"
    sentence = f"{lean}. Rules read {facts}, and {which} tried as so{', one at a time' if tried > 1 else ''}{where}"
    changed = [row for row in silent if row["changes"]]
    if changed:
        first = changed[0]
        sentence += f": if it were so that {reading.say(first['atom'])}, the answer would change"
        if len(first["tried"]) > 1 and len(first["changes_at"]) < len(first["tried"]):
            mask, more = first["changes_at"][0], len(first["changes_at"]) - 1
            sentence += f" {reading.where(mask)}" + (f" and in {more} more combination{'s' if more != 1 else ''}" if more else "")
        sentence += f", and so it would for {len(changed) - 1} more such fact{'s' if len(changed) != 2 else ''}" if len(changed) > 1 else ""
    elif tried:
        sentence += ": it would not change the answer" if tried == 1 else ": none of them would change the answer"
    sentence += "."
    if wrapped:
        sentence += f" {wrapped} more would drive a number past what clingo's numbers hold, so {'it was' if wrapped == 1 else 'they were'} left out."
    if left == "stopped":
        sentence += " The search ran out before the rest were tried."
    elif tried + wrapped < read:
        sentence += f" The other {read - tried - wrapped:,} were not tried."
    return sentence


def _says(reading, status, turns, hinge, silent):
    """The one line a reader gets: what follows, what turns it over and the answer either way, and what it leans on."""
    job, got = reading.job, reading.got
    n, cases, combos = len(job["unknowns"]), len(reading.cases), len(reading.combos)
    parts = []
    if not cases:
        whatever = f", however the {n} unknowns fall" if n > 1 else f", whether or not {job['unknowns'][0]['means']}" if n else ""
        parts.append((f"No case fits these rules{whatever}" if n else "These rules cannot all hold at once") +
                     f"{', so nothing follows from them' if reading.claim else ''}.")
        parts += _give_up_words(reading, got.get("none"))
    else:
        these = "the one case" if cases == 1 else f"the {cases} cases"
        here = reading.answer(reading.reference)
        if reading.claim:
            claimed = reading.say(reading.claim)
            if reading.template(reading.claim) is None:
                claimed += " holds"
            truths = [reading.truth(reading.answers[index]) for index in reading.cases.values()]
            yes, maybe = truths.count("yes"), truths.count("open")
            rest = reading.besides(here)
            there = (f", and then {rest}" if not n else f"; {reading.where(reading.reference)}, {rest}") if rest else ""
            if status == "supported":
                parts.append(f"{_upper(claimed)} in {'every one of ' if cases > 1 else ''}{these} the rules leave open{there}.")
            elif yes == 0 and maybe == 0:
                parts.append(f"{_upper(claimed)} in none of {these} the rules leave open{there}.")
            elif yes == 0 and cases == 1:  # A case where it may hold and may not, as the case goes, is not a case where it does not.
                parts.append(f"{_upper(claimed)} or not, as the case goes, in the one case the rules leave open{there}.")
            elif yes == 0:
                some = "both" if maybe == cases == 2 else f"all {cases}" if maybe == cases else f"{maybe} of them"
                parts.append(f"{_upper(claimed)} for certain in none of {these} the rules leave open, though it may be so in {some}{there}.")
            else:
                truth = reading.truth(here)
                at = ({"yes": ", as it is", "no": ", but not", "open": ", and either way"}[truth] + f" {reading.where(reading.reference)}"
                      if truth in ("yes", "no", "open") else "")
                also = f", and may be so in {maybe} more" if maybe else ""
                parts.append(f"{_upper(claimed)} in {yes} of {these} the rules leave open{also}{at}{f', and then {rest}' if rest else ''}.")
        elif job["ask"]:
            if len({reading.outcome(mask) for mask in reading.cases}) == 1:
                one = here if here is not None else reading.answers[next(iter(reading.cases.values()))]
                parts.append(f"In {'every one of ' if cases > 1 else ''}{these} the rules leave open, {reading.told(one)}.")
            elif here is None:
                parts.append(f"{_upper(reading.where(reading.reference))}, no case fits the rules. The rules leave {these} open.")
                parts += _give_up_words(reading, dict(got.get("ruled", [])).get(reading.reference))
            else:
                alike = sum(reading.outcome(mask) == reading.outcome(reading.reference) for mask in reading.cases)
                parts.append(f"{_upper(reading.where(reading.reference))}, {reading.told(here)}, as in {alike} of {these} the rules leave open.")
        elif here is None:
            parts.append(f"{_upper(reading.where(reading.reference))}, these rules cannot all hold at once. They can in {cases} of the "
                         f"{combos} combinations of the unknowns.")
            parts += _give_up_words(reading, dict(got.get("ruled", [])).get(reading.reference))
        else:
            parts.append(f"The rules can all hold together in {cases} of the {combos} combinations of the unknowns." if cases < combos
                         else "The rules can all hold together" + (f", however the {n} unknowns fall." if n > 1 else "."))
        if hinge:
            turning = {k: reading.turning(k) for k in hinge}
            first = min(hinge, key=lambda k: (turning[k] is None, turning[k] and _bits(turning[k][0] ^ (reading.reference & ~(1 << k))), k))
            turned, ways = turns[first]
            others = [k for k in hinge if k != first][:2]
            tie = "".join(f", and as much on whether {job['unknowns'][k]['means']}" for k in others)
            if ways == 1:
                sentence = f"It turns on whether {job['unknowns'][first]['means']}{tie}"
            else:
                sentence = (f"It turns most on whether {job['unknowns'][first]['means']}{tie}, {'each changing' if others else 'which changes'} "
                            f"the answer in {turned} of the {ways} ways the other unknowns can fall")
            pair = turning[first]
            if pair and reading.reference in pair:
                there = pair[0] if pair[1] == reading.reference else pair[1]
                lead = "if not" if there == pair[0] else "if so"
                said = reading.claimed(reading.answer(there)) if reading.claim else reading.told(reading.answer(there), here)
                sentence += f": {lead}, {said}"
            elif pair:
                bit = 1 << first
                context = [job["unknowns"][k]["means"] for k in range(n) if pair[0] >> k & 1 and k != first]
                when = f"when {_listed(context)}" if context else "when none of the other unknowns is so"
                without, with_it = reading.answer(pair[0]), reading.answer(pair[1])
                if reading.claim and {reading.truth(without), reading.truth(with_it)} == {"yes", "no"}:
                    sentence += f": {when}, {reading.say(reading.claim)} only if {'not' if reading.truth(without) == 'yes' else 'so'}"
                elif reading.claim:
                    sentence += f": {when}, {reading.claimed(without)} if not, and {reading.claimed(with_it)} if so"
                else:
                    sentence += f": {when}, {reading.told(without)} if not, and {reading.told(with_it, without)} if so"
            parts.append(sentence + ".")
        elif n:
            parts.append(f"None of the {n} unknowns changes it." if n > 1 else f"Whether {job['unknowns'][0]['means']} does not change it.")
        if cases < combos and (job["ask"] or reading.claim):
            parts.append(f"The rules rule out {combos - cases} of the {combos} combinations of the unknowns.")
    parts.append(_lean(reading, silent))
    if got.get("dropped"):
        parts.append(f"A division in {_listed(reading.entry(i)['means'] for i in got['dropped'])} drops its remainder.")
    return " ".join(parts)


def _follows(reading):
    """What holds in every case the rules leave open, and what only in some: the first LISTED of each, in the order a
    sentence names them, each in no more than WORDS characters, and how many more there are."""
    if not reading.cases:
        return dict(every=[], some=[])
    distinct = set(reading.cases.values())  # each answer once, however many cases share it
    musts = [set(reading.shown(reading.answers[index][0])) for index in distinct]
    mays = set().union(*(set(reading.shown(reading.answers[index][1])) for index in distinct))
    # The order the process lists every atom and every answer in, clingo's own but inside nested terms, so a sentence's too
    order = {atom: at for at, atom in enumerate(reading.atoms)}
    ranked = lambda atoms: sorted(atoms, key=lambda atom: (order.get(atom, len(order)), atom))
    every, some = ranked(set.intersection(*musts)), ranked(mays - set.intersection(*musts))
    found = dict(every=[reading.say(atom) for atom in every[:LISTED]], some=[reading.say(atom) for atom in some[:LISTED]])
    if len(every) > LISTED:
        found["every_more"] = len(every) - LISTED
    if len(some) > LISTED:
        found["some_more"] = len(some) - LISTED
    return found


def _shows(reading, turns, hinge, silent, says):
    """Everything the living form needs, already worked out. The page only looks it up."""
    job, got = reading.job, reading.got
    answers = list(reading.answers)
    known = {answer: index for index, answer in enumerate(answers)}
    for row in silent:
        for answer in row["tried"].values():
            if answer is not None and answer not in known:
                known[answer] = len(answers)
                answers.append(answer)
    counted = {}
    for index in reading.cases.values():
        counted[index] = counted.get(index, 0) + 1

    outcome = reading.judged  # what counts as the same answer, as the sentence counts it
    first = {}
    for index, answer in enumerate(answers):
        first.setdefault(outcome(answer), index)
    used = {ident for _, row in got.get("ruled", []) for ids in [*row["give_up"], row.get("clash") or []] for ident in ids}
    if got.get("none"):
        used |= {ident for ids in [*got["none"]["give_up"], got["none"].get("clash") or []] for ident in ids}
    used |= {row["by"] for row in silent} | set(got.get("dropped", []))
    shows = dict(
        says=says,
        unknowns=[dict(means=row["means"], atom=got["unknowns"][k]["atom"], usual=bool(row.get("usual")), arises=got["unknowns"][k]["arises"],
                       source=row.get("source", ""), turns=turns[k][0], ways=turns[k][1]) for k, row in enumerate(job["unknowns"])],
        combos=[[mask, opened, index] for mask, (opened, index) in sorted(reading.combos.items())],
        answers=[dict(told=reading.told(answer), claim=reading.truth(answer) if reading.claim else None,
                      claimed=reading.claimed(answer) if reading.claim else None,
                      besides=reading.besides(answer) if reading.claim else None, same=first[outcome(answer)],
                      cases=counted.get(index, 0), holds=reading.holds(answer), may=reading.also(answer))
                 for index, answer in enumerate(answers)],
        reference=reading.reference, usual=reading.usual, hinge=hinge, tour=reading.tour(),
        ruled={str(mask): dict(give_up=row["give_up"], more=row["more"], clash=row.get("clash")) for mask, row in got.get("ruled", [])},
        ruled_more=got.get("ruled_more", 0), none=got.get("none"),
        **({"give_up_left": got["give_up_left"]} if got.get("give_up_left") else {}),
        entries={ident: reading.entry(ident) for ident in sorted(used)},
        silent=[dict(says=reading.say(row["atom"]), atom=row["atom"], by=row["by"], changes=row["changes"],
                     at={str(mask): -1 if answer is None else known[answer] for mask, answer in row["tried"].items()})
                for row in silent],
        silent_more=max(0, got.get("silent_read", len(silent)) - len(silent)), doubted_at=got.get("doubted_at"),
        claim=reading.say(reading.claim) if reading.claim else None, asked=bool(job["ask"]),
        counts=dict(cases=len(reading.cases), combos=len(reading.combos), unknowns=len(job["unknowns"]), most=1 << UNKNOWNS),
        leans=[_LIMITATIONS[0], *([f"A division in {_listed(reading.entry(i)['means'] for i in got['dropped'])} drops its remainder."]
                                  if got.get("dropped") else [])],
    )
    if _size(shows) > SHOWS:  # Too many different answers to carry in full: each keeps its sentence, which names 8 at most.
        for row in shows["answers"]:
            del row["holds"], row["may"]
    return shows if _size(shows) <= SHOWS else None


def _size(shows):
    """The size of details.shows as Milfoil measures it before it lets evidence through."""
    return len(json.dumps(shows, allow_nan=False))


def digest(job):
    """One short name for a binding, the same wherever it is worked out."""
    return hashlib.sha256(json.dumps(job, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def read(job, got):
    """Status, details and any counterexample, from what the process returned."""
    reading = _Reading(job, got)
    turns = reading.turns()
    top = max((turned for turned, _ in turns), default=0)
    hinge = [k for k, (turned, _) in enumerate(turns) if turned == top] if top else []
    silent = _silent(reading)
    cases, counterexample = reading.cases, None
    none = got.get("none") or {}
    if not cases:
        status = "inconclusive" if reading.claim else "counterexample"
        if not reading.claim:
            counterexample = dict(no_case=True, give_up=[[reading.entry(i)["means"] for i in ids] for ids in none.get("give_up", [])],
                                  clash=[reading.entry(i)["means"] for i in none.get("clash") or []])
    elif reading.claim:
        status = "supported" if {reading.truth(reading.answers[index]) for index in cases.values()} == {"yes"} else "counterexample"
        if status == "counterexample":
            mask = min((mask for mask in cases if reading.truth(reading.answer(mask)) != "yes"),
                       key=lambda mask: (_bits(mask ^ reading.reference), mask))
            counterexample = dict(unknowns={reading.unknowns[k]["means"]: bool(mask >> k & 1) for k in range(len(reading.unknowns))},
                                  claim=reading.truth(reading.answer(mask)), answer=reading.told(reading.answer(mask)))
    else:
        status = "supported"
    says = _says(reading, status, turns, hinge, silent)
    either = {}
    for k, row in enumerate(job["unknowns"]):
        pair = reading.either(k)
        either[row["means"]] = None if pair is None else {
            "if not": reading.told(reading.answer(pair[0])), "if so": reading.told(reading.answer(pair[1])),
            "where": [reading.unknowns[j]["means"] for j in range(len(reading.unknowns)) if pair[0] >> j & 1], "turns": turns[k][0] > 0}
    here = reading.answer(reading.reference) if reading.reference is not None else None
    differ = sum(reading.outcome(mask) != reading.outcome(reading.reference) for mask in reading.combos)
    details = dict(
        says=says, cases=len(cases), combinations=len(reading.combos), unknowns=len(job["unknowns"]),
        follows=_follows(reading), hinge=[job["unknowns"][k]["means"] for k in hinge],
        turns={row["means"]: list(turns[k]) for k, row in enumerate(job["unknowns"])}, either_way=either,
        reference=dict(unknowns=[reading.unknowns[k]["means"] for k in range(len(reading.unknowns)) if (reading.reference or 0) >> k & 1],
                       answer=reading.told(here), claim=reading.truth(here) if reading.claim else None),
        ruled=[dict(unknowns=[reading.unknowns[k]["means"] for k in range(len(reading.unknowns)) if mask >> k & 1],
                    give_up=[[reading.entry(i)["means"] for i in ids] for ids in row["give_up"]],
                    clash=[reading.entry(i)["means"] for i in row["clash"]] if row.get("clash") else None)
               for mask, row in got.get("ruled", [])[:8]],
        # A fact longer than an entry may be could never be stated, so it is cut there, as long words are.
        silent=[dict(atom=_cut(row["atom"], TEXT), says=reading.say(row["atom"]), read_by=reading.entry(row["by"])["means"],
                     changes=row["changes"], fact=_cut(row["atom"] + ".", TEXT), tried_in=len(row["tried"]),
                     changes_where=[reading.where(mask) for mask in row["changes_at"][:LISTED]],
                     **({"changes_more": len(row["changes_at"]) - LISTED} if len(row["changes_at"]) > LISTED else {}),
                     # Every fact tried is tried first where the answer is read, so its answer there is always known.
                     answer=reading.told(row["tried"][got["doubted_at"]]) if got.get("doubted_at") in row["tried"] else None)
                for row in silent],
        silent_read=got.get("silent_read", len(silent)),
        room=dict(differ=differ, of=len(reading.combos)), digest=digest(job),
        search=dict(conflicts=got["conflicts"], ground=got["ground"], models=got.get("models", 0), named=got.get("named", 0)),
    )
    if got.get("dropped"):
        details["dropped_remainder"] = [reading.entry(i)["means"] for i in got["dropped"]]
    if got.get("give_up_left"):
        # The search ran out before it had found what to give up for every combination ruled out, or where none fits.
        details["give_up_left"] = got["give_up_left"]
    details["shows"] = _shows(reading, turns, hinge, silent, says)
    return status, details, counterexample


def run(claim: Claim) -> Evidence:
    """What follows from the agent's rules in every case its unknowns leave open."""
    if not claim.parameters:
        return Evidence(NAME, claim.id, KIND, "skipped", {"reason": "No clingo binding."})
    try:
        job = binding(claim.parameters)
    except ValueError as error:
        return Evidence(NAME, claim.id, KIND, "error", {"error": str(error)})
    if importlib.util.find_spec("clingo") is None:
        return Evidence(NAME, claim.id, KIND, "unavailable", {"dependency": "clingo"})
    try:
        got = _isolated(job)
    except ValueError as error:
        return Evidence(NAME, claim.id, KIND, "error", {"error": str(error)})
    if got.get("unavailable"):
        return Evidence(NAME, claim.id, KIND, "unavailable", {"dependency": "clingo"})
    if "error" in got:
        said = _said(got["error"])
        if got.get("stopped"):
            return Evidence(NAME, claim.id, KIND, "inconclusive", dict(says=f"{said}, so it claims nothing.", stopped=said),
                            _LIMITATIONS)
        return Evidence(NAME, claim.id, KIND, "error", {"error": said})
    status, details, counterexample = read(job, got)
    return Evidence(NAME, claim.id, KIND, status, details, _LIMITATIONS, counterexample)


def _in_bytes(count):
    """A number of bytes in words."""
    return f"{count >> 20:,} MB" if count >= 1 << 20 and not count % (1 << 20) else f"{count:,} bytes"


def _said(error):
    """What the process said went wrong, on one line and no longer than SAID characters."""
    text = " ".join(str(error).split())
    return text if len(text) <= SAID else text[:SAID - 1].rstrip() + "…"


def _answered(job):
    """What clingo found for a job, or a ValueError that says why there is nothing."""
    got = _isolated(job)
    if got.get("unavailable"):
        raise ValueError("clingo is not installed where its process runs")
    if "error" in got:
        raise ValueError(_said(got["error"]))
    return got


def answers_by_case(parameters):
    """What clingo found in each combination of the unknowns, as plain atoms, for a second method to set beside it.

    Keys are the unknowns that are so in a combination. Values are what must hold and what may, or None where the
    rules rule the combination out. A combination that cannot arise at all is left out."""
    job = binding(parameters)
    got = _answered(job)
    reading = _Reading(job, got)
    return {frozenset(got["unknowns"][k]["atom"] for k in range(len(job["unknowns"])) if mask >> k & 1):
            None if (answer := reading.answer(mask)) is None else (frozenset(answer[0]), frozenset(answer[1]))
            for mask in reading.combos}


# The push: a doubter names one silent fact or rule, a stranger says what is usual, and the rules run again with it.

def pushed(parameters, doubt):
    """The binding with one doubt worked in: a fact taken as so, a rule added, a new unknown declared, a declared unknown
    taken as usually so, or nothing changed, where what is usual is what the closed world already took."""
    kinds = {"fact", "rule", "unknown", "usual", "unchanged"}
    if not isinstance(doubt, dict) or len(kinds & set(doubt)) != 1:
        raise ValueError('A doubt is {"fact":"died_before(son).","source":...}, {"rule":...,"means":...,"source":...}, '
                         '{"unknown":"{ will }.","means":...}, {"usual":["step(aunt,son)"]} or {"unchanged":...}')
    changed = {key: list(value) if isinstance(value, list) else value for key, value in parameters.items()}
    if "usual" in doubt:
        atoms = {" ".join(atom.split()) for atom in doubt["usual"]}
        declared = {" ".join(row["text"].split("}")[0].strip(" {").split()): k for k, row in enumerate(changed["unknowns"])}
        if not atoms <= declared.keys():
            raise ValueError(f"usual names {', '.join(sorted(atoms - declared.keys()))}, which is not a declared unknown")
        changed["unknowns"] = [dict(row, usual=True) if k in {declared[atom] for atom in atoms} else row
                               for k, row in enumerate(changed["unknowns"])]
    elif "unchanged" in doubt:
        pass
    elif "fact" in doubt:
        changed["facts"] = [*changed["facts"], dict(text=doubt["fact"], source=doubt.get("source", "the doubter"))]
    elif "unknown" in doubt:
        changed["unknowns"] = [*changed["unknowns"], dict(text=doubt["unknown"], means=doubt.get("means", doubt["unknown"]))]
    else:
        changed["rules"] = [*changed["rules"], dict(text=doubt["rule"], means=doubt.get("means", doubt["rule"]),
                                                    source=doubt.get("source", "the doubter"))]
    return changed


def push(parameters, doubt):
    """Run the rules again with one doubt worked in, and say whether the answer lands inside the room the first run left
    itself.

    The room is every answer the first run gave across the combinations of its unknowns. The answer lands where the new
    run's own reference combination puts it, as a reader would be told. Inside the room it earns 100 less the room's
    width, the share of combinations whose answer already differed from the reference. Outside it earns nothing, and
    the result is labelled with what it leans on."""
    before_job, after_job = binding(parameters), binding(pushed(parameters, doubt))
    before, after = _answered(before_job), _answered(after_job)
    numbers = {}  # one table for both runs, so an outcome is the same number in each, and a different one is not
    old, new = _Reading(before_job, before, numbers), _Reading(after_job, after, numbers)
    room = {old.outcome(mask) for mask in old.combos}
    landed = new.outcome(new.reference) if new.combos else None
    held = new.reference is not None and landed in room
    differ = sum(old.outcome(mask) != old.outcome(old.reference) for mask in old.combos) if old.combos else 0
    width = round(100 * differ / len(old.combos)) if old.combos else 100
    named = (doubt.get("means") or doubt.get("fact") or doubt.get("rule") or doubt.get("unknown") or doubt.get("unchanged")
             or ", ".join(doubt.get("usual", [])))
    return dict(held=held, earned=100 - width if held else 0, width=width, label="held" if held else f"leans on {named}",
                outside=len({new.outcome(mask) for mask in new.combos} - room),
                before=read(before_job, before)[1]["says"], after=read(after_job, after)[1]["says"])


CARD = Card(
    name=NAME, kind=KIND, order=ORDER, library="clingo", asks=ASKS, always=ALWAYS, cannot=CANNOT, run=run, binding=FORMAT,
    guide=GUIDE, hosted=False, packages=("clingo",))
