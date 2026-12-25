"""The ticket for a broken lens. A lens is broken only when it fails on its own worked example, whatever the topic.

A ticket is public, so it says what broke and never whose question met it. It follows the form in .github/ISSUE_TEMPLATE."""

from http.client import HTTPException, HTTPSConnection
import json
import platform
import re
from urllib.parse import quote, urlencode

from pydantic import Field

from formalgen import milfoil as solving
from formalgen.phenomena import FAMILIES, model
from . import __version__, agent, repository
from .manifest import Record, template
from .tracing import destination

HOME = "autonomio/Milfoil"
FORM = "broken-lens.yml"
_ISSUES = f"https://github.com/{HOME}/issues/"
# The form's fields, in its order. A posted ticket has the same headings as one filled in by hand.
FIELDS = dict(lens="Lens", fault="What goes wrong on its own worked example", version="Milfoil and Python",
              topic="The kind of question it was for")


class Broken(Record):
    """A lens that fails on its own worked example."""

    lens: str
    topic: str = Field(description="The kind of question it was for, in one English sentence so general that it says "
                                   "nothing about who asked")


class Ticket(Broken):
    """What the turn keeps of it. A posted ticket has a number. Otherwise the link opens the filled-in form."""

    fault: str
    url: str = Field(pattern=r"^https://github\.com/autonomio/Milfoil/issues/(?:[1-9][0-9]*$|new\?)")
    number: int | None = None


def fault(lens):
    """Why a lens fails on its own worked example, or None when it runs there."""
    with destination():
        response = agent.run(dict(version="milfoil/v1", operation="experiment", action="run", document=template(lens)))
    # A message may name a file on this computer. The ticket keeps the file's own name.
    return None if response["ok"] else re.sub(r"(?:/[^/\s:'\"]+)+/", "", response["message"])[:600]


# Words anyone may use in a ticket, even when the question has them too.
_PLAIN = frozenset("""a about across after again all also always an and another any are as at away back be because become
before being between both but by can case change changes come could day days different do does down each either else end even
every few find first for from gets give goes good group half has have help here high higher how if in into is it its just keep
kind know last later less level like little long longer look low lower make many matter mean might more most move much need
never next no not nothing now number of off often on once one only or other others out over own part people person place point
possible question rather reach same say second see should show side since size small some someone something soon state step still
such system take tell than that the their them then there these they thing things think this those three through time times to
together too toward two under until up use very want was way well were what whatever when where whether which while who whole why
will with within without work works would""".split())
# What a ticket says in general words instead: a person, a pair, a group, a lasting state.
_PERSONAL = re.compile(
    r"\b(i|me|my|mine|we|us|our|ours|you|your|yours|he|him|his|she|her|hers|wife|husband|spouse|girlfriend|boyfriend|fianc\w+|"
    r"partner\w*|marri\w+|divorc\w+|mother|father|mom|mum|dad|parent\w*|son|daughter|child\w*|kid|kids|brother|sister|famil\w+|"
    r"friend\w*|boss|colleague\w*|depress\w+|anxi\w+|suicid\w*|self.harm|addict\w*|alcohol\w*|drug\w*|therap\w+|diagnos\w+|"
    r"disorder\w*|disease\w*|illness\w*|cancer\w*|pregnan\w+|abus\w+|trauma\w*|sex\w*|gay|lesbian|relig\w+|salar\w+|debt\w*|"
    r"bankrupt\w*|lawsuit\w*|arrest\w*|convict\w*)\b", re.I)


def general(text, private, lens):
    """Refuse a ticket that could point to the person who asked. private is everything they wrote in the inquiry."""
    if not 20 <= len(text.strip()) <= 200 or "\n" in text.strip():
        raise ValueError("Give topic as one sentence of 20 to 200 characters")
    if re.search(r"[0-9@#\"“”„«»]|https?:|www\.", text):
        raise ValueError("Keep numbers, quotes, names and links out of topic")
    spec = model(lens).SPEC
    allowed = _PLAIN | set(_words(" ".join([lens, spec["title"], spec["native"]])))
    own = {word for word in _words(private) if len(word) >= 5} | {name.casefold() for name in _names(private)}
    # Two forms of one word share their beginning.
    stems = {word[:6] for word in own - allowed}
    found = [word for word in _words(text) if word not in allowed and (word in own or len(word) >= 5 and word[:6] in stems)]
    found += [match.group().casefold() for match in _PERSONAL.finditer(text)]
    if found:
        raise ValueError("The ticket is public. Say topic so generally that nobody could tell whose question it was, as in "
                         f"how one person's state changes another's. Leave out: {', '.join(dict.fromkeys(found))}")


def _words(text):
    return re.findall(r"[^\W\d_]+", text.casefold())


def _names(text):
    """Words written with a capital, which may be names."""
    return [word for word in re.findall(r"[^\W\d_]{2,}", text) if word[0].isupper() and word.casefold() not in _PLAIN]


def _title(lens):
    return f"Broken lens: {lens}"


def _fields(lens, problem, topic):
    return dict(lens=f"{lens} ({FAMILIES[lens]['name']})", fault=problem,
                version=f"{__version__} on Python {platform.python_version()}, {platform.system()} {platform.machine()}",
                topic=topic)


def body(fields):
    """The text the form would post."""
    return "\n\n".join(f"### {label}\n\n{fields[key]}" for key, label in FIELDS.items())


def _public(path, method="GET", **_):
    """Read what anyone can. A hosted desk has no sign-in that may post here."""
    if method != "GET":
        raise RuntimeError("Nothing here may post.")
    connection = HTTPSConnection("api.github.com", timeout=20)
    try:
        connection.request("GET", "/" + path, headers={"User-Agent": "Milfoil"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError("GitHub rejected the request.")
        return json.loads(response.read())
    except (HTTPException, OSError, ValueError):
        raise RuntimeError("Could not reach GitHub.") from None
    finally:
        connection.close()


def file(lens, problem, topic, *, api=None):
    """Link the open ticket for this lens, else post one, else give the filled-in form for a person to post."""
    api = api or (repository._api if solving.LOCAL else _public)
    fields, title = _fields(lens, problem, topic), _title(lens)
    entry = dict(lens=lens, topic=topic, fault=problem)
    try:
        query = quote(f'repo:{HOME} is:issue is:open in:title "{title}"')
        found = [item for item in api(f"search/issues?q={query}")["items"] if item["title"] == title]
        issue = found[0] if found else api(f"repos/{HOME}/issues", "POST", title=title, body=body(fields))
        return entry | dict(url=f"{_ISSUES}{int(issue['number'])}", number=int(issue["number"]))
    except (RuntimeError, KeyError, TypeError, ValueError):
        return entry | dict(url=f"{_ISSUES}new?" + urlencode(dict(template=FORM, title=title, **fields)), number=None)
