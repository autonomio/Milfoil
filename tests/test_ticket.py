"""A ticket for a broken lens says what broke and never whose question met it."""

from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import yaml

from milfoil import ticket

FORM = Path(__file__).resolve().parents[1] / ".github/ISSUE_TEMPLATE" / ticket.FORM
TOPIC = "How one body warms another over an hour"


class TicketTests(unittest.TestCase):
    def test_a_posted_ticket_has_the_headings_of_the_form(self):
        form = yaml.safe_load(FORM.read_text())
        asked = [part for part in form["body"] if part["type"] in ("input", "textarea")]
        self.assertEqual({part["id"]: part["attributes"]["label"] for part in asked}, ticket.FIELDS)
        self.assertTrue(all(part["validations"]["required"] for part in asked))
        checks, = (part["attributes"]["options"] for part in form["body"] if part["type"] == "checkboxes")
        self.assertTrue(checks and all(option["required"] for option in checks))
        self.assertTrue(ticket._title("heat").startswith(form["title"]))

    def test_a_ticket_never_points_to_the_person_who_asked(self):
        asked = ("My brother Olavi sold the bakery in Turku without asking. I am 43. How do the two of us share a kitchen "
                 "after that auction?")
        for topic in ("How one person's state changes another's over time", "How a gap between two sides closes or stays open",
                      "How heat passes between two bodies that touch"):
            with self.subTest(topic=topic):
                ticket.general(topic, asked, "heat")
        for topic, word in [("How a brother pulls back from the other", "brother"), ("How news of an auction spreads", "auction"),
                            ("How auctions change who talks to whom", "auctions"), ("What Olavi needs from other people", "olavi"),
                            ("How life goes on in turku after a sale", "turku"), ("How a divorced person starts over", "divorced"),
                            ("How my own state changes another's", "my"), ("How a colleague reaches a person", "colleague")]:
            with self.subTest(topic=topic), self.assertRaisesRegex(ValueError, f"Leave out: .*{word}"):
                ticket.general(topic, asked, "heat")
        for topic in ("Too short", "x" * 201, "One line and\nthen another one here", "How it goes for 43 people at once",
                      "See https://example.org for the whole of it", "How “never again” turns into yes"):
            with self.subTest(topic=topic), self.assertRaisesRegex(ValueError, "topic"):
                ticket.general(topic, asked, "heat")

    def test_one_open_ticket_per_lens(self):
        title = "Broken lens: heat"
        api = Mock(return_value=dict(items=[dict(title=title + " again", number=3), dict(title=title, number=4)]))
        found = ticket.file("heat", "boom", TOPIC, api=api)
        self.assertEqual((found["number"], found["url"]), (4, "https://github.com/autonomio/Milfoil/issues/4"))
        api.assert_called_once()
        api = Mock(side_effect=[dict(items=[]), dict(number=9)])
        posted = ticket.file("heat", "boom", TOPIC, api=api)
        self.assertEqual(posted["number"], 9)
        (path, method), data = api.call_args
        self.assertEqual((path, method, data["title"]), ("repos/autonomio/Milfoil/issues", "POST", title))
        for label in ticket.FIELDS.values():
            self.assertIn(f"### {label}\n\n", data["body"])
        self.assertIn(f"### {ticket.FIELDS['fault']}\n\nboom", data["body"])
        ticket.Ticket.model_validate(posted)

    def test_without_a_way_to_post_the_link_opens_the_filled_in_form(self):
        for name, api in (("no sign-in", Mock(side_effect=RuntimeError("gh auth login"))), ("no answer", Mock(return_value=dict()))):
            with self.subTest(name):
                kept = ticket.file("heat", "boom & bust", TOPIC, api=api)
                self.assertIsNone(kept["number"])
                filled = parse_qs(urlsplit(kept["url"]).query)
                self.assertEqual(filled["template"], [ticket.FORM])
                self.assertEqual((filled["fault"], filled["topic"]), (["boom & bust"], [TOPIC]))
                self.assertEqual(filled.keys(), {"template", "title", *ticket.FIELDS})
                ticket.Ticket.model_validate(kept)
        # A hosted desk serves many people and only reads.
        with patch.object(ticket.solving, "LOCAL", False), patch.object(ticket, "HTTPSConnection") as connection, \
                patch.object(ticket.repository, "_api") as signed_in:
            connection.return_value.getresponse.return_value = Mock(status=200, read=lambda: b'{"items": []}')
            self.assertIsNone(ticket.file("heat", "boom", TOPIC)["number"])
            signed_in.assert_not_called()
            self.assertEqual([call.args[0] for call in connection.return_value.request.call_args_list], ["GET"])

    def test_a_lens_is_broken_only_when_its_own_worked_example_fails(self):
        self.assertIsNone(ticket.fault("heat"))
        with patch.object(ticket.agent, "run", return_value=dict(ok=False, message="Cannot open /Users/kaisa/lib/heat.dylib: gone")):
            self.assertEqual(ticket.fault("heat"), "Cannot open heat.dylib: gone")


if __name__ == "__main__":
    unittest.main()
