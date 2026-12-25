"""Portable figures, agent selections and deterministic branch replay."""
from contextlib import closing, nullcontext
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import unittest
from unittest.mock import patch

from test_inquiry import DESIGN, DISCUSSION, answer as reply_with, checks as tank_checks, found, without_lenses
from milfoil.execution import Derivation
from milfoil.inquiry import Inquiry, Reply, _Completion, _read, _stated, context_for, parse_reply
from milfoil.manifest import canonical, digest
from milfoil.portable import pack, unpack
from formalgen.phenomena.catalog import FAMILIES
from milfoil.visuals import (CATALOG, GUIDE, INTRO, LAB, OFFERED, RENAMED, RETIRED, SKETCHES, TIMED, Visual,
                             complete_visual)


ROWS = {
    "bars": [[-5], [12], [8]], "slope": [[30, 52], [40, 35], [15, 30]],
    "waterfall": [[10], [-3], [8]], "interval": [[2, 4, 7], [5, 6, 9], [0, 3, 5]],
    "box": [[1, 3, 5, 7, 9], [3, 5, 6, 8, 12]], "scatter": [[1, 3], [2, 5], [4, 8]],
    "line": [[1, 4, 3, 7, 5], [2, 3, 6, 4, 8]], "heatmap": [[1, 4, 7], [3, 2, 6], [8, 5, 9]],
    "histogram": [[0, 1, 4], [1, 2, 8], [2, 3, 6]], "pareto": [[1, 5], [3, 4], [5, 8]],
    "calibration": [[.1, .2], [.4, .45], [.9, .8]], "band": [[1, 2, 4], [2, 5, 7], [3, 4, 8]],
    "dots": [[73, 100]], "treemap": [[45], [34], [21]], "funnel": [[100], [72], [56]],
    "budget": [[34], [41], [25]], "allocation": [[34], [41], [25]], "tradeoff": [[25, 85], [54, 60], [80, 31]],
    "scorecard": [[4, 6], [5, 5], [3, 8]], "regime": [[1, 2, 2], [2, 3, 4], [5, 5, 5]],
}


def example(form):
    info = CATALOG[form]
    rows = ROWS.get(form, [[], [], []] if info["max_items"] else [])
    return dict(kind="visual", form=form, title="What changes?", description="An illustrative comparison.",
                basis="illustrative", x_label="", y_label="", unit="", labels=["0", "1", "2"] if form == "regime" else [],
                items=[dict(label=["Baseline", "Revision", "Alternative"][i], detail="Inspect this setting.",
                            links=[0] if form == "tree" and i else [], values=row) for i, row in enumerate(rows)],
                parameters=[c["initial"] for c in info["controls"]])


def send(desk, action, **args):
    if "reply" in args:
        args["reply"] = found(desk, args["reply"])
    return desk.update(dict(action=action, revision=desk.revision, **args))


def answer(desk, elements):
    return dict(title="Observation", insight="Inspect the options.", elements=elements,
                proposal=desk.book["design"], question="Which direction?", choices=["A", "B"],
                reasons=["A keeps the setting.", "B changes it."], context="Example")


class VisualTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(without_lenses())

    def test_all_forms_survive_selection_portability_and_fork(self):
        self.assertEqual((len(CATALOG), len(OFFERED)), (36, 27))
        for form, info in CATALOG.items():
            desk = Inquiry()
            with self.subTest(form=form), closing(desk.db):
                send(desk, "turn", text="What changes?")
                lead = example(form)
                choices = ["Change inflow", "Vary duration", "Compare limits", "Check assumptions"]
                note = dict(principle="Comparison", remark="Hold the other inputs fixed.")
                reasons = [f"It shows what {choice.lower()} settles." for choice in choices]
                raw = answer(desk, []) | dict(visual=lead, choices=choices, reasons=reasons, journal=note, derivations=[])
                reply = parse_reply(dict(checks=[], no_run=DISCUSSION, answer=raw), {})
                # A retired form stands in an answer saved before it retired.
                with patch.dict(RETIRED, clear=True) if form in RETIRED else nullcontext():
                    desk._respond(reply)
                params = [c["max"] for c in info["controls"]]
                selection = dict(element=0, selected=max(0, len(lead["items"])-1),
                                 progress=35 if info["motion"] else 100, parameters=params)
                send(desk, "view", layout={"inspect": selection})
                original = deepcopy(desk.book)
                doc = pack(original, desk.layout)
                self.assertEqual(unpack(doc)[1]["inspect"], selection)
                send(desk, "fork")
                send(desk, "turn", text="Explain this setting")
                ref = context_for(desk.book)["inspected"]
                self.assertEqual((ref["form"], ref["parameters"]), (form, params))
                send(desk, "respond", reply=dict(checks=[], no_run=DISCUSSION, answer=answer(desk, [])))
                self.assertEqual(desk.book["turns"][-1]["answer"]["elements"][0]["form"], "sequence")
                unpack(pack(desk.book, desk.layout))
                self.assertEqual(send(desk, "open", thread=original["id"])["thread"], original)

    def test_a_written_answer_gets_its_argument_drawn_not_its_choices(self):
        sections = [dict(kind="text", title=t, text=f"Why: {t.lower()}.") for t in
                    ("Demand is rising", "Capacity is fixed", "The backlog grows")]
        written = dict(title="The backlog grows", insight="Inflow beats outflow.", question="Which pilot first?",
                       choices=["Evening clinic", "Online triage"], elements=list(sections))
        complete_visual(written)
        figure = written["elements"][-1]
        self.assertEqual((figure["form"], figure["basis"]), ("sequence", "conceptual"))
        self.assertEqual([it["label"] for it in figure["items"]], [s["title"] for s in sections])
        self.assertEqual(figure["items"][1]["detail"], "Why: capacity is fixed.")
        # With fewer than two sections the figure runs from the finding to its question.
        short = dict(written, elements=sections[:1])
        complete_visual(short)
        self.assertEqual([it["label"] for it in short["elements"][-1]["items"]], ["The backlog grows", "Which pilot first?"])
        self.assertFalse({"Evening clinic", "Online triage"} & {it["label"] for e in (written, short)
                                                               for it in e["elements"][-1]["items"]})

    def test_new_answers_plot_the_lens_that_seven_models_redrew_and_no_form_is_named_like_a_lens(self):
        self.assertEqual(SKETCHES, dict(balance="balance", queue="congestion", cooling="heat", sampling="sampling",
                                        growth="growth", bayes="inference", diffusion="diffusion"))
        self.assertEqual(RENAMED, dict(decision="choices", allocation="budget"))
        self.assertEqual(set(RETIRED), {*SKETCHES, *RENAMED})
        listed = {line.split(" ")[0] for line in GUIDE.splitlines()}
        schema = _Completion.model_json_schema()["$defs"]["_Visual"]["properties"]["form"]["enum"]
        self.assertEqual(schema, OFFERED)
        for form in RETIRED:
            with self.subTest(form=form):
                self.assertFalse(CATALOG[form]["offered"])
                self.assertNotIn(form, listed)
        # A saved model's stamp names its lens. Every form that stays names none,
        # and none is named like a lens.
        for form, lens in SKETCHES.items():
            self.assertEqual((CATALOG[form]["group"], CATALOG[form]["sketches"]), ("model", FAMILIES[lens]["name"]))
        self.assertFalse({CATALOG[form]["lens"] for form in OFFERED} - {None})
        self.assertFalse(set(OFFERED) & set(FAMILIES))
        self.assertIn("run an experiment on that lens and plot it", INTRO["model"])
        # A renamed form draws and checks as its new name does.
        for old, new in RENAMED.items():
            self.assertEqual({k: v for k, v in CATALOG[old].items() if k != "offered"},
                             {k: v for k, v in CATALOG[new].items() if k != "offered"})
        broken = dict(example("allocation"), items=[dict(label="Spent", detail="", values=[-1], links=[])])
        with self.assertRaisesRegex(ValueError, "Parts of one budget"):
            Visual.model_validate(broken).check()
        # A new answer is told what to draw instead.
        desk = Inquiry()
        self.addCleanup(desk.db.close)
        send(desk, "turn", text="How fast does the coffee cool?")
        for form, instead in (("cooling", "Run an experiment on the heat lens and plot it"),
                              ("decision", 'Use form "choices"'), ("allocation", 'Use form "budget"')):
            with self.subTest(form=form), self.assertRaisesRegex(ValueError, f"no longer use the {form} form. {instead}"):
                send(desk, "respond", reply=dict(checks=[], no_run=DISCUSSION, answer=answer(desk, [example(form)])))
        self.assertEqual(desk.book["phase"], "waiting")

    def test_the_guide_introduces_each_group_before_its_forms(self):
        groups = {g: [k for k in OFFERED if CATALOG[k]["group"] == g] for g in INTRO}
        self.assertEqual({g: len(forms) for g, forms in groups.items()}, dict(data=18, diagram=6, model=3))
        # Counts and parts of a whole are data, whatever draws them.
        self.assertTrue({"dots", "treemap", "funnel", "budget"} <= set(groups["data"]))
        lines = GUIDE.splitlines()
        for group, forms in groups.items():
            at = lines.index(INTRO[group])
            self.assertEqual([line.split(" ")[0] for line in lines[at + 1:at + 1 + len(forms)]], forms)
        self.assertEqual(len(lines), len(OFFERED) + len(INTRO))

    def test_invalid_visuals_and_settings_cannot_mutate_the_desk(self):
        desk = Inquiry()
        self.enterContext(closing(desk.db))
        send(desk, "turn", text="Show evidence")
        for form, row in [("dots", [9, 8]), ("dots", [1.5, 5]), ("interval", [2, 0, 1]),
                          ("slope", [0]), ("calibration", [0, 3]), ("box", [1, 5, 3, 4, 9]),
                          ("tradeoff", [-1, 3]), ("line", [3]), ("histogram", [5, 4, 3])]:
            visual = example(form)
            visual["items"][0]["values"] = row
            with self.assertRaises(ValueError):
                send(desk, "respond", reply=dict(checks=[], no_run=DISCUSSION, answer=answer(desk, [visual])))
        self.assertEqual(desk.book["phase"], "waiting")
        send(desk, "respond", reply=dict(checks=[], no_run=DISCUSSION, answer=answer(desk, [example("tradeoff")])))
        for p in ([1, 2, 3], [], [0, 1, float("inf")]):
            with self.assertRaises(ValueError):
                send(desk, "view", layout=dict(inspect=dict(element=0, selected=0, progress=100, parameters=p)))
        self.assertEqual(desk.layout["inspect"], {})

    def test_lead_visual_required_in_model_schema_but_old_turns_are_immutable(self):
        schema = _Completion.model_json_schema()
        self.assertIn("visual", schema["$defs"]["_Canvas"]["required"])
        desk = Inquiry()
        self.enterContext(closing(desk.db))
        send(desk, "turn", text="Hello")
        desk._respond(Reply(checks=[], no_run=DISCUSSION, answer=answer(desk, [])))
        legacy = deepcopy(desk.book)
        turn, = legacy["turns"]
        turn["answer"]["elements"] = []
        del turn["id"]
        turn["id"] = digest(turn)
        before = canonical(legacy)
        self.assertEqual(canonical(unpack(legacy)[0]), before)


HERE = Path(__file__).parent


class RenderTests(unittest.TestCase):
    """Every form drawn as a reader would see it, at four widths."""

    def setUp(self):
        self.enterContext(without_lenses())

    def test_fixture_covers_every_form_within_the_contract(self):
        cases = json.loads((HERE / "fixtures" / "visuals.json").read_text())
        for case in cases:
            Visual.model_validate(case).check()
        self.assertEqual({case["form"] for case in cases}, set(CATALOG))

    def test_loop_polarity_tree_values_and_set_names_are_optional_but_whole(self):
        cases = {case["title"]: case for case in json.loads((HERE / "fixtures" / "visuals.json").read_text())}
        loop, breakdown, sets = (cases[title] for title in (
            "The feedback that keeps queues long", "What drives the delay", "Where the two theories agree"))
        plain, unnamed = deepcopy(loop), deepcopy(sets)
        for item in plain["items"]:
            item["values"] = []
        unnamed["labels"] = []
        for visual in (loop, breakdown, sets, plain, unnamed):
            Visual.model_validate(visual).check()
        broken = []
        for visual, change in ((loop, lambda v: v["items"][0].update(values=[2])),
                               (loop, lambda v: v["items"][0].update(values=[])),
                               (breakdown, lambda v: v["items"][3].update(values=[])),
                               (breakdown, lambda v: v["items"][0].update(values=[96, 1])),
                               (sets, lambda v: v.update(labels=["Demand account"]))):
            broken.append(deepcopy(visual))
            change(broken[-1])
        for visual in broken:
            with self.assertRaises(ValueError):
                Visual.model_validate(visual).check()

    def test_forecasts_take_outcomes_so_far_and_calibration_takes_counts_for_every_bin(self):
        cases = {case["title"]: case for case in json.loads((HERE / "fixtures" / "visuals.json").read_text())}
        forecast, backtest, reliability = (cases[title] for title in (
            "Demand forecast against the demand observed", "A forecast with every outcome observed",
            "How reliable were the rain forecasts?"))
        # An outcome may fall outside its range; only the range is ordered.
        outside, unknown = deepcopy(forecast), deepcopy(reliability)
        outside["items"][3]["values"][3] = 90
        for item in unknown["items"]:
            item["values"] = item["values"][:2]
        for visual in (forecast, backtest, reliability, outside, unknown):
            Visual.model_validate(visual).check()
        broken = []
        for visual, change in ((forecast, lambda v: v["items"][2]["values"].pop()),
                               (forecast, lambda v: v["items"][7]["values"].append(120)),
                               (forecast, lambda v: v["items"][1]["values"].__setitem__(0, 103)),
                               (reliability, lambda v: v["items"][4]["values"].pop()),
                               (reliability, lambda v: v["items"][0]["values"].__setitem__(2, 12.5)),
                               (reliability, lambda v: v["items"][0]["values"].__setitem__(2, -1))):
            broken.append(deepcopy(visual))
            change(broken[-1])
        for visual in broken:
            with self.assertRaises(ValueError):
                Visual.model_validate(visual).check()

    def test_a_scorecard_holds_back_sources_last_and_a_regime_map_stacks_its_boundaries(self):
        cases = {case["title"]: case for case in json.loads((HERE / "fixtures" / "visuals.json").read_text())}
        card, outbreak = cases["How the queueing lens did against a seasonal guess"], cases["When an outbreak takes hold"]
        # Neither the names nor the held-back flags are required, and positions
        # may be written as any plain number.
        plain, written = deepcopy(card), deepcopy(outbreak)
        plain["labels"] = []
        for item in plain["items"]:
            item["values"] = item["values"][:2]
        written["labels"] = ["−1", "0", ".5", "1e1"]
        for item in written["items"]:
            item["values"] = item["values"][:4]
        for visual in (card, outbreak, plain, written):
            Visual.model_validate(visual).check()
        broken = []
        for visual, change in ((card, lambda v: v["items"][7]["values"].__setitem__(2, 0)),
                               (card, lambda v: v["items"][0]["values"].__setitem__(2, .5)),
                               (card, lambda v: v["items"][1]["values"].__setitem__(0, -1)),
                               (card, lambda v: v["items"][2]["values"].pop()),
                               (card, lambda v: v.__setitem__("labels", ["Lens"])),
                               (outbreak, lambda v: v.__setitem__("labels", v["labels"][::-1])),
                               (outbreak, lambda v: v.__setitem__("labels", ["low"] + v["labels"][1:])),
                               (outbreak, lambda v: v["labels"].pop()),
                               (outbreak, lambda v: v["items"][1]["values"].__setitem__(4, .2)),
                               (outbreak, lambda v: v["items"].pop()),
                               (written, lambda v: v["labels"].__setitem__(3, "ten"))):
            broken.append(deepcopy(visual))
            change(broken[-1])
        for visual in broken:
            with self.assertRaises(ValueError):
                Visual.model_validate(visual).check()

    def test_a_derived_figure_reads_every_value_from_the_checks_it_names(self):
        desk = Inquiry()
        self.addCleanup(desk.db.close)
        send(desk, "turn", text="Can inflow exceed 3.5 L/s?", design=DESIGN)
        send(desk, "respond", reply=tank_checks())
        rows = desk.book["turns"][0]["checks"][0]["response"]["result"]["result"]["rows"]
        spans = [row["forecast_ranges"]["baseline"]["volume"] for row in rows]
        band = dict(kind="visual", form="band", title="Volume against inflow", basis="derived", checks=[0],
                    description="The volume after the fill, with the range the lens held to on unseen data.",
                    unit="L", x_label="Inflow · L/s", y_label="Volume · L", labels=[], parameters=[],
                    items=[dict(label=f"{row['inputs']['inflow']:g}", detail="", links=[], values=[
                        round(span["low"], 1), row["predictions"]["baseline"]["volume"], round(span["high"], 1)])
                        for row, span in zip(rows, spans)])
        wrong = []
        for change, error in ((lambda v: v["items"][4]["values"].__setitem__(1, 18.123), "do not give: 3.5 18.123"),
                              (lambda v: v.__setitem__("checks", []), "List the checks it reads"),
                              (lambda v: v.__setitem__("checks", [0, 0]), "distinct successful"),
                              (lambda v: v.__setitem__("checks", [1]), "distinct successful"),
                              (lambda v: v.__setitem__("basis", "reported"), "Only a derived figure")):
            wrong.append(deepcopy(band))
            change(wrong[-1])
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                send(desk, "respond", reply=reply_with(wrong[-1], discussion=False))
        send(desk, "respond", reply=reply_with(band, discussion=False))
        turn = desk.book["turns"][0]
        self.assertEqual(turn["answer"]["elements"][1]["checks"], [0])
        # An imported copy is matched again, so a changed figure cannot pass for derived.
        unpack(pack(desk.book, desk.layout))
        forged = deepcopy(desk.book)
        changed = forged["turns"][0]
        changed["answer"]["elements"][1]["items"][4]["values"][1] = 18.123
        changed["id"] = digest({k: v for k, v in changed.items() if k != "id"})
        with self.assertRaisesRegex(ValueError, "do not give"):
            unpack(pack(forged, desk.layout))

    def test_drawings_and_models_play_on_one_shared_timeline(self):
        desk = Inquiry()
        self.addCleanup(desk.db.close)
        send(desk, "turn", text="Show the motion")
        mark = dict(pen=5, x=50, y=70, dx=350, dy=0, path="M0 0h50", label="Position")
        drawing = dict(kind="drawing", title="Travel", description="Illustration", marks=[mark])
        model = example("oscillator")
        send(desk, "respond", reply=reply_with(drawing, model, example("bars")))
        playing = [dict(element=0, progress=20, started=998.0),
                   dict(element=1, selected=0, progress=20, parameters=model["parameters"], started=998.0)]
        with patch("milfoil.inquiry.time", return_value=1000.0):
            for selection in playing:
                with self.subTest(selection=selection):
                    self.assertEqual(send(desk, "view", layout=dict(inspect=selection))["layout"]["inspect"], selection)
                    # Two seconds on at 25 points a second, a file opens paused at 70 on the same settings.
                    paused = {k: v for k, v in selection.items() if k != "started"} | dict(progress=70)
                    self.assertEqual(pack(desk.book, desk.layout)["view"]["inspect"], paused)
                    self.assertEqual(unpack(pack(desk.book, desk.layout))[1]["inspect"], paused)
            # A page pauses by sending the position with started null.
            inspect = send(desk, "view", layout=dict(inspect=playing[1] | dict(started=None)))["layout"]["inspect"]
            self.assertEqual(inspect, {k: v for k, v in playing[1].items() if k != "started"})
        with self.assertRaisesRegex(ValueError, "no timeline"):
            send(desk, "view", layout=dict(inspect=dict(element=2, selected=0, progress=100, parameters=[], started=998.0)))
        send(desk, "view", layout=dict(inspect=playing[1]))
        with patch("milfoil.inquiry.time", return_value=1010.0):
            send(desk, "turn", text="What happens here?")
        inspected = context_for(desk.book)["inspected"]
        self.assertEqual((inspected["progress"], inspected["parameters"]), (100, model["parameters"]))
        self.assertNotIn("started", inspected)

    def test_a_reported_figure_reads_every_value_from_the_sources_it_names(self):
        desk = Inquiry()
        self.addCleanup(desk.db.close)
        send(desk, "turn", text="Can inflow exceed 3.5 L/s?", design=DESIGN)
        send(desk, "respond", reply=tank_checks())
        read = dict(url="https://data.example/levels.csv", retrieved_at="2026-12-16T09:00:00Z", truncated=False,
                    error="", text="year,level,volume\n2021,61.5,5,120,300\n2022,58.25,980\n2023,0.474,\"1,234.5\"\n")
        failed = dict(read, url="https://data.example/gone.csv", text="", error="Could not read public UTF-8 data.")
        desk.book["turns"][0]["sources"] = [read, failed]
        levels = dict(kind="visual", form="bars", title="Reservoir level by year", basis="reported", sources=[0],
                      description="Fill level at the end of each year, from the utility's open data.", unit="%",
                      x_label="", y_label="", labels=[], parameters=[], items=[
                          dict(label=year, detail="", links=[], values=[value])
                          for year, value in (("2021", 61.5), ("2022", 58.3), ("2023", 47.4), ("Volume", 1234.5),
                                              ("Contact", 120))])
        for change, error in ((lambda v: v["items"][0]["values"].__setitem__(0, 63.5), "do not give: 2021 63.5"),
                              (lambda v: v.__setitem__("sources", [0, 0]), "distinct zero-based sources"),
                              (lambda v: v.__setitem__("sources", [1]), "distinct zero-based sources"),
                              (lambda v: v.__setitem__("sources", [2]), "distinct zero-based sources"),
                              (lambda v: v.__setitem__("basis", "illustrative"), "Only a reported figure")):
            wrong = deepcopy(levels)
            change(wrong)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                send(desk, "respond", reply=reply_with(wrong, discussion=False))
        # The researcher's own numbers name no source, and stand unmatched.
        self.assertEqual(Visual.model_validate(dict(levels, sources=[])).sources, [])
        send(desk, "respond", reply=reply_with(levels, discussion=False))
        turn = desk.book["turns"][0]
        self.assertEqual(turn["answer"]["elements"][1]["sources"], [0])
        # An imported copy is matched against the text it carries.
        unpack(pack(desk.book, desk.layout))
        forged = deepcopy(desk.book)
        changed = forged["turns"][0]
        changed["answer"]["elements"][1]["items"][0]["values"][0] = 63.5
        changed["id"] = digest({k: v for k, v in changed.items() if k != "id"})
        with self.assertRaisesRegex(ValueError, "do not give"):
            unpack(pack(forged, desk.layout))
        schema = _Completion.model_json_schema()["$defs"]["_Visual"]
        self.assertIn("sources", schema["required"])

    def test_source_text_is_read_every_way_it_states_a_number(self):
        stated = set(_stated("2021,61.5,5,120,300 | 1.234,5 | \"1,234.5\" | 4.5bn | 1.2 million | −3,25 | 12 345 people "
                             "| 10 kg | 2e-5"))
        for value in (2021, 61.5, 5, 120, 300, 5120300, 1234.5, 4.5e9, 1.2e6, -3.25, 12345, 10, 2e-5):
            self.assertIn(value, stated)
        self.assertNotIn(1e4, stated)

    def test_figures_read_values_at_the_precision_they_show(self):
        def bars(*values, unit="", checks=(0,)):
            return Visual.model_validate(dict(
                kind="visual", form="bars", title="Shares", description="From the results.", basis="derived",
                checks=list(checks), unit=unit, x_label="", y_label="", labels=[], parameters=[],
                items=[dict(label=f"Case {i}", detail="", values=[v], links=[]) for i, v in enumerate(values)]))
        results = [0.123456, 300.4, 1234567890, 2e-5]
        # Each value stands for the numbers that round to it, and a zero for those
        # under the finest step the figure shows elsewhere.
        self.assertEqual(bars(.1235, .12, 300, 1.2346e9, 0).unread(results), [])
        self.assertEqual(bars(.1236, 301, 1.2345e9).unread(results), [(0, .1236), (1, 301), (2, 1.2345e9)])
        self.assertEqual(bars(0, 1.5).unread(results[:2]), [(0, 0), (1, 1.5)])
        self.assertEqual(bars(12.35, unit="%").unread(results), [])
        self.assertEqual(bars(12.35).unread(results), [(0, 12.35)])
        flags = Visual.model_validate(dict(bars().model_dump(), form="scorecard", items=[
            dict(label="Source", detail="", values=[.12, 300, 1], links=[])]))
        self.assertEqual(flags.unread(results), [])
        # Bookkeeping is no reading, and a derivation over the checks gives its numbers.
        checks = [dict(response=dict(ok=True, result=dict(rows=[dict(index=7, predictions=dict(a=dict(v=4.25)))]))),
                  dict(response=dict(ok=False, error="unavailable"))]
        twice = Derivation(kind="comparison", checks=[0], method="Twice the volume.",
                           result="8.5 L, from 4.25 L, and 1,234.5 in all")
        _read(bars(4.25, 8.5, 1234.5), checks, [twice])
        for figure, derivations in ((bars(7), []), (bars(8.5), []), (bars(4.25, checks=[1]), [twice]),
                                    (bars(8.5, checks=[0, 1]), [twice])):
            with self.assertRaises(ValueError):
                _read(figure, checks, derivations)

    def test_reference_lines_stand_on_the_axes_a_form_reads(self):
        cases = {case["title"]: case for case in json.loads((HERE / "fixtures" / "visuals.json").read_text())}

        def check(title, *references):
            Visual.model_validate(dict(cases[title], references=[
                dict(axis=axis, value=value, label=label) for axis, value, label in references])).check()

        tank = Visual.model_validate(cases["Tank level after a pump failure"])
        self.assertEqual([(r.axis, r.value) for r in tank.references], [("x", 25), ("y", 85), ("y", 30)])
        self.assertEqual(tank.span(), (0, 60))
        # An event stands within the positions, edges included; a level may lie past the data.
        check("Tank level after a pump failure", ("x", 0, "Start"), ("x", 60, "End"), ("y", -5, "Floor"))
        allowed = [
            ("Reservoir level through the year", ("y", 50, "Restrictions")),
            ("Wait changes against the target", ("x", -20, "Target")),
            ("Demand against capacity, with the policy change", ("x", 2015, "Start"), ("y", 90, "Floor")),
            ("Energy use against the efficiency limit", ("x", 20, "Top bin"), ("y", 0, "None")),
            ("Rain forecasts against even odds", ("x", 0, "Never"), ("y", 1, "Always")),
            ("Outbreak regimes at the current contact rate", ("x", .1, "Lowest"), ("y", .1, "Lowest"), ("y", 1, "Top")),
        ]
        for title, *references in allowed:
            with self.subTest(title=title, references=references):
                check(title, *references)
        rejected = [
            ("Tank level after a pump failure", [("x", 61, "Late")], "within its positions"),
            ("Tank level after a pump failure", [("y", 1, "Level")] * 5, "up to four"),
            ("Tank level after a pump failure", [("y", 1, " ")], "label of up to 48"),
            ("Tank level after a pump failure", [("y", 1, "x" * 49)], "label of up to 48"),
            ("Tank level after a pump failure", [("y", float("inf"), "Level")], "finite"),
            ("Tank level after a pump failure", [("y", 1e16, "Level")], "finite"),
            ("Reservoir level through the year", [("x", 3, "March")], "ascending numbers"),
            ("Wait changes against the target", [("y", 1, "Level")], "on x for bars"),
            ("Demand against capacity, with the policy change", [("x", 2014, "Before")], "within its positions"),
            ("Energy use against the efficiency limit", [("x", 21, "Past the bins")], "within its positions"),
            ("Rain forecasts against even odds", [("x", 1.2, "Past certain")], "probability"),
            ("Outbreak regimes at the current contact rate", [("y", 1.5, "Above")], "within its boundaries"),
            ("Outbreak regimes at the current contact rate", [("y", .05, "Below")], "within its boundaries"),
            ("Outbreak regimes at the current contact rate", [("x", 1.1, "Past")], "within its positions"),
        ]
        for title, references, message in rejected:
            with self.subTest(title=title, references=references), self.assertRaisesRegex(ValueError, message):
                check(title, *references)
        for form in ("slope", "heatmap", "dots", "treemap", "funnel", "budget", "sequence", "tradeoff", "oscillator"):
            visual = dict(example(form), references=[dict(axis="y", value=1, label="Level")])
            with self.subTest(form=form), self.assertRaisesRegex(ValueError, "takes no references"):
                Visual.model_validate(visual).check()
        with self.assertRaises(ValueError):
            check("Tank level after a pump failure", ("z", 1, "Depth"))
        # The model writes every field; a stored figure from before keeps no references.
        schema = _Completion.model_json_schema()["$defs"]
        self.assertIn("references", schema["_Visual"]["required"])
        self.assertEqual(sorted(schema["Reference"]["required"]), ["axis", "label", "value"])
        self.assertEqual(Visual.model_validate(example("line")).references, [])

    def test_models_take_their_time_unit_criteria_and_breach_side_from_labels(self):
        cases = {case["title"]: case for case in json.loads((HERE / "fixtures" / "visuals.json").read_text())}
        coffee, oxygen, site = (cases[title] for title in (
            "Coffee left on the desk", "Oxygen falling under the minimum for trout", "Choosing a site for the new clinic"))
        seconds, above, plain = deepcopy(coffee), deepcopy(oxygen), deepcopy(site)
        seconds["labels"], above["labels"], plain["labels"] = [], ["above"], []
        for visual in (coffee, oxygen, site, seconds, above, plain):
            Visual.model_validate(visual).check()
        broken = []
        for visual, labels in ((coffee, ["min", "h"]), (coffee, [" "]), (coffee, ["minutes of brewing"]),
                               (oxygen, ["under"]), (oxygen, ["below", "above"]), (site, ["Access"])):
            broken.append(deepcopy(visual))
            broken[-1]["labels"] = labels
        for visual in broken:
            with self.assertRaises(ValueError):
                Visual.model_validate(visual).check()
        # The catalog words time for any unit, so the agent reads its controls as written.
        for form in TIMED:
            self.assertNotIn("second", " ".join(label for label, *_ in LAB[form][2]).lower(), form)

    def test_figures_letter_every_label_without_overlap_or_raw_numbers(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        cases = json.loads((HERE / "fixtures" / "visuals.json").read_text())
        run = subprocess.run([node, str(HERE / "render_visuals.mjs")], input=json.dumps(dict(catalog=CATALOG, cases=cases)),
                             capture_output=True, text=True, timeout=300)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("0 problems", run.stdout)
