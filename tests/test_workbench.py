"""Public worksheet contract, from compiler to browser and agent."""

from copy import deepcopy
from fnmatch import fnmatch
from http.client import HTTPConnection
import json
import re
from threading import Thread
import tomllib
import unittest
from unittest.mock import patch

from milfoil import agent, fork, run_experiment
from milfoil.manifest import template
from milfoil.workbench import API, ASSETS, BUILD, Conflict, FAMILIES, WEB, Scene, View, Workbench, _figure, experiments, serve


class SheetTests(unittest.TestCase):
    def test_all_lenses_use_the_agent_compiler(self):
        bench = Workbench()
        for lens in FAMILIES:
            with self.subTest(lens=lens):
                state = bench.update(dict(revision=bench.state["revision"], lens=lens))
                expected = agent.run(dict(version="milfoil/v1", operation="experiment",
                                          action="run", document=template(lens)))
                self.assertEqual(expected["result"], state["receipt"])
                self.assertTrue(state["figure"]["marks"])

    def test_draw_replay_and_reject_stale_writes(self):
        bench = Workbench()
        old = bench.state
        scene = dict(note="Observe the selected prediction", marks=[
            dict(kind="path", at="series", pen=5, points=[["x", "y"]]),
            dict(kind="label", points=[["x", "y"]], text="Reading {y}")])
        new = bench.update(dict(revision=old["revision"], scene=scene,
                                view=dict(status=False, index=2, left=True, display="lag_rad")))
        self.assertIs(new["receipt"], old["receipt"])
        self.assertEqual(new["figure"]["note"], scene["note"])
        with self.assertRaises(Conflict):
            bench.update(dict(revision=old["revision"], lens="heat"))
        saved = bench.export()
        self.assertEqual(Workbench(json.loads(json.dumps(saved))).export(), saved)
        for key in ("scene", "receipt", "view"):
            bad = deepcopy(saved)
            bad[key] = {}
            with self.assertRaisesRegex(ValueError, "integrity"):
                Workbench(bad)
        self.assertIs(bench.state, new)

    def test_setup_edits_preserve_measurement_basis(self):
        heat = experiments()["Heat transfer"]
        heat["fixed"]["bath_K"] = 300.0
        receipt = run_experiment(heat)
        child = fork(receipt, observation={"test": receipt["result"]["design"]["next_test"], "value": 25})
        bench = Workbench(child)
        updated = bench.update(dict(revision=bench.state["revision"], question="How much heat escapes?",
                                    targets={"outflow_W": {"min": 20}}))
        self.assertEqual(updated["receipt"]["plan"]["measurement_basis"], child["design"]["basis"])
        self.assertIsInstance(updated["receipt"]["plan"]["manifest"]["fixed"]["bath_K"], float)
        with self.assertRaisesRegex(ValueError, "measurement basis"):
            bench.update(dict(revision=updated["revision"], controls={"time_s": [3, 10, 20]}))
        self.assertIs(bench.state, updated)

    def test_a_flat_case_still_tells_how_far_the_cases_end_apart(self):
        tank = dict(version="milfoil/experiment/v1", model="balance", question="How full does the tank get?",
                    displays=["volume"], fixed=dict(initial=10, outflow=0.2, capacity=100, turnover=0),
                    controls=dict(duration=dict(start=0, step=10, count=13)),
                    hypotheses=dict(still=dict(inflow=0.2), filling=dict(inflow=0.5)))
        receipt = run_experiment(tank)
        for case in ("still", "filling"):
            note = _figure(receipt, View(case=case, display="volume"), Scene(), present=True)["note"]
            self.assertIn("the two cases range from 10.0 L (Still) to 46.0 L (Filling)", note, case)

    def test_bad_changes_do_not_replace_the_current_run(self):
        bench = Workbench()
        old = bench.state
        for change in ({"view": {"index": 300}}, {"view": {"status": 0}}, {"view": {"display": "bogus"}},
                       {"scene": {"frame": [0, 0, 0, 1]}}, {"scene": {"marks": [{"kind": "script"}]}},
                       {"fixed": {"mass_kg": -1}}, {"lens": "heat", "document": {}},
                       {"document": template("growth") | {"sweep": {"retain": 0}}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.update(dict(revision=old["revision"], **change))
            self.assertIs(bench.state, old)

    def test_examples_are_calculated_and_claims_are_independent(self):
        for name, source in experiments().items():
            with self.subTest(name=name):
                bench = Workbench(source)
                state = bench.state
                replayed = bench.update(dict(revision=state["revision"], replay=True))
                self.assertEqual(state["receipt"], replayed["receipt"])
        tank = Workbench(experiments()["Tank capacity"])
        result = tank.state["receipt"]["result"]
        self.assertEqual(result["surfaces"]["baseline"]["hits"], 7)
        self.assertEqual(result["evidence"]["profiles"]["mathematical_possibility"][0]
                         ["evidence"][0]["status"], "counterexample")
        self.assertTrue(any(m["kind"] == "witness" for m in tank.state["figure"]["marks"]))


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.server = self.enterContext(serve(0))
        thread = Thread(target=self.server.serve_forever, kwargs=dict(poll_interval=.01))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, path=API, body=None, status=200, **headers):
        conn = HTTPConnection(*self.server.server_address, timeout=5)
        try:
            if body is None:
                conn.request("GET", path, headers=headers)
            else:
                conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"} | headers)
            response = conn.getresponse()
            data = response.read()
            self.assertEqual(response.status, status, data[:400])
            if response.headers.get_content_type() == "application/json":
                return json.loads(data)
            return data
        finally:
            conn.close()

    def test_public_session(self):
        self.assertIn(b"Milfoil", self.request("/"))
        self.assertIn(b"draw", self.request("/plot.js"))
        self.assertIn("view", self.request(API + "/schema"))
        self.assertEqual(set(self.request(API + "/catalog")["lenses"]), set(FAMILIES))
        initial = self.request()
        revision = initial["revision"]
        self.assertEqual(self.request(API + "/manifest"), initial["receipt"]["plan"]["manifest"])
        self.assertFalse(initial["view"]["left"] or initial["view"]["right"])
        self.request(status=304, **{"If-None-Match": f'"{revision}"'})
        edited = self.request(body=dict(revision=revision, request="Try less damping"))
        self.assertEqual(self.request()["request"], "Try less damping")
        self.request(body=dict(revision=revision, lens="heat"), status=409)
        answer = self.request(body=dict(revision=edited["revision"], fixed={"damping": .14}, request=""))
        self.assertNotEqual(answer["receipt"]["run_id"], initial["receipt"]["run_id"])
        self.assertEqual(self.request(API + "/export")["receipt"], answer["receipt"])

    def test_a_missing_solver_or_module_answers_with_an_error(self):
        revision = self.request()["revision"]
        for error in (FileNotFoundError("solver binary not found"), ImportError("No module named solver")):
            with self.subTest(error=type(error).__name__), patch("milfoil.workbench.dispatch", side_effect=error):
                self.assertEqual(self.request(body=dict(revision=revision, lens="heat"), status=400),
                                 {"error": str(error)})
        self.assertEqual(self.request()["revision"], revision)

    def test_every_reply_names_the_build_an_open_desk_compares_with(self):
        def build(path, **headers):
            conn = HTTPConnection(*self.server.server_address, timeout=5)
            try:
                conn.request("GET", path, headers=headers)
                response = conn.getresponse()
                response.read()
                return response.status, response.headers.get("X-Milfoil-Build")
            finally:
                conn.close()
        revision = self.request()["revision"]
        self.assertRegex(BUILD, r"^[0-9a-f]{16}$")
        for path, headers, status in ((API, {}, 200), (API, {"If-None-Match": f'"{revision}"'}, 304),
                                      ("/", {}, 200), ("/desk.js", {}, 200), ("/missing", {}, 404)):
            self.assertEqual(build(path, **headers), (status, BUILD), path)
        # The notice for a reload must be styled before the first paint, so its script precedes the styles.
        page = self.request("/").decode()
        self.assertLess(page.index('<script src="/boot.js"></script>'), page.index('rel="stylesheet"'))
        self.assertIn('<div id="renew" role="status">', page)

    def test_every_page_has_an_icon_the_desk_serves_and_the_package_ships(self):
        packaged = tomllib.loads((WEB.parents[1] / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["milfoil"]
        for page in ("/", "/experiment.html"):
            links = dict(re.findall(r'<link rel="(icon|apple-touch-icon)" href="/([^"]+)"', self.request(page).decode()))
            self.assertEqual(set(links), {"icon", "apple-touch-icon"}, page)
            for name in links.values():
                conn = HTTPConnection(*self.server.server_address, timeout=5)
                try:
                    conn.request("GET", "/" + name)
                    response = conn.getresponse()
                    self.assertEqual((response.status, response.headers.get_content_type()), (200, ASSETS[name]))
                    self.assertTrue(response.read())
                finally:
                    conn.close()
                self.assertTrue(any(fnmatch("web/" + name, pattern) for pattern in packaged), name)

    def test_local_only(self):
        self.request(Host="unrelated.example", status=403)
        self.request("/../workbench.py", status=404)
        self.request(body={}, Origin="https://unrelated.example", status=403)
        self.request(body={}, status=415, **{"Content-Type": "text/plain"})
        self.request(body={}, status=400)
