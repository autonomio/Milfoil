"""Contract, cross-family comparisons and independent checks outside the built-in examples."""

import contextlib
import io
from itertools import product
import json
from math import cos, exp, expm1, inf, log, nextafter, pi, ulp
from unittest import TestCase
from unittest.mock import patch

from formalgen.phenomena import MODELS, model, predict, report
from formalgen.milfoil import main


def run(number, **changes):
    return predict(number, model(number).SPEC["example"] | changes)


class CanonTests(TestCase):
    def test_strict_allocation_cap_on_and_next_to_a_tie(self):
        for weight, other, cap in [(3, 2, 18), (7, 3, 21)]:
            for budget, expected in [(nextafter(30, 0), 0), (30, 0), (nextafter(30, inf), 1)]:
                result = run("allocation", budget=budget, weight_a=weight, weight_b=other, cap_a=cap)
                self.assertEqual(result["binding"], expected)
                self.assertLessEqual(result["amount_a"], cap)

    def test_exponential_event_probability_is_constant_at_every_age(self):
        probabilities = {run("renewal", age=age, horizon=3, scale=7, shape=1)["event"]
                         for age in range(61)}
        self.assertEqual(probabilities, {-expm1(-3/7)})

    def test_strict_cap_with_different_curvatures(self):
        # With equal weights and exponents 2 and 1, equal marginal worth means B = A².
        for cap in (1, 2, 5, 40):
            at = cap + cap ** 2
            for budget, expected in [(nextafter(at, 0), 0), (at, 0), (nextafter(at, inf), 1)]:
                result = run("allocation", budget=budget, weight_a=1, weight_b=1, cap_a=cap, curvature_a=2)
                self.assertEqual(result["binding"], expected)
                self.assertLessEqual(result["amount_a"], cap)

    def test_stable_numbers_and_names(self):
        names = """
            balance heat diffusion advection conversion radiation inertia field elasticity dissipation
            contact fatigue phase aggregation feedback delay memory hysteresis oscillation wave
            bifurcation synchronization pattern chaos criticality quantum entanglement fluctuations
            switching renewal branching extremes attachment percolation cascade consensus sorting
            congestion routing growth inheritance selection interaction sampling channel compression
            computation inference learning decision strategy signaling market matching voting allocation behavior
            causation scaling work pooling delegation complementarity landscape
        """.split()
        self.assertEqual(list(MODELS), names)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            main(["phenomena", "--canon"])
        canon = json.loads(out.getvalue())
        self.assertEqual(len(canon["descriptors"]), 12)
        self.assertEqual(len({m["group"] for m in canon["families"].values()}), 10)
        for i, name in enumerate(names, 1):
            with self.subTest(name=name):
                key = f"{i:02d}"
                record = report(key)
                self.assertEqual(record["id"], name)
                self.assertEqual(record["family"]["number"], key)
                self.assertEqual(record["family"], canon["families"][name])
                self.assertTrue(record["family"]["question"])
                fields = record["family"]["descriptors"]
                self.assertEqual(list(fields), list(canon["descriptors"]))
                self.assertTrue(all(fields.values()))
                self.assertTrue(fields["Intervention and evidence"])
                self.assertEqual(record, report(name))
                self.assertEqual(record["prediction"]["outputs"], run(i))
                self.assertEqual(record["example"].keys(), record["inputs"].keys())
                self.assertTrue(all(source.startswith(("https://", "http://")) or "/" in source
                                    for source in record["sources"]))

    def test_reject_out_of_scope_inputs(self):
        # One physical or statistical boundary for each model, in canon order.
        invalid = [
            dict(duration=9), dict(C=0), dict(sigma=0), dict(time=-1), dict(rate=-1),
            dict(length=-1), dict(mass=0), dict(radius=0), dict(area_b=0), dict(drag=-1),
            dict(gap=-1), dict(cycles_b=1.2), dict(energy=1e7), dict(singles=-1), dict(max_power_W=-1),
            dict(delay=-1), dict(fast_weight=1.1), dict(previous=2), dict(stiffness=0), dict(wavelength=0),
            dict(mu=float("inf")), dict(coupling=-1), dict(diff_a=-1), dict(steps=10001), dict(separation=1.5),
            dict(visibility=1.01), dict(angle=4), dict(start=-1), dict(leave=1.2), dict(shape=0),
            dict(litter=0.5), dict(draws=0), dict(edges=99), dict(paths=0), dict(seeds=-1),
            dict(a=-1), dict(current_total=0), dict(service_rate=1), dict(bridge=-1), dict(capacity=0),
            dict(gain=2), dict(initial_A=2), dict(contact=-1), dict(sample_rate=0), dict(input_one=-1),
            dict(distortion=1.2), dict(width=1), dict(likelihood=0, alternative=0), dict(outcome=0.5),
            dict(plays=0), dict(discount=1), dict(premium=-1), dict(demand_slope=0), dict(first=2),
            dict(bca=0.5), dict(budget=0), dict(state=1.1), dict(treated_a=1), dict(size=0), dict(cold_K=600),
            dict(correlation=1.1), dict(success_idle=0.8), dict(substitution=1.1), dict(traits=2.5),
        ]
        for slug, change in zip(MODELS, invalid, strict=True):
            with self.subTest(slug=slug), self.assertRaises(ValueError):
                run(slug, **change)
        with self.assertRaises(ValueError):
            run(1, capacity=10**400)
        for args in [["00"], ["65"], ["--canon", "02"], ["--canon", "--check"],
                     ["--canon", "--discriminate", "2"], ["--canon", "--generalize", "10"]]:
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                main(["phenomena", *args])

    def test_numbered_models_retain_evidence_options(self):
        self.assertIn("information", report("49"))
        self.assertEqual(report("40", discriminate=2)["discrimination"]["selected"], "2015")
        self.assertTrue(report("02", generalize=10)["generalization"]["improves_baseline"])

    def test_direct_calls_reject_nonfinite_inputs_before_computation(self):
        for name in MODELS:
            module = model(name)
            example = module.SPEC["example"]
            for key in example:
                for value in (float("nan"), float("inf"), -float("inf")):
                    with self.subTest(name=name, key=key, value=value):
                        inputs = example | {key: value}
                        with self.assertRaises(ValueError) as caught:
                            module.predict(**inputs)
                        self.assertEqual(str(caught.exception), module.SPEC["domain"])
        with self.assertRaises(ValueError):
            model("field").predict(float("nan"), 2)
        with self.assertRaises(ValueError):
            model("voting").predict(1, 0, 0, 0, 0, float("inf"))

    def test_bad_arguments_take_precedence_over_nonfinite_values(self):
        field = model("field").predict
        with self.assertRaises(TypeError):
            field(float("nan"))
        with self.assertRaises(TypeError):
            field(1, 2, 0, 1, 0, float("inf"))
        with self.assertRaises(TypeError):
            field(1, 2, extra=float("nan"))
        with self.assertRaises(TypeError):
            field(1, radius=2, mu=-float("inf"))
        with self.assertRaises(ValueError):
            field(1, radius=float("inf"))

    def test_failed_checks_set_exit_status(self):
        with patch.object(model(1), "checks", return_value=[{"passed": False}]):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["phenomena", "01", "--check"]), 1)

    def test_drift_spread_and_mass(self):
        from scipy.integrate import quad

        center = run(4, center=1, velocity=-2, time=3)["position"]
        self.assertEqual(center, -5)
        for t in (0, 3):
            def density(x):
                return run(3, mass=1, sigma=2, D=0.25, time=t, x=x-center)["density"]

            for n, moment in enumerate((1, center, 4 + 0.5 * t)):
                # Raw first moment, central second moment.
                origin = center if n == 2 else 0
                measured = quad(lambda x: (x - origin)**n * density(x), -40, 40)[0]
                self.assertAlmostEqual(measured, moment)

    def test_equivalent_updates_have_different_clocks(self):
        trial = run(49, outcome=0, rate=1-exp(-1), prior=1)["next_expectation"]
        self.assertAlmostEqual((run(2, time_s=10)["temperature_K"] - 300) / 20, trial)
        self.assertLess((run(2, time_s=20)["temperature_K"] - 300) / 20, trial)

    def test_linear_mode_against_matrix_spectrum(self):
        import numpy as np

        for k, d in product((0, 0.2, 1, 2, 4), (0.1, 1, 10)):
            matrix = np.array([[1, -2], [2, -3]]) - np.diag([0.1, d]) * k**2
            rate = max(np.linalg.eigvals(matrix).real)
            self.assertAlmostEqual(run(23, wave_number=k, diff_b=d)["mode_rate"], rate, places=6)

    def test_dephasing_and_pair_correlations(self):
        for phi in (0, pi / 6, pi / 4, pi / 2, pi):
            q = run(26, phase=phi, visibility=1)
            self.assertAlmostEqual(q["zero"] + q["one"], 1)
            self.assertAlmostEqual(q["zero"], run(20, difference=phi, wavelength=2*pi)["relative_intensity"] / 4)
            # Four correlations for the two settings per side.
            e = [-cos(x-y) for x, y in product((0, 2*phi), (phi, -phi))]
            self.assertAlmostEqual(run(27, angle=phi, visibility=1)["chsh"], abs(sum(e[:3])-e[3]))
        obs = report(27, check=True)["observations"]
        self.assertLess(abs(obs["difference"]), obs["reported_uncertainty"])

    def test_bond_reliability_against_enumeration(self):
        for length, paths in ((1, 3), (2, 2), (3, 3)):
            successes = 0
            for edges in product((0, 1), repeat=length*paths):
                successes += any(all(edges[j:j+length]) for j in range(0, len(edges), length))
            self.assertAlmostEqual(run(34, p=0.5, paths=paths, length=length)["connected"],
                                   successes / 2**(length*paths))

    def test_all_binary_routing_capacities_against_min_cut(self):
        import networkx as nx

        for capacities in product(range(3), repeat=5):
            graph = nx.DiGraph()
            for (u, v), cap in zip(("sa", "at", "sb", "bt", "ab"), capacities, strict=True):
                graph.add_edge(u, v, capacity=cap)
            result = model(39).predict(*capacities)
            self.assertEqual(result["throughput"], nx.minimum_cut_value(graph, "s", "t"))

    def test_population_models_share_a_special_case(self):
        for t in (1, 2, 6):
            share = run(42, gap_vs_A=0.4, gap_vs_B=0.4, generations=t)["frequency_A"]
            self.assertAlmostEqual(run(40, years=t)["saturation"], share)
        self.assertLess(run(42, gap_vs_A=-0.8, gap_vs_B=0.8, generations=6)["frequency_A"], 0.5)

    def test_compression_across_two_channels(self):
        from formalgen.equation_catalog import lookup
        from formalgen.information import calculate

        record = lookup("information/rate-distortion")
        reference = calculate(record, record["example"])
        rate = run(46, distortion=0.25)["rate"]
        # Independently rounded floating-point endpoints can differ by one last bit.
        self.assertLessEqual(reference["lower"] - 4 * ulp(rate), rate)
        self.assertGreaterEqual(reference["upper"] + 4 * ulp(rate), rate)
        self.assertLess(run(45, flip=0.3)["capacity"], rate)
        self.assertGreater(run(45, flip=0.1)["capacity"], rate)

    def test_two_sided_preferences_never_leave_a_blocking_pair(self):
        for a, b, x, y in product((0, 1), repeat=4):
            result = model(54).predict(a, b, x, y)
            self.assertEqual({result["assignment0"], result["assignment1"]}, {0, 1})
            for applicant, preference in enumerate((a, b)):
                if result[f"assignment{applicant}"] != preference:
                    self.assertNotEqual((x, y)[preference], applicant)

    def test_allocation_against_utility_search(self):
        from scipy.optimize import minimize_scalar

        for weight, cap in product((0.3, 1, 2), (0.4, 5, 15)):
            optimal = minimize_scalar(lambda x: -weight * log(x) - log(12-x),
                                      bounds=(0, min(cap, 12)), method="bounded",
                                      options={"xatol": 1e-10})
            result = run(56, weight_a=weight, cap_a=cap)
            self.assertAlmostEqual(result["amount_a"], optimal.x, places=5)
            self.assertAlmostEqual(result["amount_a"] + result["amount_b"], 12)
