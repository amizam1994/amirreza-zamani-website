# SPDX-License-Identifier: MIT
import unittest
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from math import log
from accounting import f_divergence, diagnostics, posterior, robust_chi2, update
from audit import fixture_receipt, preflight
from benchmark import evaluate
from twin import load_model, kernel
from verify import verify_certificate, verify_receipt


class MathTests(unittest.TestCase):
    def test_interior_prior_requires_more_than_vertex_max(self):
        # For binary likelihoods (1, 4), worst second-state mass is 1/(1+4).
        verts = ((F(19, 20), F(1, 20)), (F(1, 2), F(1, 2)))
        w = (F(1), F(4))
        c = robust_chi2(verts, w)
        self.assertEqual(c.value, F(9, 16))
        self.assertEqual((1 - c.weight_right) * verts[c.left][1] + c.weight_right * verts[c.right][1], F(1, 5))
        endpoint = max(f_divergence(p, posterior(p, w), lambda x:(x - 1)**2) for p in verts)
        self.assertLess(endpoint, c.value)
        self.assertEqual(verify_certificate(verts, w, c.record()), c.value)
        with self.assertRaises(ValueError):
            verify_certificate(verts, w, {"left": 1, "right": 1, "weight_right": "0", "chi2": str(endpoint)})

    def test_general_bound_contains_independent_grid_and_is_attained(self):
        model = load_model()
        vertices = model.vertices[:3]
        for ell in ((F(4), F(1), F(7)), (F(0), F(0), F(2)), model.ones):
            c = robust_chi2(vertices, ell)
            for i in range(11):
                for j in range(11 - i):
                    p = tuple((i * a + j * b + (10 - i - j) * d) / 10 for a, b, d in zip(*vertices))
                    q = posterior(p, ell)
                    self.assertLessEqual(sum((s - t)**2 / t for s, t in zip(q, p)), c.value)
            verify_certificate(vertices, ell, c.record())

    def test_bayes_update_repeat_and_reversal(self):
        p = (F(1, 2),) * 2
        w = update((F(1),) * 2, (F(2, 3), F(1, 3)))
        self.assertEqual(diagnostics(p, w)["chi2"], "1/9")
        self.assertEqual(update(w, (F(1, 3), F(2, 3))), (F(1), F(1)))
        model = load_model()
        self.assertEqual(kernel(model, "repeat", "copy", "yes"), {"yes": model.ones})

    def test_exact_average_relation_and_metric_scaling(self):
        p = (F(1, 2), F(1, 2))
        # A rare output discloses the state; average chi-square is only 1/99.
        yes = (F(1, 50), F(0))
        no = tuple(1 - a for a in yes)
        full = F(0)
        for v in (yes, no):
            q = posterior(p, v)
            point = f_divergence(p, q, lambda z:(z - 1)**2)
            full += sum(a * b for a, b in zip(p, v)) * point
        self.assertEqual(diagnostics(p, yes)["chi2"], "1")
        self.assertEqual(diagnostics(p, yes)["tv"], "1/2")
        self.assertAlmostEqual(diagnostics(p, yes)["pml_nats"], log(2))
        self.assertEqual(full, F(1, 99))

    def test_reject_impossible_and_invalid_prior(self):
        verts = ((F(1, 2), F(1, 2)),)
        with self.assertRaises(ValueError):
            robust_chi2(verts, (F(0), F(0)))
        with self.assertRaises(ValueError):
            robust_chi2(((F(0), F(1)),), (F(1), F(2)))

    def test_zero_budget_abstains_before_seeing_flag(self):
        m = replace(load_model(), budget=F(0))
        self.assertEqual(preflight(m, "activity", None, m.ones)[0], "withhold")
        self.assertEqual(evaluate(m, "greedy")["worst_chi2"], "0")


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.m = load_model()
        self.r = fixture_receipt(self.m)

    def test_replay_and_duplicate_semantics(self):
        self.assertEqual(verify_receipt(self.m, self.r), len(self.m.schedule))
        a, b = self.r["steps"][1:3]
        self.assertEqual(a["nominal"], b["nominal"])
        self.assertEqual(a["chi2"], b["chi2"])

    def test_tampering_rejected(self):
        for loc, val in (("text", "unknown modifier"), ("chi2", "0"), ("mode", "withhold"),
                        ("peak_chi2", "99"), ("index", 99)):
            bad = deepcopy(self.r)
            bad["steps"][0][loc] = val
            with self.subTest(loc=loc), self.assertRaises(ValueError):
                verify_receipt(self.m, bad)
        for action in ("trim", "remove_sibling", "swap_profile", "drop_trial", "alter_diagnostic", "extra_payload"):
            bad = deepcopy(self.r)
            row = bad["steps"][0]
            if action == "trim":
                bad["steps"].pop()
            if action == "remove_sibling":
                row["preflight"][-1]["outcomes"].pop("no")
            if action == "swap_profile":
                bad["profile"] = "schedule_context"
            if action == "drop_trial":
                row["preflight"].pop(0)
            if action == "alter_diagnostic":
                row["nominal"]["pml_nats"] = float("nan")
            if action == "extra_payload":
                row["free_text"] = "previously unmodelled note"
            with self.subTest(action=action), self.assertRaises((KeyError, ValueError)):
                verify_receipt(self.m, bad)

    def test_total_mass_and_expected_utility(self):
        case = replace(self.m, schedule=("activity", "repeat"))
        self.assertEqual(evaluate(case, "noise_3_4")["accuracy"], "3/4")
        self.assertEqual(evaluate(case, "withhold")["accuracy"], "0")
        self.assertEqual(evaluate(case, "exact")["leaves"], 2)

class ReserveTests(unittest.TestCase):
    def test_reserve_plan_and_independent_replay(self):
        from planning import Planner
        from verify import within_budget
        m = load_model()
        planner = Planner(m)
        r = fixture_receipt(m, planner)
        self.assertEqual(planner.floor, "noise_9_16")
        self.assertEqual(verify_receipt(m, r), 7)
        self.assertEqual(r["steps"][1]["chi2"], r["steps"][2]["chi2"])
        self.assertTrue(any(t["unsafe_tail"] is not None for s in r["steps"] for t in s["preflight"]))
        self.assertTrue(within_budget(m.vertices, m.ones, m.budget))

    def test_forged_future_refusal_and_floor_are_rejected(self):
        from planning import Planner
        m = load_model()
        r = fixture_receipt(m, Planner(m))
        failure = next(t["unsafe_tail"] for s in r["steps"] for t in s["preflight"] if t["unsafe_tail"])
        failure["witness"]["chi2"] = "0"
        with self.assertRaises(ValueError):
            verify_receipt(m, r)
        r = fixture_receipt(m, Planner(m))
        r["reserve_mode"] = "exact"
        with self.assertRaises(ValueError):
            verify_receipt(m, r)

    def test_feasibility_oracle_at_boundary(self):
        from verify import within_budget
        p = ((F(19, 20), F(1, 20)), (F(1, 2), F(1, 2)))
        self.assertTrue(within_budget(p, (F(1), F(4)), F(9, 16)))
        self.assertFalse(within_budget(p, (F(1), F(4)), F(9, 16) - F(1, 10**12)))

    def test_robust_certificate_implies_event_shift(self):
        from planning import Planner
        m = load_model()
        for row in fixture_receipt(m, Planner(m))["steps"]:
            self.assertLessEqual(4 * F(row["nominal"]["tv"])**2, F(row["chi2"]))

    def test_unsupported_text_and_hidden_decisions_are_not_accepted(self):
        from twin import render_answer
        from planning import Planner
        m = load_model()
        r = fixture_receipt(m, Planner(m))
        bad = deepcopy(r)
        bad["steps"][0]["text"] = render_answer(m, "activity", "yes") + " Also, a free-form note."
        with self.assertRaises(ValueError):
            verify_receipt(m, bad)
        bad = deepcopy(r)
        bad["steps"][0]["preflight"][-1]["unsafe_tail"] = {"outcomes": []}
        with self.assertRaises(ValueError):
            verify_receipt(m, bad)

class VariationTests(unittest.TestCase):
    def test_true_interior_maximum_for_total_variation(self):
        from variation import robust_tv_interval
        from verify import verify_tv_interval
        vs = ((F(19, 20), F(1, 20)), (F(1, 2), F(1, 2)))
        weights = (F(1), F(4))
        # r=4 reaches TV=(sqrt(r)-1)/(sqrt(r)+1)=1/3 at prior mass 1/3.
        lo, hi = robust_tv_interval(vs, weights)
        self.assertLessEqual(lo, F(1, 3))
        self.assertLessEqual(F(1, 3), hi)
        self.assertLessEqual(hi - lo, F(1, 2**20))
        verify_tv_interval(vs, weights, (lo, hi))
        with self.assertRaises(ValueError):
            verify_tv_interval(vs, weights, ("1/4", "1/4"))

    def test_f_divergence_scaled_and_zero_evidence_components(self):
        from variation import robust_tv_interval
        from verify import verify_tv_interval
        m = load_model()
        for w in (m.ones, (F(0), F(4), F(1))):
            pair = robust_tv_interval(m.vertices, w)
            self.assertEqual(pair, robust_tv_interval(m.vertices, tuple(3 * v for v in w)))
            verify_tv_interval(m.vertices, w, pair)


class PublicForecastTests(unittest.TestCase):
    def test_forecast_matches_an_independent_search_without_private_observations(self):
        from itertools import product
        from benchmark import best_public_forecast
        model = load_model()
        report = best_public_forecast(model)
        fresh = sum(query != "repeat" for query in model.schedule)
        best = F(0)
        for bits in product(("yes", "no"), repeat=fresh):
            expected = F(0)
            chosen = iter(bits)
            previous = None
            for query in model.schedule:
                if query == "repeat":
                    continue
                context = "after_yes" if previous == "yes" else "usual"
                previous = next(chosen)
                for prior, prob in zip(model.nominal, model.channels[query][context]):
                    expected += prior * (prob if previous == "yes" else 1 - prob)
            best = max(best, expected / fresh)
        self.assertEqual(F(report["accuracy"]), best)
        self.assertEqual(report["public_outputs"][1], report["public_outputs"][2])
        self.assertEqual(report["worst_chi2"], "0")
