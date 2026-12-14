# SPDX-License-Identifier: MIT
"""Checks for matched guarantees, independent decoding and both exact binary comparisons."""
import unittest
from dataclasses import replace
from fractions import Fraction as F
from itertools import product, combinations

from accounting import dot, posterior, worst_lift
from comparison import (ScenarioComparison, binary_examples, binary_optimum, common_cap,
                        direct_lift_check, optimal_flag_guess, pearson_cap_for_lift)
from benchmark import best_public_forecast, evaluate
from twin import FIDELITY, load_model
from variation import tv_within
from verify import event_tv_exceeds


class PMLComparisonTests(unittest.TestCase):
    def test_hull_factor_and_attainment(self):
        m = load_model()
        w = (F(3), F(1), F(6))
        factor = worst_lift(m.vertices, w)
        values = []
        for a, b in combinations(m.vertices, 2):
            for i in range(21):
                p = tuple((i*x + (20-i)*y)/20 for x, y in zip(a, b))
                q = posterior(p, w)
                values.append(max(s/t for s, t in zip(q, p)))
        self.assertEqual(max(values), factor)
        self.assertEqual(worst_lift(m.vertices, tuple(17*x for x in w)), factor)
        direct_lift_check(m.vertices, w, factor)
        with self.assertRaises(ArithmeticError):
            direct_lift_check(m.vertices, w, factor - F(1, 1000))

    def test_two_operational_guarantees_and_full_support_witnesses(self):
        for k in range(1, 100):
            p = F(k, 100)
            for j in range(1, 100):
                q = F(j, 100)
                tv = abs(q-p)
                chi = tv**2/(p*(1-p))
                lift = max(q/p, (1-q)/(1-p))
                self.assertLessEqual(tv**2, chi/4)
                self.assertLessEqual(tv, 1-1/lift)
                self.assertLessEqual(1+chi, lift)
                if chi <= pearson_cap_for_lift(((p,1-p),), F(5,4)):
                    self.assertLessEqual(lift, F(5,4))
        self.assertEqual(common_cap("pearson",F(1,5)),F(4,25))
        self.assertEqual(common_cap("pml",F(1,5)),F(5,4))

    def test_bayes_scoring_includes_withholds_and_all_decoders(self):
        for u, v in [(F(2,7), F(1,10)), (F(1,20), F(3,4)), (F(1,3),F(1,3))]:
            self.assertEqual(optimal_flag_guess(u,v,"withhold"),max(u,v))
            for mode in ("exact","noise_3_4","noise_5_8"):
                a = FIDELITY[mode]
                rows = ((v*a,u*(1-a)),(v*(1-a),u*a))
                vals = [sum(row[i] for row,i in zip(rows,decoder)) for decoder in product(range(2), repeat=2)]
                self.assertEqual(optimal_flag_guess(u,v,mode),max(vals))

    def test_binary_optima_and_attaining_randomizer(self):
        self.assertEqual(binary_examples(), {
            "rare_state_rises": {"pearson":"1","pml":"4/5","tv":"1"},
            "rare_state_falls": {"pearson":"201/205","pml":"1","tv":"1"}})
        # In the second example predict positive for every Y=1 and for 1/41 of Y=0.
        r=F(1,5)
        for x, a in ((F(1), F(1,41)),(F(0), F(40,41))):
            mass=r*x+(1-r)*a
            q=(r*x*F(1,50)+(1-r)*a*F(49,200))/mass
            self.assertLessEqual((q-r)**2/(r*(1-r)),F(4,25))
        self.assertEqual(r+(1-r)*F(40,41),F(201,205))
        self.assertEqual(binary_optimum(F(1,5),r,F(1,5),F(1,5),"pml",F(1)),1)

    def test_public_bayes_forecast_separates_output_and_guess(self):
        for case, profile in product(("wearable", "overlapping_signals"),
                                     ("limited_context", "schedule_context")):
            m = load_model(case=case, profile=profile)
            fresh = [query for query in m.schedule if query != "repeat"]
            best = F(0)
            for path in product(("yes", "no"), repeat=len(fresh)):
                total = F(0)
                last = None
                for query, output in zip(fresh, path):
                    context = "after_yes" if last == "yes" else "usual"
                    rates = m.channels[query][context]
                    yes = sum(p * r for p, r in zip(m.nominal, rates))
                    total += max(yes, 1-yes)
                    last = output
                best = max(best, total / len(fresh))
            result = best_public_forecast(m, score="bayes_accuracy")
            self.assertEqual(F(result["accuracy"]), best)
            self.assertGreaterEqual(best, F(best_public_forecast(m)["accuracy"]))
            if (case, profile) == ("wearable", "schedule_context"):
                self.assertEqual(best, F(151, 240))
                self.assertGreater(best, F(best_public_forecast(m)["accuracy"]))

    def test_planners_share_the_native_pearson_policy_and_independent_tv_audit(self):
        m=replace(load_model(),schedule=("activity","sleep","repeat"))
        comparison=ScenarioComparison(m)
        ref=evaluate(m,"reserve")
        result, histories=comparison.inspect("pearson",m.budget)
        for key in ("accuracy","prefixes"):
            self.assertEqual(ref[key],result[key])
        self.assertEqual(ref["worst_chi2"],result["peak_chi2"])
        for accountant, cap in (("pml",F(5,4)),("tv",F(1,5)),("tv",F(1,10))):
            result,histories=comparison.inspect(accountant,cap)
            self.assertEqual(result["above_20pp_tv"],0)
            for w in histories:
                self.assertEqual(tv_within(m.vertices,w,cap),not event_tv_exceeds(m.vertices,w,cap))
            if accountant=="pml":
                self.assertLessEqual(F(result["peak_lift"]),cap)
            low,high=map(F,comparison.peak_tv(histories))
            self.assertLessEqual(high-low,F(1,2**20))
