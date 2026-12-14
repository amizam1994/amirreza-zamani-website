# SPDX-License-Identifier: MIT
"""Exercise the robust guards at interior worst-case priors and after withholding."""
import unittest
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction as F
from math import fsum, log, sqrt

from accounting import posterior
from comparison import EVENT_LIMIT, ScenarioComparison, common_cap
from smooth_risk import hellinger_affinity_sq_lower, kl_upper, log_bracket, sqrt_floor
from twin import load_model


class SmoothRiskTests(unittest.TestCase):
    def test_rounding_encloses_square_roots_and_logs(self):
        x = F(7, 13)
        lower = sqrt_floor(x)
        self.assertLessEqual(lower**2, x)
        self.assertGreater((lower + F(1, 2**48))**2, x)
        with localcontext() as ctx:
            ctx.prec = 70
            for value in (x, 1 / x, F(17, 1000), F(1000001, 1000000)):
                lo, hi = log_bracket(value)
                precise = F((Decimal(value.numerator) / Decimal(value.denominator)).ln())
                self.assertLess(lo, precise)
                self.assertGreater(hi, precise)
        self.assertEqual(log_bracket(F(1)), (0, 0))

    def test_hull_maxima_can_be_interior(self):
        p0, p1 = (F(1, 10), F(9, 10)), (F(9, 10), F(1, 10))
        priors = (p0, p1)
        w = (F(1), F(1, 4))

        def direct(p):
            q = posterior(p, w)
            return (1 - fsum(sqrt(float(a * b)) for a, b in zip(p, q)),
                    fsum(float(b) * log(float(b / a)) for a, b in zip(p, q)))

        peaks = (1 - sqrt(float(hellinger_affinity_sq_lower(priors, w))), float(kl_upper(priors, w)))
        sampled = list(zip(*(direct(tuple((1 - t)*a + t*b for a, b in zip(p0, p1)))
                             for t in (F(i, 5000) for i in range(5001)))))
        for bound, samples in zip(peaks, sampled):
            self.assertGreater(bound, max(samples[0], samples[-1]) + 0.005)
            self.assertGreaterEqual(bound + 1e-14, max(samples))
            self.assertLess(bound - max(samples), 1e-7)
        self.assertEqual(hellinger_affinity_sq_lower(priors, (F(1), F(1))), 1)
        self.assertEqual(kl_upper(priors, (F(1), F(1))), 0)

    def test_distribution_free_calibrations_and_positive_utility(self):
        m = replace(load_model(), schedule=("activity", "sleep", "repeat"))
        scan = ScenarioComparison(m)
        for metric, threshold in (("hellinger", F(1, 50)), ("kl", F(2, 25))):
            self.assertEqual(common_cap(metric, EVENT_LIMIT), threshold)
            private, _ = scan.inspect(metric, 0)
            active, histories = scan.inspect(metric, threshold)
            self.assertEqual(private["coverage"], "0")
            self.assertGreater(F(active["accuracy"]), 0)
            self.assertEqual(active["above_20pp_tv"], 0)
            for weights in histories:
                if metric == "hellinger":
                    self.assertGreaterEqual(hellinger_affinity_sq_lower(m.vertices, weights), (1 - threshold)**2)
                else:
                    self.assertLessEqual(kl_upper(m.vertices, weights), threshold)
