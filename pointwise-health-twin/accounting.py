# SPDX-License-Identifier: MIT
"""Pointwise f-divergences and exact, prior-robust Pearson chi-square bounds."""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import fsum, log, sqrt


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("vector lengths differ")
    return sum((x * y for x, y in zip(a, b)), F(0))


def worst_lift(vertices, weights):
    """Worst posterior/prior factor for a full-support prior hull and a nonzero transcript."""
    return max(weights) / min(dot(v, weights) for v in vertices)


def posterior(prior, evidence):
    mass = dot(prior, evidence)
    if mass <= 0:
        raise ValueError("zero probability transcript under this prior")
    return tuple(p * l / mass for p, l in zip(prior, evidence))


def f_divergence(prior, post, generator):
    """D_f(post || prior), with a strictly positive finite prior and f(1)=0."""
    if (not prior or len(prior) != len(post) or sum(prior) != 1 or sum(post) != 1
            or min(prior) <= 0 or min(post) < 0):
        raise ValueError("expected probability vectors with a positive prior")
    return sum(p * generator(q / p) for p, q in zip(prior, post))


def diagnostics(prior, evidence):
    q = posterior(prior, evidence)
    l1 = f_divergence(prior, q, lambda t: abs(t - 1))
    chi = f_divergence(prior, q, lambda t: (t - 1)**2)
    # Log-domain quantities are display-only. Zero posterior masses contribute zero to KL.
    kl = fsum(float(b) * log(float(b / a)) for a, b in zip(prior, q) if b)
    h2 = fsum((sqrt(float(a)) - sqrt(float(b)))**2 for a, b in zip(prior, q)) / 2
    return {"posterior": [str(x) for x in q], "l1": str(l1), "tv": str(l1 / 2),
            "chi2": str(chi), "kl_nats": round(kl, 10),
            "hellinger_squared": round(h2, 10),
            "pml_nats": round(log(float(max(b / a for a, b in zip(prior, q)))), 10)}


@dataclass(frozen=True)
class Certificate:
    value: F
    left: int
    right: int
    weight_right: F

    def record(self):
        return {"chi2": str(self.value), "left": self.left, "right": self.right,
                "weight_right": str(self.weight_right)}


@lru_cache(maxsize=8192)
def robust_chi2(vertices, evidence):
    """Maximize Pearson divergence over conv(vertices), using exact rational operations.

    Evidence is a nonnegative likelihood vector for the ENTIRE transcript.
    Only realizable transcripts and strictly positive prior vertices are supported.
    """
    if (not vertices or not evidence or any(not isinstance(x, F) for x in evidence)
            or min(evidence) < 0 or not any(evidence)):
        raise ValueError("need a nonzero rational likelihood vector and at least one prior")
    if any(len(v) != len(evidence) or any(not isinstance(p, F) or p <= 0 for p in v)
           or sum(v) != 1 for v in vertices):
        raise ValueError("positive rational prior vertices summing to one required")
    square = tuple(x * x for x in evidence)
    moments = [(dot(p, evidence), dot(p, square)) for p in vertices]
    best = None

    def consider(i, j, t, m, s):
        nonlocal best
        value = s / m**2 - 1
        if best is None or value > best.value:
            best = Certificate(value, i, j, t)

    for i, (m, s) in enumerate(moments):
        consider(i, i, F(0), m, s)
    for i, j in combinations(range(len(vertices)), 2):
        m, s = moments[i]
        dm, ds = moments[j][0] - m, moments[j][1] - s
        if dm and ds:
            t = (ds * m - 2 * dm * s) / (dm * ds)
            if 0 < t < 1:
                consider(i, j, t, m + t * dm, s + t * ds)
    return best


def update(evidence, conditional):
    """Renormalize by a common positive scale; the recipient's posterior is unchanged."""
    masses = tuple(a * b for a, b in zip(evidence, conditional, strict=True))
    scale = max(masses)
    if not scale:
        raise ValueError("impossible transcript")
    return tuple(x / scale for x in masses)
