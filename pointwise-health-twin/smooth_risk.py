# SPDX-License-Identifier: MIT
"""Conservative point-wise Hellinger and KL guards over a finite prior hull."""
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import isqrt

from accounting import dot


def sqrt_floor(x, bits=48):
    """Return a dyadic lower bound to sqrt(x) by integer arithmetic."""
    scale = 1 << bits
    return F(isqrt((x.numerator * scale**2) // x.denominator), scale)


def hellinger_affinity_sq_lower(vertices, weights):
    """Bound the minimum squared Bhattacharyya coefficient from below.

    With likelihood w and prior p, its square is (p·sqrt(w))²/(p·w).
    At fixed p·w the unsquared numerator is linear in p; two prior
    vertices suffice. Rational lower bounds to sqrt(w) preserve safety.
    """
    means = [dot(p, weights) for p in vertices]
    roots = tuple(sqrt_floor(w) for w in weights)
    sums = [dot(p, roots) for p in vertices]
    minimum = min(s * s / m for m, s in zip(means, sums))
    for i, j in combinations(range(len(vertices)), 2):
        m, s = means[i], sums[i]
        dm, ds = means[j] - m, sums[j] - s
        if dm and ds:
            t = (dm * s - 2 * ds * m) / (dm * ds)
            if 0 < t < 1:
                minimum = min(minimum, (s + t * ds)**2 / (m + t * dm))
    return minimum


@lru_cache(maxsize=16384)
def log_bracket(value):
    """Enclose ln(value) by directed input rounding and neighboring decimals."""
    if value == 1:
        return F(0), F(0)
    num, den = Decimal(value.numerator), Decimal(value.denominator)
    with localcontext() as ctx:
        ctx.prec = 32
        ctx.rounding = ROUND_FLOOR
        lower = ctx.next_minus(ctx.ln(ctx.divide(num, den)))
        ctx.rounding = ROUND_CEILING
        upper = ctx.next_plus(ctx.ln(ctx.divide(num, den)))
    return F(lower), F(upper)


def kl_upper(vertices, weights):
    """Bound sup_p KL(q||p) in nats, where q is the posterior after w.

    Form upper moments using w ln(w) enclosures. For fixed mean
    likelihood the upper moment is linear, so checking every pair of
    vertices covers the hull. The stationary point of s(t)/m(t)-ln m(t)
    has a rational expression when the upper moments are rational.
    """
    if len(set(weights)) == 1:
        return F(0)
    means = [dot(p, weights) for p in vertices]
    weighted_logs = tuple(w * log_bracket(w)[1] if w else F(0) for w in weights)
    sums = [dot(p, weighted_logs) for p in vertices]
    upper = max(s / m - log_bracket(m)[0] for m, s in zip(means, sums))
    for i, j in combinations(range(len(vertices)), 2):
        m, s = means[i], sums[i]
        dm, ds = means[j] - m, sums[j] - s
        if dm:
            t = (ds * m - dm * s - dm * m) / dm**2
            if 0 < t < 1:
                probe = m + dm * t
                upper = max(upper, (s + ds * t) / probe - log_bracket(probe)[0])
    return upper
