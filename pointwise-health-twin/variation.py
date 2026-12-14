# SPDX-License-Identifier: MIT
"""Enclose the maximum transcript TV over a convex hull of finite positive priors."""
from fractions import Fraction as F
from itertools import combinations
from accounting import dot

TV_BITS = 20


def tv_segments(vertices, weights):
    """On each segment piece, twice mean*TV is a quadratic in the mixing weight."""
    pairs = list(combinations(vertices, 2)) or [(vertices[0], vertices[0])]
    for p, q in pairs:
        d = tuple(b - a for a, b in zip(p, q))
        m = dot(p, weights)
        dm = dot(d, weights)
        cut = {F(0), F(1)}
        if dm:
            cut.update(t for w in weights if 0 < (t := (w - m) / dm) < 1)
        knots = sorted(cut)
        for lo, hi in zip(knots, knots[1:]):
            mid = (lo + hi) / 2
            signs = tuple(1 if w >= m + mid * dm else -1 for w in weights)
            a = sum(-sign * di * dm for sign, di in zip(signs, d))
            b = sum(sign * (di * (w - m) - pi * dm) for sign, di, pi, w in zip(signs, d, p, weights))
            c = sum(sign * pi * (w - m) for sign, pi, w in zip(signs, p, weights))
            yield lo, hi, a, b, c, m, dm


def tv_parts_within(parts, bound):
    for lo, hi, a, b, c, m, dm in parts:
        linear = b - 2 * bound * dm
        const = c - 2 * bound * m
        pts = [lo, hi]
        if a < 0 and lo < (t := -linear / (2 * a)) < hi:
            pts.append(t)
        if any((a * t + linear) * t + const > 0 for t in pts):
            return False
    return True


def tv_within(vertices, weights, bound):
    return tv_parts_within(tv_segments(vertices, weights), bound)


def robust_tv_interval(vertices, weights):
    """Certified 2^-20-wide interval; no grid of recipient priors is used."""
    if len(set(weights)) == 1:
        return F(0), F(0)
    parts = tuple(tv_segments(vertices, weights))

    lower, upper = F(0), F(1)
    for _ in range(TV_BITS):
        mid = (lower + upper) / 2
        if tv_parts_within(parts, mid):
            upper = mid
        else:
            lower = mid
    return lower, upper
