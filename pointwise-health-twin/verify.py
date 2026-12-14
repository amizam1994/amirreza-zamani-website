# SPDX-License-Identifier: MIT
"""Independent exact upper-bound and attainment checker. Does not call the optimizer."""
import argparse
import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import isfinite, log, sqrt
from pathlib import Path
from twin import DEFAULT_MODEL, MODES, RECEIPT_VERSION, kernel, load_model, next_context, render_answer


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_certificate(vertices, weights, cert):
    """The displayed prior attains the bound; a tangent inequality proves global optimality."""
    require(set(cert) == {"chi2", "left", "right", "weight_right"}, "unexpected proof fields")
    left, right = cert["left"], cert["right"]
    require(type(left) is int and type(right) is int and 0 <= left < len(vertices)
            and 0 <= right < len(vertices), "invalid witness vertex")
    t = F(cert["weight_right"])
    require(0 <= t <= 1, "witness outside convex hull")
    p = tuple((1 - t) * a + t * b for a, b in zip(vertices[left], vertices[right]))
    mean = sum(pi * wi for pi, wi in zip(p, weights))
    require(mean > 0, "impossible witness")
    posterior = tuple(pi * wi / mean for pi, wi in zip(p, weights))
    value = sum((qi - pi)**2 / pi for pi, qi in zip(p, posterior))
    require(value == F(cert["chi2"]), "witness does not attain advertised value")
    c = 1 + value
    for v in vertices:
        m = sum(vi * wi for vi, wi in zip(v, weights))
        s = sum(vi * wi * wi for vi, wi in zip(v, weights))
        require(s <= 2 * c * mean * m - c * mean * mean, "tangent fails to bound a prior vertex")
    return value


def verify_nominal(model, weights, shown):
    require(set(shown) == {"posterior", "l1", "tv", "chi2", "kl_nats", "hellinger_squared", "pml_nats"},
            "unexpected diagnostic fields")
    p = model.nominal
    mass = sum(pi * wi for pi, wi in zip(p, weights))
    q = tuple(pi * wi / mass for pi, wi in zip(p, weights))
    require(list(map(str, q)) == shown["posterior"], "incorrect posterior")
    l1 = sum(abs(a - b) for a, b in zip(q, p))
    for k, v in (("l1", l1), ("tv", l1 / 2), ("chi2", sum((a - b)**2 / b for a, b in zip(q, p)))):
        require(F(shown[k]) == v, "incorrect nominal " + k)
    refs = {"kl_nats": sum(float(a) * log(float(a / b)) for a, b in zip(q, p) if a),
            "hellinger_squared": 1 - sum(sqrt(float(a * b)) for a, b in zip(q, p)),
            "pml_nats": log(float(max(a / b for a, b in zip(q, p))))}
    for k, v in refs.items():
        require(isfinite(shown[k]) and abs(shown[k] - v) < 1e-9, "incorrect nominal " + k)


def within_budget(vertices, w, budget):
    """Independent yes/no test. Maximize s - (1+B)m² on every moment segment."""
    c = 1 + budget
    pts = [(sum(a * b for a, b in zip(v, w)), sum(a * b * b for a, b in zip(v, w))) for v in vertices]
    if any(s > c * m * m for m, s in pts):
        return False
    for (m, s), (other_m, other_s) in combinations(pts, 2):
        dm, ds = other_m - m, other_s - s
        if dm:
            t = (ds - 2 * c * m * dm) / (2 * c * dm**2)
            if 0 < t < 1 and s + t * ds > c * (m + t * dm)**2:
                return False
    return True


def make_suffix_checker(model):
    @lru_cache(maxsize=16384)
    def safe(index, last, weights, fixed_mode):
        if index == len(model.schedule):
            return True
        query = model.schedule[index]
        channel = kernel(model, query, "copy" if query == "repeat" else fixed_mode, last)
        for y, probs in channel.items():
            successor = tuple(a * b for a, b in zip(weights, probs))
            if (not within_budget(model.vertices, successor, model.budget)
                    or not safe(index + 1, next_context(query, y, last), successor, fixed_mode)):
                return False
        return True
    return safe


def check_tail_witness(model, i, last, successors, proof, floor):
    require(set(proof) == {"outcomes", "witness"}, "unexpected counterexample fields")
    ys = proof["outcomes"]
    require(2 <= len(ys) <= len(model.schedule) - i and ys[0] in successors, "bad future counterexample")
    w = successors[ys[0]]
    last = next_context(model.schedule[i], ys[0], last)
    for j, y in enumerate(ys[1:], start=i + 1):
        query = model.schedule[j]
        law = kernel(model, query, "copy" if query == "repeat" else floor, last)
        require(y in law, "impossible future observation")
        w = tuple(a * b for a, b in zip(w, law[y]))
        last = next_context(query, y, last)
    require(verify_certificate(model.vertices, w, proof["witness"]) > model.budget,
            "the supplied continuation is safe")


def event_tv_exceeds(vertices, ell, bound):
    """Exact independent event-by-event audit over the entire convex set of priors."""
    pairs = list(combinations(vertices, 2)) or [(vertices[0], vertices[0])]
    for p, q in pairs:
        d = tuple(b - a for a, b in zip(p, q))
        m = sum(a * b for a, b in zip(p, ell))
        dm = sum(a * b for a, b in zip(d, ell))
        for mask in range(1, 2**len(p) - 1):
            group = [j for j in range(len(p)) if mask&(1<<j)]
            pa = sum(p[j] for j in group)
            da = sum(d[j] for j in group)
            za = sum(p[j] * ell[j] for j in group)
            dz = sum(d[j] * ell[j] for j in group)
            # m(t) times (q_t(A)-p_t(A)-bound)
            a = -da * dm
            b = dz - da * m - (pa + bound) * dm
            c = za - (pa + bound) * m
            points = [F(0), F(1)]
            if a < 0 and 0 < (t := -b / (2 * a)) < 1:
                points.append(t)
            if any((a * t + b) * t + c > 0 for t in points):
                return True
    return False


def verify_tv_interval(vertices, ell, shown):
    """Independent oracle using TV = max_A [q(A)-p(A)] and all finite events."""
    lo, hi = map(F, shown)
    require(0 <= lo <= hi <= 1 and hi - lo <= F(1, 2**20), "imprecise TV enclosure")
    require(not event_tv_exceeds(vertices, ell, hi), "TV upper bound too small")
    require(lo == 0 or event_tv_exceeds(vertices, ell, lo), "TV lower bound too large")


def verify_receipt(model, receipt):
    require(set(receipt) == {"license", "schema", "model_sha256", "case", "profile", "budget_chi2", "policy", "reserve_mode", "steps"},
            "unexpected receipt fields")
    require(receipt["license"] == "SPDX-License-Identifier: CC0-1.0", "unexpected fixture label")
    require(receipt["schema"] == RECEIPT_VERSION and receipt["model_sha256"] == model.digest,
            "model or receipt version mismatch")
    require((receipt["case"], receipt["profile"], F(receipt["budget_chi2"])) ==
            (model.case, model.profile, model.budget), "recipient, scenario or budget mismatch")
    policy, floor = receipt["policy"], receipt["reserve_mode"]
    require(policy in ("greedy", "reserve"), "unknown policy")
    suffix = make_suffix_checker(model)
    if policy == "reserve":
        reference = next(m for m in MODES if suffix(0, None, model.ones, m))
        require(floor == reference, "wrong reserve mode")
    else:
        require(floor is None, "unexpected reserve mode")
    rows = receipt["steps"]
    require(len(rows) == len(model.schedule), "incomplete or extra steps for registered schedule")
    weights = model.ones
    last, peak = None, F(0)
    for i, (query, row) in enumerate(zip(model.schedule, rows)):
        require(set(row) == {"index", "request", "mode", "outcome", "text", "preflight", "chi2", "peak_chi2", "tv_interval", "nominal"},
                "unregistered receipt fields")
        require(row["index"] == i + 1 and row["request"] == query, "wrong request or order")
        modes = ("copy",) if query == "repeat" else MODES
        trials = row["preflight"]
        require(0 < len(trials) <= len(modes), "invalid candidate list")
        for n, trial in enumerate(trials):
            require(set(trial) == {"mode", "outcomes", "unsafe_tail"}, "unexpected preflight fields")
            mode = modes[n]
            require(trial["mode"] == mode, "changed mechanism preference order")
            kernels = kernel(model, query, mode, last)
            proofs = trial["outcomes"]
            require(set(proofs) == set(kernels), "missing or extra possible outcome")
            successors = {y: tuple(w * k for w, k in zip(weights, law)) for y, law in kernels.items()}
            values = {y: verify_certificate(model.vertices, w, proofs[y]) for y, w in successors.items()}
            if n + 1 < len(trials):
                if max(values.values()) <= model.budget:
                    require(policy == "reserve" and trial["unsafe_tail"] is not None,
                            "safe earlier candidate was bypassed")
                    check_tail_witness(model, i, last, successors, trial["unsafe_tail"], floor)
                else:
                    require(trial["unsafe_tail"] is None, "unexpected future proof")
            else:
                require(max(values.values()) <= model.budget and trial["unsafe_tail"] is None,
                        "unsafe selected channel")
                if policy == "reserve":
                    require(all(suffix(i + 1, next_context(query, y, last), w, floor) for y, w in successors.items()),
                            "selected channel left no safe continuation at the reference fidelity")
        y = row["outcome"]
        require(row["mode"] == mode and y in kernels and row["text"] == render_answer(model, query, y),
                "unrecognised or inconsistent exported content")
        weights = successors[y]  # Keep absolute joint-likelihood factors in this implementation.
        peak = max(peak, values[y])
        require(F(row["chi2"]) == values[y] and F(row["peak_chi2"]) == peak, "incorrect prefix risk")
        verify_nominal(model, weights, row["nominal"])
        verify_tv_interval(model.vertices, weights, row["tv_interval"])
        last = next_context(query, y, last)
    return len(rows)


def checked_json(path):
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError("duplicate JSON key")
            obj[k] = v
        return obj
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--case", default="wearable")
    parser.add_argument("--profile", default="limited_context")
    args = parser.parse_args()
    try:
        model = load_model(args.model, args.case, args.profile)
        n = verify_receipt(model, checked_json(args.receipt))
    except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError, OSError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
    print(f"PASS: {n} releases, including every alternative output of each preflight.")

if __name__ == "__main__":
    main()
