# SPDX-License-Identifier: MIT
"""Compare five point-wise release guards with the same finite transcript planner."""
import csv
import json
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt, log
from pathlib import Path

from accounting import dot, robust_chi2, update, worst_lift
from benchmark import best_public_forecast
from planning import Planner
from smooth_risk import hellinger_affinity_sq_lower, kl_upper, sqrt_floor
from twin import DEFAULT_MODEL, FIDELITY, MODES, load_model, next_context, kernel
from variation import robust_tv_interval, tv_parts_within, tv_segments
from verify import event_tv_exceeds, verify_certificate

EVENT_LIMIT = F(1, 5)
LIFT_LIMIT = F(5, 4)
DESIGN_GRID = tuple(F(k, 100) for k in range(51))
BASE_ACCOUNTANTS = ("pearson", "pml", "tv")
ACCOUNTANTS = (*BASE_ACCOUNTANTS, "hellinger", "kl")


def direct_lift_check(vertices, weights, factor):
    """Independently recover the worst ratio by explicitly computing posterior probabilities."""
    observed = []
    for prior in vertices:
        mass = sum(p * w for p, w in zip(prior, weights))
        posterior = [p * w / mass for p, w in zip(prior, weights)]
        observed.extend(q / p for q, p in zip(posterior, prior))
    if max(observed) != factor:
        raise ArithmeticError("PML vertex witness or upper bound is wrong")


def common_cap(accountant, delta):
    if accountant == "tv":
        return delta
    if accountant == "pearson":
        return 4 * delta**2
    if accountant == "pml":
        return 1 / (1 - delta)
    if accountant == "hellinger":
        return delta**2 / 2
    if accountant == "kl":
        return 2 * delta**2
    raise ValueError("unknown accountant")


def pearson_cap_for_lift(vertices, factor):
    smallest = min(min(v) for v in vertices)
    return (factor - 1)**2 * smallest / (1 - smallest)


class ScenarioComparison:
    def __init__(self, model):
        self.model = model
        vertices = model.vertices

        @lru_cache(maxsize=16384)
        def lift(weights):
            return worst_lift(vertices, weights)

        @lru_cache(maxsize=16384)
        def audit(weights):
            certificate = robust_chi2(vertices, weights)
            chi = verify_certificate(vertices, weights, certificate.record())
            factor = lift(weights)
            direct_lift_check(vertices, weights, factor)
            return chi, factor

        @lru_cache(maxsize=16384)
        def above_event_limit(weights):
            return event_tv_exceeds(vertices, weights, EVENT_LIMIT)

        @lru_cache(maxsize=16384)
        def tv_parts(weights):
            return tuple(tv_segments(vertices, weights))

        @lru_cache(maxsize=32768)
        def crosscheck_tv(weights, bound):
            return event_tv_exceeds(vertices, weights, bound)

        @lru_cache(maxsize=4096)
        def tv_enclosure(weights):
            return robust_tv_interval(vertices, weights)

        self.tv_parts = tv_parts
        self.crosscheck_tv = crosscheck_tv
        self.lift = lift
        self.audit = audit
        self.above_event_limit = above_event_limit
        self.tv_enclosure = tv_enclosure
        self.affinity_lower = lru_cache(maxsize=8192)(
            lambda w: hellinger_affinity_sq_lower(vertices, w))
        self.kl_upper = lru_cache(maxsize=8192)(lambda w: kl_upper(vertices, w))

    def inspect(self, accountant, cap):
        if accountant not in ACCOUNTANTS:
            raise ValueError("unknown accountant")
        model = self.model
        affinity_cutoff = (1 - cap)**2

        @lru_cache(maxsize=8192)
        def rejection(weights):
            if accountant == "tv":
                return None if tv_parts_within(self.tv_parts(weights), cap) else True
            if accountant == "hellinger":
                return True if cap < 1 and self.affinity_lower(weights) < affinity_cutoff else None
            if accountant == "kl":
                return True if self.kl_upper(weights) > cap else None
            value = (self.lift(weights) if accountant == "pml"
                     else robust_chi2(model.vertices, weights).value)
            return value if value > cap else None

        plan = Planner(model, rejection=rejection)
        decoded = F(0)
        correct = F(0)
        supplied = F(0)
        scored = F(0)
        total_mass = F(0)
        histories = {}
        prefixes = 0
        over_event_limit = 0
        max_chi = F(0)
        max_lift = F(1)

        def walk(i, last, joint, evidence):
            nonlocal correct, decoded, supplied, scored, total_mass, prefixes, over_event_limit, max_chi, max_lift
            reach = dot(model.nominal, joint)
            if i == len(model.schedule):
                total_mass += reach
                return
            query = model.schedule[i]
            for mode in (("copy",) if query == "repeat" else MODES):
                branches = kernel(model, query, mode, last)
                if any(rejection(update(evidence, w)) is not None for w in branches.values()):
                    continue
                if plan.failed_continuation(i, last, evidence, branches) is None:
                    break
            else:
                raise ArithmeticError("no safe continuation")
            if query != "repeat":
                scored += reach
                correct += reach * FIDELITY[mode]
                # Joint mass of (current public history, underlying permitted flag).
                ctx = "after_yes" if last == "yes" else "usual"
                mass_yes = sum(p * h * r for p, h, r in zip(model.nominal, joint, model.channels[query][ctx]))
                decoded += optimal_flag_guess(mass_yes, reach - mass_yes, mode)
                supplied += reach * (mode != "withhold")
            for output, row in branches.items():
                child = tuple(a * b for a, b in zip(joint, row))
                # Rebuild the normalized transcript from its absolute likelihoods for this audit.
                weights = tuple(x / max(child) for x in child)
                chi, factor = self.audit(weights)
                above = self.above_event_limit(weights)
                if accountant == "tv":
                    failed = above if cap == EVENT_LIMIT else self.crosscheck_tv(weights, cap)
                elif accountant in ("pearson", "pml"):
                    failed = (chi if accountant == "pearson" else factor) > cap
                else:
                    failed = rejection(weights) is not None
                if failed:
                    raise ArithmeticError("transcript audit rejected a prefix")
                histories[weights] = None
                prefixes += 1
                max_chi = max(max_chi, chi)
                max_lift = max(max_lift, factor)
                over_event_limit += above
                walk(i + 1, next_context(query, output, last), child, weights)

        walk(0, None, model.ones, model.ones)
        if total_mass != 1 or scored != sum(q != "repeat" for q in model.schedule):
            raise ArithmeticError("incorrect transcript probability or utility denominator")
        return {
            "accountant": accountant, "native_cap": str(cap), "fallback": plan.floor,
            "accuracy": str(correct / scored), "bayes_accuracy": str(decoded / scored),
            "coverage": str(supplied / scored),
            "peak_chi2": str(max_chi), "peak_lift": str(max_lift),
            "prefixes": prefixes, "above_20pp_tv": over_event_limit,
        }, tuple(histories)

    def peak_tv(self, histories):
        # Most histories are far from the maximum. The interval is refined only for
        # histories whose event shifts can exceed the best lower bound seen so far.
        lo = hi = F(0)
        witness = None
        for weights in histories:
            if self.crosscheck_tv(weights, lo):
                new_lo, new_hi = self.tv_enclosure(weights)
                if new_lo > lo:
                    lo, witness = new_lo, weights
                hi = max(hi, new_hi)
        if hi - lo > F(1, 2**20) or any(
            self.crosscheck_tv(w, hi) for w in histories
        ) or (lo > 0 and not self.crosscheck_tv(witness, lo)):
            raise ArithmeticError("independent event audit rejected the peak TV interval")
        return [str(lo), str(hi)]


def optimal_flag_guess(mass_yes, mass_no, mode):
    """Unnormalized Bayes-correct mass after the reported symbol, including withholding."""
    if mode == "withhold":
        return max(mass_yes, mass_no)
    a = FIDELITY[mode]
    return max(a * mass_yes, (1 - a) * mass_no) + max((1 - a) * mass_yes, a * mass_no)


def compare_scenario(model):
    audit = ScenarioComparison(model)
    rows = []
    primary = {}
    all_histories = {}
    for delta in DESIGN_GRID:
        for ident in ACCOUNTANTS:
            row, histories = audit.inspect(ident, common_cap(ident, delta))
            row["design_delta"] = str(delta)
            all_histories[(ident, row["native_cap"])] = histories
            if F(row["bayes_accuracy"]) < F(row["accuracy"]):
                raise ArithmeticError("an optimal decoder cannot lose to the reported symbol")
            if delta == EVENT_LIMIT:
                if row["above_20pp_tv"] != 0:
                    raise ArithmeticError("common event guarantee failed")
                row["peak_tv_interval"] = audit.peak_tv(histories)
                primary[ident] = dict(row)
            rows.append(row)
    min_prior = min(min(v) for v in model.vertices)
    shift = (LIFT_LIMIT - 1) * min_prior
    relative_caps = {
        "pearson": pearson_cap_for_lift(model.vertices, LIFT_LIMIT),
        "tv": shift,
        "hellinger": min_prior * (sqrt_floor(LIFT_LIMIT) - 1)**2 / 2,
        "kl": 2 * shift**2,
    }
    relative = {"pml": dict(primary["pml"])}
    for ident, cap in relative_caps.items():
        row, histories = audit.inspect(ident, cap)
        if F(row["peak_lift"]) > LIFT_LIMIT:
            raise ArithmeticError("calibration missed the maximum lift promise")
        row["peak_tv_interval"] = audit.peak_tv(histories)
        all_histories[(ident, row["native_cap"])] = histories
        relative[ident] = row
    forecasts = {score: best_public_forecast(model, score=score)
                 for score in ("accuracy", "bayes_accuracy")}
    selection = {}
    for target in ("absolute", "relative"):
        selection[target] = {}
        candidates = rows if target == "absolute" else [*rows, *relative.values()]
        for ident in ACCOUNTANTS:
            eligible = [r for r in candidates if r["accountant"] == ident and
                        (r["above_20pp_tv"] == 0 if target == "absolute" else F(r["peak_lift"]) <= LIFT_LIMIT)]
            selection[target][ident] = {}
            for score in ("accuracy", "bayes_accuracy"):
                forecast = forecasts[score]["accuracy"]
                selected = max(eligible, key=lambda r: (F(r[score]), -F(r["native_cap"])))
                if "peak_tv_interval" not in selected:
                    histories = all_histories[(ident, selected["native_cap"])]
                    selected["peak_tv_interval"] = audit.peak_tv(histories)
                best = dict(selected)
                public_wins = F(forecast) >= F(selected[score])
                best["with_public_forecast"] = forecast if public_wins else selected[score]
                best["reported_policy"] = "public_forecast" if public_wins else "reserve"
                best["reported_peak_lift"] = "1" if public_wins else selected["peak_lift"]
                best["reported_peak_chi2"] = "0" if public_wins else selected["peak_chi2"]
                best["reported_peak_tv_interval"] = ["0", "0"] if public_wins else selected["peak_tv_interval"]
                selection[target][ident][score] = best
    return {
        "case": model.case, "profile": model.profile, "absolute": primary, "relative": relative,
        "grid_best": selection, "grid": rows,
        "public_forecast": forecasts["accuracy"]["accuracy"],
        "public_bayes_forecast": forecasts["bayes_accuracy"]["accuracy"],
        "forecast_paths": {score: result["public_outputs"] for score, result in forecasts.items()},
    }


def binary_optimum(prior, prevalence, x_given_zero, x_given_one, accountant, cap):
    """Optimal accuracy of any binary-task decoder with X-Y-U for two-point examples.

    theta = P(Y=1|U) has mean prevalence. The posterior of the secret is affine
    in theta. The allowed interval and the chord of the Bayes accuracy are exact.
    """
    if not 0 < prior < 1 or not 0 < prevalence < 1 or min(x_given_zero, x_given_one) < 0 or max(x_given_zero, x_given_one) > 1:
        raise ValueError("binary examples require a valid, nondegenerate joint law")
    if cap < 0 or (accountant == "pml" and cap < 1):
        raise ValueError("invalid privacy cap")
    if prior != (1 - prevalence) * x_given_zero + prevalence * x_given_one:
        raise ValueError("inconsistent joint distribution")
    if accountant == "pml":
        low = max(F(0), 1 - cap * (1 - prior))
        high = min(F(1), cap * prior)
    elif accountant == "tv":
        low, high = prior - cap, prior + cap
    elif accountant == "pearson":
        radius2 = cap * prior * (1 - prior)
        if max((x_given_zero - prior)**2, (x_given_one - prior)**2) <= radius2:
            return F(1)
        radius = F(isqrt(radius2.numerator), isqrt(radius2.denominator))
        if radius**2 != radius2:
            raise ValueError("the partial-interval fixture requires rational endpoints")
        low, high = prior - radius, prior + radius
    else:
        raise ValueError("unknown accountant")
    slope = x_given_one - x_given_zero
    if not slope:
        return F(1)
    bounds = sorted(((low - x_given_zero) / slope, (high - x_given_zero) / slope))
    left, right = max(F(0), bounds[0]), min(F(1), bounds[1])
    if not left <= prevalence <= right:
        raise ArithmeticError("constant release should be feasible")
    def utility(theta):
        return max(theta, 1 - theta)
    if left == right:
        return utility(left)
    mix = (prevalence - left) / (right - left)
    return (1 - mix) * utility(left) + mix * utility(right)


def binary_examples():
    fixtures = {
        "rare_state_rises": (F(1, 100), F(1, 5), F(1, 400), F(1, 25)),
        "rare_state_falls": (F(1, 5), F(1, 5), F(49, 200), F(1, 50)),
    }
    return {name: {ident: str(binary_optimum(*params, ident, common_cap(ident, EVENT_LIMIT)))
                   for ident in BASE_ACCOUNTANTS} for name, params in fixtures.items()}


def export_comparison(out):
    spec = json.loads(DEFAULT_MODEL.read_text(encoding="utf-8"))
    rows = [compare_scenario(load_model(DEFAULT_MODEL, case, profile))
            for case in spec["cases"] for profile in spec["profiles"]]
    payload = {"license": "SPDX-License-Identifier: CC0-1.0",
               "event_limit": str(EVENT_LIMIT), "relative_lift_limit": str(LIFT_LIMIT),
               "design_grid": list(map(str, DESIGN_GRID)), "binary_optima": binary_examples(),
               "scenarios": rows}
    detail = Path(out) / "pml_comparison.json"
    detail.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    table = Path(out) / "pml_comparison.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["spdx", "case", "profile", "comparison", "accountant", "native_cap",
                         "design_delta", "correct_supplied", "bayes_accuracy", "coverage", "peak_chi2", "peak_lift",
                         "peak_pml_nats", "prefixes", "above_20pp_tv", "peak_tv_lo", "peak_tv_hi",
                         "reported_policy", "score_with_public_forecast", "reported_peak_lift",
                         "reported_peak_chi2", "reported_peak_tv_lo", "reported_peak_tv_hi"])
        for scenario in rows:
            groups = [("grid", scenario["grid"])]
            groups.extend((k, scenario[k].values()) for k in ("absolute", "relative"))
            for target, by_metric in scenario["grid_best"].items():
                for score in ("accuracy", "bayes_accuracy"):
                    groups.append(("grid_best_" + target + "_" + score,
                                   [by_metric[ident][score] for ident in ACCOUNTANTS]))
            for kind, records in groups:
                for r in records:
                    tv = r.get("peak_tv_interval", ("", ""))
                    writer.writerow(["SPDX-License-Identifier: CC0-1.0", scenario["case"], scenario["profile"],
                                     kind, r["accountant"], r["native_cap"], r.get("design_delta", ""),
                                     r["accuracy"], r["bayes_accuracy"], r["coverage"], r["peak_chi2"], r["peak_lift"],
                                     f"{log(float(F(r['peak_lift']))):.8f}", r["prefixes"], r["above_20pp_tv"], *tv,
                                     r.get("reported_policy", ""), r.get("with_public_forecast", ""),
                                     r.get("reported_peak_lift", ""), r.get("reported_peak_chi2", ""),
                                     *r.get("reported_peak_tv_interval", ("", ""))])
    return detail, table
