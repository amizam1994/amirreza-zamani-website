# SPDX-License-Identifier: MIT
"""Enumerate exact model probabilities over all positive-probability public histories."""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
from accounting import dot, robust_chi2, update
from audit import preflight
from twin import FIDELITY, MODES, kernel, next_context
from planning import Planner
from verify import verify_certificate


@dataclass
class Totals:
    fresh: F = F(0)
    correct: F = F(0)
    answered: F = F(0)
    exact: F = F(0)
    peak: F = F(0)
    terminal_probability: F = F(0)
    prefixes: int = 0
    breaches: int = 0
    leaves: int = 0


def additive_choice(model, query, last, product):
    """Comparator spending worst-case log likelihood range each round; valid for every prior."""
    for mode in (("copy",) if query == "repeat" else MODES):
        ch = kernel(model, query, mode, last)
        factor = max(max(row) / min(row) for row in ch.values())
        new = product * factor
        if (new - 1)**2 / (4 * new) <= model.budget:
            return mode, ch, new
    raise ValueError("infeasible comparator prefix")


def evaluate(model, policy):
    totals = Totals()
    planner = Planner(model) if policy == "reserve" else None

    def walk(i, last, joint, scaled, product):
        reach = dot(model.nominal, joint)
        if i == len(model.schedule):
            totals.terminal_probability += reach
            totals.leaves += 1
            return
        query = model.schedule[i]
        if policy in ("greedy", "reserve"):
            mode, ch, _ = preflight(model, query, last, scaled, planner, i)
        elif policy == "additive":
            mode, ch, product = additive_choice(model, query, last, product)
        elif isinstance(policy, dict):
            mode = "copy" if query == "repeat" else policy[query]
            ch = kernel(model, query, mode, last)
        elif policy in MODES:
            mode = "copy" if query == "repeat" else policy
            ch = kernel(model, query, mode, last)
        else:
            raise ValueError("unrecognised policy")
        if query != "repeat":
            totals.fresh += reach
            totals.correct += reach * FIDELITY[mode]
            totals.answered += reach * (mode != "withhold")
            totals.exact += reach * (mode == "exact")
        for y, v in ch.items():
            absolute = tuple(a * b for a, b in zip(joint, v))
            acc = update(scaled, v)
            cert = robust_chi2(model.vertices, acc)
            # Independent tangent check uses absolute joint likelihoods, without optimizer scaling.
            value = verify_certificate(model.vertices, absolute, cert.record())
            totals.prefixes += 1
            totals.breaches += int(value > model.budget)
            totals.peak = max(totals.peak, value)
            walk(i + 1, next_context(query, y, last), absolute, acc, product)
    walk(0, None, model.ones, model.ones, F(1))
    if totals.terminal_probability != 1 or totals.fresh != sum(q != "repeat" for q in model.schedule):
        raise ArithmeticError("tree mass or utility denominator is inconsistent")
    return {"accuracy": str(totals.correct / totals.fresh), "answered": str(totals.answered / totals.fresh),
            "exact_mode": str(totals.exact / totals.fresh), "worst_chi2": str(totals.peak),
            "breaches": totals.breaches, "prefixes": totals.prefixes, "leaves": totals.leaves}


def best_public_forecast(model, *, score="accuracy"):
    """Best forecast using public information only under the same feedback law.

    Every candidate transcript is fixed before any private flag is read. Randomizing
    over such transcripts cannot improve the expected score of the best one. For
    the Bayes endpoint, a recipient may guess differently from the public output.
    """
    if score not in ("accuracy", "bayes_accuracy"):
        raise ValueError("unknown forecast scoring rule")
    @lru_cache(maxsize=None)
    def plan(index, last):
        if index == len(model.schedule):
            return F(0), ()
        query = model.schedule[index]
        if query == "repeat":
            tail_score, tail_path = plan(index + 1, last)
            return tail_score, (last, *tail_path)
        context = "after_yes" if last == "yes" else "usual"
        probability_yes = dot(model.nominal, model.channels[query][context])
        options = []
        for output, correct in (("yes", probability_yes), ("no", 1 - probability_yes)):
            immediate = max(probability_yes, 1 - probability_yes) if score == "bayes_accuracy" else correct
            future, path = plan(index + 1, output)
            options.append((immediate + future, (output, *path)))
        return max(options, key=lambda option: option[0])

    total, path = plan(0, None)
    fresh = sum(query != "repeat" for query in model.schedule)
    return {
        "accuracy": str(total / fresh), "answered": "1", "exact_mode": "0",
        "worst_chi2": "0", "breaches": 0, "prefixes": len(path), "leaves": 1,
        "public_outputs": list(path),
    }


def matched_comparison(model):
    fixed = {mode: evaluate(model, mode) for mode in MODES}
    eligible = [m for m in MODES if fixed[m]["breaches"] == 0]
    chosen = max(eligible, key=lambda m:F(fixed[m]["accuracy"]))
    receipt = evaluate(model, "reserve")
    greedy = evaluate(model, "greedy")
    additive = evaluate(model, "additive")
    if receipt["breaches"] or additive["breaches"]:
        raise ArithmeticError("protected policy exceeded the cap")
    # Two fixed signal-specific fidelities are a stronger comparator than one shared setting.
    queries = tuple(sorted(set(model.schedule) - {"repeat"}))
    weights = {q: model.schedule.count(q) for q in queries}
    configs = sorted(product(MODES, repeat=len(queries)),
                   key=lambda ms:-sum(weights[q] * FIDELITY[m] for q, m in zip(queries, ms)))
    for modes in configs:
        config = dict(zip(queries, modes))
        result = evaluate(model, config)
        if result["breaches"] == 0:
            task_static = result
            break
    forecast = best_public_forecast(model)
    stronger = max(F(result["accuracy"]) for result in (task_static, additive, greedy, forecast))
    # Signal-independent comparator: issue no data, guess the more likely flag at its nominal law.
    # No exported observations are available. The no-export context is 'usual' throughout.
    guess = sum(max((r := dot(model.nominal, model.channels[q]["usual"])), 1 - r)
              for q in model.schedule if q != "repeat") / sum(weights.values())
    return {"case": model.case, "profile": model.profile, "budget": str(model.budget),
            "reserve": receipt, "greedy": greedy, "additive": additive, "best_fixed": fixed[chosen], "fixed_mode": chosen,
            "best_static_by_query": task_static, "static_by_query_modes": config, "public_forecast": forecast,
            "prior_guess_accuracy": str(guess), "unrestricted": fixed["exact"], "fixed_search": fixed,
            "gap_over_stronger": str(F(receipt["accuracy"]) - stronger)}
