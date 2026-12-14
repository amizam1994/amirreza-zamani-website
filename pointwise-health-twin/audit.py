# SPDX-License-Identifier: MIT
"""Choose a channel before accessing the private flag; preserve proofs on the owner's device."""
from fractions import Fraction as F
from accounting import diagnostics, robust_chi2, update
from variation import robust_tv_interval
from twin import MODES, kernel, next_context, receipt_header, render_answer


def preflight(model, query, last, evidence, planner=None, index=None):
    modes = ("copy",) if query == "repeat" else MODES
    trials = []
    for mode in modes:
        branch = kernel(model, query, mode, last)
        certificates = {y: robust_chi2(model.vertices, update(evidence, v))
                        for y, v in branch.items()}
        safe = all(c.value <= model.budget for c in certificates.values())
        failure = planner.counterexample(index, last, evidence, branch) if planner and safe else None
        trials.append({"mode": mode, "outcomes": {y: c.record() for y, c in certificates.items()},
                       "unsafe_tail": failure})
        if safe and failure is None:
            return mode, branch, trials
    raise ValueError("no safe channel from this prefix; check the model and incoming state")


def new_step(model, index, last, evidence, peak, mode, branch, trials, output):
    if output not in branch:
        raise ValueError("outcome is impossible for the selected mode")
    query = model.schedule[index]
    evidence = update(evidence, branch[output])
    current = F(trials[-1]["outcomes"][output]["chi2"])
    peak = max(peak, current)
    tv = robust_tv_interval(model.vertices, evidence)
    row = {"tv_interval": [str(x) for x in tv], "index": index + 1, "request": query, "mode": mode, "outcome": output,
           "text": render_answer(model, query, output), "preflight": trials,
           "chi2": str(current), "peak_chi2": str(peak),
           "nominal": diagnostics(model.nominal, evidence)}
    return row, next_context(query, output, last), evidence, peak


def fixture_receipt(model, planner=None):
    """Choose a feasible illustrative path, without sampling or using private data."""
    receipt = receipt_header(model, planner)
    evidence, last, peak = model.ones, None, F(0)
    tape = ("yes", "yes", "no", "no", "yes", "no", "no")
    for i, query in enumerate(model.schedule):
        mode, branch, trials = preflight(model, query, last, evidence, planner, i)
        requested = tape[i % len(tape)]
        output = requested if requested in branch else next(iter(branch))
        row, last, evidence, peak = new_step(model, i, last, evidence, peak, mode, branch, trials, output)
        receipt["steps"].append(row)
    return receipt
