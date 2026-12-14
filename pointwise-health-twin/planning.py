# SPDX-License-Identifier: MIT
"""Reserve a safe continuation for a registered finite schedule."""
from functools import lru_cache
from accounting import robust_chi2, update
from twin import MODES, kernel, next_context


class Planner:
    def __init__(self, model, rejection=None):
        self.model = model
        if rejection is None:
            def rejection(weights):
                proof = robust_chi2(model.vertices, weights)
                return proof if proof.value > model.budget else None

        @lru_cache(maxsize=16384)
        def failure(index, last, evidence, fixed_mode):
            if index == len(model.schedule):
                return None
            query = model.schedule[index]
            mode = "copy" if query == "repeat" else fixed_mode
            for y, conditional in kernel(model, query, mode, last).items():
                ell = update(evidence, conditional)
                cert = rejection(ell)
                if cert is not None:
                    return (y,), cert
                tail = failure(index + 1, next_context(query, y, last), ell, fixed_mode)
                if tail is not None:
                    path, cert = tail
                    return (y,) + path, cert
            return None

        self.failure = failure
        self.floor = next(mode for mode in MODES if failure(0, None, model.ones, mode) is None)

    def failed_continuation(self, index, last, evidence, branches):
        query = self.model.schedule[index]
        for y, conditional in branches.items():
            failure = self.failure(index + 1, next_context(query, y, last), update(evidence, conditional), self.floor)
            if failure is not None:
                path, cert = failure
                return (y, *path), cert
        return None

    def counterexample(self, index, last, evidence, branches):
        failure = self.failed_continuation(index, last, evidence, branches)
        if failure is not None:
            path, cert = failure
            return {"outcomes": list(path), "witness": cert.record()}
        return None
