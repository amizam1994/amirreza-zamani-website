# SPDX-License-Identifier: MIT
"""Declared synthetic twin, public request schedule and sharing mechanisms."""
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path
from secrets import randbelow

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "fixtures" / "pilot.json"
FIDELITY = {"exact": F(1), "noise_7_8": F(7, 8), "noise_3_4": F(3, 4),
            "noise_5_8": F(5, 8), "noise_9_16": F(9, 16), "withhold": F(0)}
MODES = tuple(FIDELITY)
ONE, ZERO = F(1), F(0)
RECEIPT_VERSION = "1.0"


@dataclass(frozen=True)
class Model:
    states: tuple
    vertices: tuple
    nominal: tuple
    schedule: tuple
    channels: dict
    text: dict
    digest: str
    case: str
    profile: str
    budget: F

    @property
    def ones(self):
        return (ONE,) * len(self.states)


def load_model(path=DEFAULT_MODEL, case="wearable", profile="limited_context"):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    states = tuple(data["states"])
    if len(states) < 2 or len(set(states)) != len(states):
        raise ValueError("secret alphabet must contain distinct states")
    if case not in data["cases"] or profile not in data["profiles"]:
        raise ValueError("unknown scenario or recipient profile")
    vertices = tuple(tuple(F(p) for p in v) for v in data["profiles"][profile])
    if not vertices or any(len(v) != len(states) or min(v) <= 0 or sum(v) != 1 for v in vertices):
        raise ValueError("invalid prior vertices")
    nominal = tuple(sum(c, ZERO) / len(vertices) for c in zip(*vertices))
    spec = data["cases"][case]
    channels = {key: {ctx: tuple(map(F, row)) for ctx, row in table.items()}
                for key, table in spec["channels"].items()}
    for table in channels.values():
        if set(table) != {"usual", "after_yes"} or any(len(row) != len(states)
                or any(x <= 0 or x >= 1 for x in row) for row in table.values()):
            raise ValueError("need positive, strictly subunit conditional signal probabilities")
    schedule = tuple(spec["schedule"])
    if (not schedule or schedule[0] == "repeat" or "repeat" in channels
            or any(c not in channels and c != "repeat" for c in schedule)):
        raise ValueError("unsupported request or empty schedule")
    texts = data["templates"]
    for key in schedule:
        expected = {"yes", "no", "withheld"}
        if set(texts[key]) != expected or len(set(texts[key].values())) != 3:
            raise ValueError("answer text must be a deterministic, unambiguous template")
    budget = F(data["chi2_budget"])
    if budget < 0:
        raise ValueError("negative budget")
    return Model(states, vertices, nominal, schedule, channels, texts,
                 hashlib.sha256(raw).hexdigest(), case, profile, budget)


def kernel(model, query, mode, last):
    """Public conditional output law by secret; all dependencies use observed history."""
    if query == "repeat":
        if mode != "copy" or last is None:
            raise ValueError("repeat requires an earlier answer in this recipient's history")
        return {last: model.ones}
    if query not in model.channels or mode not in MODES:
        raise ValueError("unsupported request or release mechanism")
    if mode == "withhold":
        return {"withheld": model.ones}
    sensitivity = model.channels[query]["after_yes" if last == "yes" else "usual"]
    a = FIDELITY[mode]
    yes = tuple(a * r + (1 - a) * (1 - r) for r in sensitivity)
    return {"yes": yes, "no": tuple(1 - r for r in yes)}


def next_context(query, output, last):
    return last if query == "repeat" else output


def render_answer(model, query, output):
    return model.text[query][output]


def mode_label(mode):
    """Recipient-facing description computed only from the publicly selected mode."""
    if mode == "copy":
        return "Copy of the earlier indicator"
    if mode == "withhold":
        return "No indicator released"
    if mode == "exact":
        return "Exact indicator"
    probability = 100 * float(FIDELITY[mode])
    return f"Randomized indicator ({probability:g}% probability of retaining the source flag)"


def answer_bit(mode, bit):
    """Apply the declared binary randomizer locally using unreleased system randomness."""
    if mode == "withhold":
        return "withheld"
    if bit not in ("yes", "no") or mode not in MODES:
        raise ValueError("provide a registered binary flag")
    a = FIDELITY[mode]
    keep = randbelow(a.denominator) < a.numerator
    return bit if keep else ("no" if bit == "yes" else "yes")


def receipt_header(model, planner=None):
    return {"license": "SPDX-License-Identifier: CC0-1.0", "schema": RECEIPT_VERSION,
            "model_sha256": model.digest, "case": model.case, "profile": model.profile,
            "budget_chi2": str(model.budget), "policy": "reserve" if planner else "greedy",
            "reserve_mode": planner.floor if planner else None, "steps": []}
