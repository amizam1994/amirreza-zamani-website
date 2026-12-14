# SPDX-License-Identifier: MIT
"""Run a local, single-recipient session for the registered synthetic schedule."""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path
from audit import new_step, preflight
from twin import DEFAULT_MODEL, answer_bit, load_model, mode_label, receipt_header
from planning import Planner
from verify import verify_receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--profile", default="limited_context")
    parser.add_argument("--case", default="wearable")
    parser.add_argument("--out", type=Path, default=Path("owner-receipt.json"))
    parser.add_argument("--policy", choices=("reserve", "greedy"), default="reserve")
    args = parser.parse_args()
    model = load_model(args.model, args.case, args.profile)
    if args.out.exists():
        parser.error("choose a new output file")
    planner = Planner(model) if args.policy == "reserve" else None
    receipt = receipt_header(model, planner)
    ell, last, peak = model.ones, None, F(0)
    print("Synthetic session. Keep the receipt private. Only the labelled export text is for the recipient.")
    for i, query in enumerate(model.schedule):
        mode, ch, trials = preflight(model, query, last, ell, planner, i)
        print(f"Request {i+1}: {query}. Allowed channel before reading a flag: {mode}.")
        if len(ch) == 1:
            out = next(iter(ch))
        else:
            bit = input("Enter an invented yes/no flag: ").strip().lower()
            while bit not in ("yes", "no"):
                bit = input("Use yes or no: ").strip().lower()
            out = answer_bit(mode, bit)
        row, last, ell, peak = new_step(model, i, last, ell, peak, mode, ch, trials, out)
        receipt["steps"].append(row)
        print(f"Export: {mode_label(mode)}. {row['text']}")
        print(f"Owner view: transcript chi-square {float(F(row['chi2'])):.4f}; peak {float(peak):.4f}.")
    verify_receipt(model, receipt)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(f"Verified. Saved your local receipt in {args.out}.")

if __name__ == "__main__":
    main()
