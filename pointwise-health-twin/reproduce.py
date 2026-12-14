# SPDX-License-Identifier: MIT
"""Rebuild the finite health-twin pilot, verify its receipts and check the released snapshot."""
import argparse
import csv
import hashlib
import json
import sys
import unittest
from fractions import Fraction
from pathlib import Path

from audit import fixture_receipt
from benchmark import matched_comparison
from comparison import export_comparison
from planning import Planner
from twin import DEFAULT_MODEL, ROOT, load_model
from verify import verify_receipt
from viewer import receipt_html


def write_json(path, obj):
    body = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False)
    path.write_text(body + "\n", encoding="utf-8")


def write_results(out, results):
    pilot = out / "pilot.json"
    write_json(pilot, {"license": "SPDX-License-Identifier: CC0-1.0", "experiments": results})
    summary = out / "pilot.csv"
    policies = (
        "reserve", "greedy", "best_static_by_query", "public_forecast",
        "best_fixed", "additive", "unrestricted",
    )
    with summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([
            "spdx", "case", "profile", "policy", "accuracy", "coverage",
            "worst_chi2", "breached_prefixes", "prefixes",
        ])
        for case in results:
            for policy in policies:
                metrics = case[policy]
                numeric = [
                    f"{float(Fraction(metrics[key])):.8f}"
                    for key in ("accuracy", "answered", "worst_chi2")
                ]
                writer.writerow([
                    "SPDX-License-Identifier: CC0-1.0", case["case"], case["profile"],
                    policy, *numeric, metrics["breaches"], metrics["prefixes"],
                ])
    return pilot, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "out")
    out = parser.parse_args().out.resolve()
    snapshot = ROOT / "examples"
    if out == snapshot or snapshot in out.parents:
        parser.error("The released snapshots live in examples/. Choose a different output directory.")

    tests = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    test_result = unittest.TextTestRunner(verbosity=1).run(tests)
    if not test_result.wasSuccessful():
        return 1

    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(DEFAULT_MODEL.read_text(encoding="utf-8"))
    results = []
    generated_files = []
    for case in spec["cases"]:
        for profile in spec["profiles"]:
            model = load_model(DEFAULT_MODEL, case, profile)
            receipt = fixture_receipt(model, Planner(model))
            verify_receipt(model, receipt)

            base = case + "_" + profile
            json_path = out / (base + ".json")
            html_path = out / (base + ".html")
            write_json(json_path, receipt)
            html_path.write_text(receipt_html(model, receipt), encoding="utf-8")
            generated_files.extend([json_path, html_path])

            row = matched_comparison(model)
            results.append(row)
            gain = 100 * Fraction(row["gap_over_stronger"])
            score = 100 * Fraction(row["reserve"]["accuracy"])
            print(
                f"{case} / {profile}: {float(score):.2f}% correct, "
                f"{float(gain):.2f} points above the strongest safe alternative, "
                f"{row['reserve']['breaches']}/{row['reserve']['prefixes']} prefixes above cap."
            )

    generated_files.extend(write_results(out, results))
    comparison_json, comparison_csv = export_comparison(out)
    comparisons = json.loads(comparison_json.read_text(encoding="utf-8"))["scenarios"]
    for original, paired in zip(results, comparisons, strict=True):
        if original["reserve"]["accuracy"] != paired["absolute"]["pearson"]["accuracy"]:
            raise ArithmeticError("matched Pearson planner disagrees with the original implementation")
    generated_files.extend((comparison_json, comparison_csv))
    manifest = out / "SHA256SUMS.txt"
    lines = ["# SPDX-License-Identifier: CC0-1.0\n"]
    for path in sorted(generated_files):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.name}\n")
    manifest.write_text("".join(lines), encoding="utf-8")

    # The snapshot can be absent while developing a new model. Distributed releases include it.
    reference = snapshot / manifest.name
    if reference.exists():
        if reference.read_bytes() != manifest.read_bytes():
            print("Snapshot mismatch: rebuilt results differ from the release manifest.", file=sys.stderr)
            return 2
        for path in generated_files:
            bundled = snapshot / path.name
            if not bundled.is_file() or bundled.read_bytes() != path.read_bytes():
                print(f"Snapshot mismatch: bundled file {path.name} differs from reconstruction.", file=sys.stderr)
                return 2
    count = sum(row["reserve"]["prefixes"] for row in results)
    print(f"PASS: {count} reserve-policy prefixes, {len(results)} scenarios, {test_result.testsRun} tests.")
    print(f"Owner views, machine-readable receipts and benchmark tables: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
