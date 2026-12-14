# SPDX-License-Identifier: MIT
"""Create an offline, script-free HTML view of the owner's checked example receipts."""
import html
from fractions import Fraction as F
from math import ceil, log, sqrt
from accounting import worst_lift
from twin import mode_label


def esc(v):
    return html.escape(str(v), quote=True)


def metric(v, places=4):
    return f"{float(F(v)):.{places}f}"


def receipt_html(model, r):
    state_rows = "".join(f"<tr><td>{esc(s)}</td><td>{100*float(p):.1f}%</td></tr>"
                       for s, p in zip(model.states, model.nominal))
    sections = []
    for row in r["steps"]:
        n = row["nominal"]
        # A verified positive reference prior and its posterior identify the
        # transcript likelihood up to scale. The worst lift is scale-invariant.
        weights = tuple(F(q) / pi for q, pi in zip(n["posterior"], model.nominal))
        factor = worst_lift(model.vertices, weights)
        factor_ceiling = ceil(1000 * factor) / 1000
        prior_table = "".join(f"<tr><td>{esc(s)}</td><td>{100*float(p):.1f}%</td>"
                            f"<td>{100*float(F(q)):.1f}%</td></tr>"
                            for s, p, q in zip(model.states, model.nominal, n["posterior"]))
        copy_note = " This rephrases the last shared flag. It uses no new observation." if row["request"] == "repeat" else ""
        proof = row["preflight"][-1]["outcomes"][row["outcome"]]
        tv_hi = ceil(100000 * F(row["tv_interval"][1])) / 1000
        trials = []
        for trial in row["preflight"]:
            worst = max(F(c["chi2"]) for c in trial["outcomes"].values())
            why = ("Exceeds cap on a possible next answer" if worst > model.budget else
                 "Would remove the safe fallback for a future answer" if trial["unsafe_tail"] else
                 "Allowed for all possible answers")
            trials.append(f"<tr><td>{esc(trial['mode'])}</td><td>{metric(worst)}</td><td>{why}</td></tr>")
        sections.append(f"""<details id="step-{row['index']}"><summary><span>{row['index']:02d} &nbsp; {esc(row['request'].title())}</span>
<span class="reading">{metric(row['chi2'])} χ²</span></summary><div class="box"><p class="answer">{esc(row['text'])}</p>
<p><b>{esc(mode_label(row['mode']))}</b>.{copy_note} Peak so far <b>{metric(row['peak_chi2'])}</b>.</p>
<p>Across all allowed starting beliefs, the probability of any care-routine event changes by at most <b>{tv_hi:.3f} percentage points</b> (rounded up for display).</p>
<p>Across those same starting beliefs, any one care routine can become at most <b>{factor_ceiling:.3f}× as likely</b> (rounded up). Worst pointwise maximal leakage is approximately {log(float(factor)):.4f} nats. The exact maximum factor is {esc(factor)}.</p>
<h3>What one modeled recipient could infer</h3><table><tr><th>Care routine</th><th>Starting belief</th><th>After these answers</th></tr>{prior_table}</table>
<p>For this reference prior, total variation is {metric(n['tv'])}, ℓ₁ is {metric(n['l1'])}, χ² is {metric(n['chi2'])},
KL is {n['kl_nats']:.4f} nats, squared Hellinger is {n['hellinger_squared']:.4f}, and pointwise maximal leakage is {n['pml_nats']:.4f} nats.</p>
<h3>Why this mode was selected</h3><table><tr><th>Candidate</th><th>Next worst χ²</th><th>Decision</th></tr>{''.join(trials)}</table>
<p>Witness to the current worst case: mix vertices {proof['left']} and {proof['right']} with weight {esc(proof['weight_right'])} on the latter.
The certificate in the companion JSON can be checked using exact arithmetic.</p></div></details>""")
    event_cap = min(100, ceil(5000 * sqrt(float(model.budget))) / 100)
    return f"""<!doctype html>
<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>My health twin sharing receipt</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f1f4f1;color:#192e2d;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:860px;margin:40px auto;padding:0 22px 40px}}header{{background:#123e3c;padding:32px;color:#f8fcfa;border-radius:14px}}
h1{{font:700 2.05rem/1.15 system-ui,sans-serif;margin:.2em 0}}h2{{margin:1.5em 0 .4em;font-size:1.25rem}}h3{{font-size:1.02rem}}
header p{{max-width:63ch;margin-bottom:0}}.pill{{font:600 .81rem system-ui,sans-serif;letter-spacing:.06em;text-transform:uppercase;color:#c4e3d8}}
.stat{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:14px 0}}.stat div,details{{background:white;border:1px solid #c7d4cf;border-radius:9px}}.stat div{{padding:13px 15px}}.stat strong{{display:block;font-size:1.45rem}}
details{{margin:.5em 0}}summary{{cursor:pointer;padding:13px 18px;font-weight:650}}summary .reading{{float:right;color:#07594c}}
.box{{padding:0 18px 15px}}.answer{{background:#e0f0e8;padding:10px 14px;border-left:3px solid #267c63}}table{{border-collapse:collapse;width:100%;font-size:.93rem}}
th,td{{text-align:left;padding:6px;border-bottom:1px solid #d8e0dd}}.small{{font-size:.89rem;color:#345650}}@media(max-width:550px){{main{{margin:16px auto}}header{{padding:20px}}.stat{{grid-template-columns:1fr}}}}
</style><main><header><div class="pill">Synthetic owner copy</div><h1>My health twin sharing receipt</h1>
<p>What could this recipient learn about my care routine from the answers I shared?</p></header>
<section class="stat"><div>Current worst χ²<strong>{metric(r['steps'][-1]['chi2'])}</strong></div>
<div>Highest so far<strong>{metric(r['steps'][-1]['peak_chi2'])}</strong></div><div>Owner’s cap<strong>{metric(model.budget,2)}</strong></div></section>
<p>Scenario <b>{esc(model.case.replace('_',' '))}</b> · Recipient <b>{esc(model.profile.replace('_',' '))}</b>. At a cap of {metric(model.budget,2)}, any modeled event about the care routine can change in probability by at most {event_cap:g} percentage points from this recipient’s starting belief.</p>
<h2>Shared answers</h2><p>Open a row to see the released indicator, the recipient’s modeled belief and why this answer format was allowed. A noisy indicator can differ from the underlying flag.</p>
{''.join(sections)}<h2>Starting beliefs and limits</h2>
<p>The cap covers all mixtures of the declared prior vertices. The table gives their average, used to illustrate an individual update.</p>
<table><tr><th>Protected state</th><th>Reference prior</th></tr>{state_rows}</table>
<p class="small">This receipt covers the model, recipient and registered sequence in the companion JSON. Unlogged disclosures, unmodeled side information and clinical risk are outside its scope. Keep the receipt local. Sharing it creates another disclosure.</p></main></html>"""


def main():
    import argparse
    from pathlib import Path

    from twin import DEFAULT_MODEL, load_model
    from verify import checked_json, verify_receipt

    parser = argparse.ArgumentParser(description="Verify a local JSON receipt and render its private owner view.")
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--case", required=True, help="Independently expected public request scenario")
    parser.add_argument("--profile", required=True, help="Independently expected recipient profile")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, help="New HTML file, default beside the JSON receipt")
    args = parser.parse_args()
    destination = args.out or args.receipt.with_suffix(".html")

    try:
        model = load_model(args.model, args.case, args.profile)
        receipt = checked_json(args.receipt)
        verify_receipt(model, receipt)
        report = receipt_html(model, receipt)
        with destination.open("x", encoding="utf-8") as stream:
            stream.write(report)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        parser.exit(1, f"Could not render this receipt: {error}\n")
    print(f"Verified. Open {destination} locally.")


if __name__ == "__main__":
    main()
