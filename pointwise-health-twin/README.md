<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Point-wise Privacy Receipts for Health Twin Sharing

A local prototype for one person who shares sleep and activity summaries. It checks how far a recipient's beliefs about a private care routine can move after each answer, including earlier answers the recipient still knows. The owner can inspect each decision, replay the calculations and choose a response policy. All bundled examples are synthetic.

[Read the research proposal](reports/Health_Twin_Proposal.pdf) · [Open the live demonstration](https://amizam1994.github.io/amirreza-zamani-website/health-twin.html) · [Download the project ZIP](https://amizam1994.github.io/amirreza-zamani-website/pointwise-health-twin/Health_Twin_Release.zip)

Extract the ZIP into a new folder. Run all commands from that folder, where `reproduce.py` is located. If you cloned the website repository, first run `cd pointwise-health-twin`.

## Pilot comparison

[Read the comparison paper](reports/Pointwise_Privacy_Comparison_New.pdf) · [Download the 40 scores](reports/comparison.csv) · [Inspect the synthetic demo](health-twin.html)

Download the HTML file and open it locally to explore the receipt. The proposal and comparison paper are available under [CC BY 4.0](LICENSES/CC-BY-4.0.txt).

The researcher predicts a sleep or activity flag. The private attribute is the person's care routine. Under a limit of 20 percentage points on changes in event probabilities, mean accuracy across four synthetic settings was as follows.

| Rule | Mean accuracy | Difference from calibrated PML |
|---|---:|---:|
| Point-wise (strong) ℓ₁ | 67.44% | +2.69 points |
| Point-wise (strong) χ² | 66.74% | +1.99 points |
| KL divergence | 66.47% | +1.72 points |
| Squared Hellinger | 66.34% | +1.59 points |
| Pointwise maximal leakage (PML) | 64.75% | Baseline |

When each private state could become at most 1.25 times as likely as at the outset, PML won once and tied three times. The findings depend on the privacy limit and the specified signal and recipient models.

## Inspect a synthetic receipt

Download and extract the repository, then open [the example receipt](examples/wearable_limited_context.html) locally in your browser. The GitHub file viewer displays the HTML source. Expand steps 2, 3 and 4. In this example a repeated sleep answer leaves one recipient’s estimated probability of evening care unchanged at 33.8%. A new activity flag raises it to 41.3%. These values illustrate a single modeled recipient. The privacy bound covers the full set of starting beliefs in the model.

For the comparison in the application, see [the five-rule experiment](PML_COMPARISON.md) and [the numerical results](examples/pml_comparison.csv). The 1,020 rows marked `grid` are calibration trials. To recover the 40 accuracy scores, filter the comparison column to `grid_best_absolute_bayes_accuracy` and `grid_best_relative_bayes_accuracy`. Convert each fraction in `score_with_public_forecast` to a percentage. These scores include the recipient’s best guess after a refusal. For the absolute ℓ₁ rule, the fixed TV limit of 0.20 gives the same scores as the grid search. The separate Pearson pilot below measures correct supplied answers.

## Run the full demo

Use **CPython 3.12.16**, the pinned reference interpreter. All imports are from Python's standard library or this repository. From the project folder run:

```sh
python3 reproduce.py
```

The command runs the regression tests, enumerates the pilot, independently verifies four example receipts, and compares rebuilt files with the bundled release checksums. Open **out/wearable_limited_context.html** in a browser to inspect a receipt. The same receipt is already viewable in **examples/wearable_limited_context.html**. Expand an answer to see starting and updated beliefs, a bound on event-probability change, and the answer formats the preflight considered. No network calls, API keys or package downloads are required once Python is installed.

To independently check an existing receipt against the pinned model and expected scenario:

```sh
python3 verify.py examples/wearable_limited_context.json --case wearable --profile limited_context
```

To try the seven-step session locally, from scratch, with invented yes/no flags:

```sh
python3 owner.py --case wearable --profile limited_context --policy reserve --out my-demo-receipt.json
python3 viewer.py my-demo-receipt.json --case wearable --profile limited_context
```

The last command verifies the JSON and writes my-demo-receipt.html. It refuses to overwrite an existing file. The response mode is chosen before reading a flag. The export labels randomized, exact, copied and withheld indicators. The interactive demo uses fresh system randomness. The reproducibility command enumerates possible observations and deterministically selects an illustrative path; it never depends on a random seed. Only the labelled export and its public context are intended for a recipient. Keep the full owner receipt private. An example cannot be appended to a different recipient's log without recalculating the likelihood for the combined view.

## What the results mean

Across two synthetic signal models and two recipient classes, the policy that reserves a safe fallback answered 63.69–67.13% of scheduled new flags correctly. The best safe policy with a fixed fidelity for each signal reached 56.25–59.38%. Improvements against the fixed-by-signal rule ranged from 6.02 to 7.76 percentage points. Against the strongest of four safe alternatives, including an optimal forecast that never reads a private flag, the gains ranged from 1.21 to 6.56 points. Three of the four development pairs cleared five points. Zero of 520 reachable reserve-policy prefixes exceeded the robust χ² cap of 0.16. These are exact finite-model comparisons displayed after rounding.

The strongest protection claim concerns a stated model and a convex set of recipient priors. At χ² ≤ 0.16, every modeled event about the protected attribute changes in probability by at most 20 percentage points. The per-receipt robust TV interval is usually tighter. Each display also gives the worst pointwise maximal leakage (PML) across all declared priors, together with ℓ₁, χ², KL, squared Hellinger and PML at one reference prior.

## MATLAB and GNU Octave

The independently implemented numerical reproduction uses the same fixture and release planner. In MATLAB or GNU Octave, start in the project folder and run:

```matlab
addpath('matlab');
run_health_twin
```

The command reruns both experiments, the binary examples and the audit of all four bundled receipts. It writes its tables to `out_matlab/`. See [the MATLAB instructions](matlab/README.md) for the standalone receipt audit and output columns. The MATLAB code runs in GNU Octave without a commercial licence. Use the Python command for the exact rational reference and its standalone verifier.

## Direct comparison with pointwise maximal leakage

The matched comparison measures how well the recipient can infer the permitted flag, including after a refusal. The five rules share the same planner, noise menu and public forecast. With a 20-percentage-point ceiling on the probability change of every private event, point-wise (strong) ℓ₁, implemented as direct TV at 0.20, beat calibrated PML by 0.21–5.52 points in the four synthetic settings. The mean gain was 2.69 points. Point-wise (strong) χ², squared Hellinger and KL each beat PML in three settings. The average gains for χ², squared Hellinger and KL were 1.99, 1.59 and 1.72 percentage points, respectively. Under a 1.25-fold relative ceiling PML led in one setting, and all five tied in three. This benchmark uses exact finite transcript trees and a 51-setting grid per rule and scenario. The earlier Pearson pilot scores only correctly supplied flags.

Read **PML_COMPARISON.md** for both privacy limits and two binary examples with exact optimal accuracies. The reproduction command writes **out/pml_comparison.csv** and **out/pml_comparison.json**. All five rules run in the benchmark. The interactive receipt uses the Pearson guard, with checks of TV and PML over the prior set.

## Files

| File | Purpose |
|---|---|
| fixtures/pilot.json | Synthetic conditional signal probabilities, recipient priors, registered text, public schedules and cap |
| accounting.py and variation.py | Exact Pearson maximization and certified TV enclosure over all mixtures of the prior vertices |
| audit.py, planning.py and twin.py | Fresh releases, refusal, deterministic rephrasing and planning for a known schedule |
| verify.py | Independent proof, transcript, TV and continuation checks without importing the optimizer or release policy |
| owner.py and viewer.py | Local interactive session and script-free owner view |
| comparison.py and PML_COMPARISON.md | Matched comparison of the five rules, both privacy targets and both utility scores |
| smooth_risk.py | Conservative Hellinger and KL bounds over the prior hull |
| benchmark.py and reproduce.py | Exhaustive benchmark, comparators and one-command reproduction |
| examples/ | Release results, receipts, human-readable views and SHA-256 hashes |
| matlab/ | Independent MATLAB and GNU Octave reproduction and numeric receipt audit |
| METHODS.md | Definitions, derivations, trust assumptions and relevant research |
| EXPERIMENT.md | Pilot outcomes, scoring rules and proposed held-out evaluation |

The prototype supports two registered signals and their registered rephrasings. Its guarantee assumes the declared conditional signal laws, prior class, fixed protected attribute and complete registered history. Novel raw prose, unrelated side information and other channels of disclosure require a new model. A matching hash identifies the fixture and does not authenticate a real device.

## Licensing and provenance

The Python and MATLAB source files use the MIT licence. Documentation uses CC BY 4.0. The synthetic fixtures, example receipts and benchmark data use CC0 1.0. Each file carries an SPDX marker and the full licence texts are in LICENSES/. See METHODS.md for the research the implementation builds on. Attribute the research program to Amirreza Zamani.
