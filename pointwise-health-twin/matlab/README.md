<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# MATLAB and GNU Octave

The files here reproduce the synthetic experiments independently of Python. They load the same `fixtures/pilot.json`, enumerate the same finite release trees and apply the same five disclosure rules and forecast baselines. Use base MATLAB with its normal JVM or GNU Octave 9.4.0. No add-on packages or toolboxes are needed.

## Reproduce the results

Start MATLAB in the directory containing the top-level README, then run:

```matlab
addpath('matlab');
run_health_twin
```

In GNU Octave the same two lines work interactively. To run from a system terminal:

```sh
octave --quiet --eval "addpath('matlab'); run_health_twin"
```

The output directory defaults to `out_matlab/`. Pass a different path to `run_health_twin('my_results')`.

| Output | Contents |
|---|---|
| `matlab_grid.csv` | All 1,020 runs on the 51-setting calibration grid |
| `matlab_comparison.csv` | Twenty scores for each of the two audited privacy targets, including the public forecast option |
| `matlab_pilot.csv` | Separate Pearson pilot with the reserve, greedy, fixed, additive, public forecast and unrestricted policies |
| `matlab_binary_optima.csv` | Optimal Bayes accuracy for the two binary examples |

PML caps are stored as posterior-to-prior lift factors, `exp(PML)`. TV caps are half the corresponding point-wise (strong) ℓ₁ limits. Hellinger caps use squared distance and KL caps use nats. The `correct_supplied` score gives withheld flags zero credit. The `bayes_accuracy` score allows the optimal guess after any outcome. Repetitions are excluded from both scores.

## Audit a receipt

From the top-level directory, run:

```matlab
addpath('matlab');
verify_twin_receipt('examples/wearable_limited_context.json', 'wearable', 'limited_context')
```

The audit matches the model hash and recipient profile, checks the registered text and every possible outgoing branch of each chosen response, then recomputes the observed history's posterior, Pearson leakage, lift and TV. It checks the stored Pearson values and TV interval against the recalculation. The verifier uses the built-in hash in GNU Octave and the standard JVM digest in MATLAB.

The MATLAB code evaluates maxima analytically over the full prior hull, using double precision with a small comparison tolerance. The Python verifier provides the exact rational certificate and checks the planner's evidence for each rejected candidate and continuation. Run `python3 reproduce.py` from the root for the exact reference snapshots and the interactive Python demo instructions in the main README.
