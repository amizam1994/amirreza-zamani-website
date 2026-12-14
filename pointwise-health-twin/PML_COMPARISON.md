<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Comparing five point-wise privacy rules

The recipient tries to infer a permitted sleep or activity flag. The protected variable is one person's private care routine. An owner can bound the absolute change in every private event's probability or the largest relative increase in a private state's probability. The two promises can lead to different release decisions even for the same history.

## What we measure

For a starting prior $p$ and a posterior $q$ after the whole public history, the three prior-weighted $f$-divergences beyond TV are

| Measure | Value |
|---|---|
| Point-wise (strong) χ² | $C=\sum_i(q_i-p_i)^2/p_i$ |
| Squared Hellinger | $H^2=\frac12\sum_i(\sqrt{q_i}-\sqrt{p_i})^2$ |
| Point-wise KL in nats | $D=\sum_i q_i\log(q_i/p_i)$ |

Point-wise (strong) ℓ₁ is $\lVert q-p\rVert_1$, twice total variation $T=\max_A|q(A)-p(A)|$. PML is $\log K$ in nats, where $K=\max_i q_i/p_i$. It measures the worst multiplicative improvement in inference over arbitrary randomized functions of the secret. All five rules examine the same recipient-visible history.

## How the limits are matched

For absolute change, Cauchy–Schwarz gives $T\le \sqrt C/2$ and $T\le\sqrt{H^2(2-H^2)}$. Pinsker's inequality gives $T\le\sqrt{D/2}$. PML gives $T\le1-1/K$ because $\min(p_i,q_i)\ge q_i/K$. Use $d=0,0.01,\ldots,0.50$ as the 51 design settings. Their native caps are $d$ for TV, $4d^2$ for χ², $d^2/2$ for squared Hellinger, $2d^2$ for KL and $1/(1-d)$ for $K$. At $d=0.20$ the native values are 0.20, 0.16, 0.02, 0.08 and 1.25, respectively. These five thresholds each suffice for the same distribution-free ceiling on event changes.

The main comparison also lets each rule calibrate against the exact risk in each modeled scenario. Accept a tested policy only if its actual worst TV is at most 0.20. Pick the best Bayes accuracy, using the tighter native cap to break ties. The headline ℓ₁ policy directly enforces TV 0.20. Giving it the full grid produces the same four headline scores. Relative comparisons apply the same procedure with the observed $K\le1.25$. The relative grid also includes known sufficient native thresholds based on the smallest prior state mass $a$. These are $(K-1)a$ for TV, $(K-1)^2a/(1-a)$ for χ², $a(\sqrt K-1)^2/2$ for squared Hellinger, and $2[a(K-1)]^2$ for KL. Python rounds the Hellinger anchor down.

Every method uses the same planner, six fresh requests, one deterministic rephrasing and the same two prior hulls for each signal model. The utility score is the recipient's Bayes accuracy on fresh flags, including guesses after refusal. A public forecast available to all methods can choose its public announcements and optimal guesses separately. Privacy is checked over every reachable prefix and the continuous prior hull. Tuning uses the known synthetic models. The selected policies share a ceiling and can have different realized risks.

## Same absolute event limit

| Signal and recipient | PML | χ² | Squared Hellinger | KL | ℓ₁ (TV) |
|---|---:|---:|---:|---:|---:|
| Wearable, limited context | 63.33% | 64.18% | 64.18% | 64.18% | 64.66% |
| Wearable, schedule context | 65.35% | 64.89% | 64.84% | 64.90% | 65.56% |
| Overlapping, limited context | 64.39% | 67.45% | 66.74% | 66.74% | 68.11% |
| Overlapping, schedule context | 65.93% | 70.45% | 69.60% | 70.07% | 71.45% |

The point-wise (strong) ℓ₁ policy led all four scenarios. Its mean gain over PML was 2.69 percentage points. Squared Hellinger and KL each beat PML in three scenarios, with mean gains of 1.59 and 1.72 points. With wearable signals and schedule information, both trailed PML. In the last row PML chose the public forecast. Its best active rule reached 65.36%. The largest private-state lift under ℓ₁ at the absolute cap was 2.04 across the four settings. That lift is permitted by the stated absolute guarantee.

## Same relative limit

| Signal and recipient | PML | χ² | Squared Hellinger | KL | ℓ₁ (TV) |
|---|---:|---:|---:|---:|---:|
| Wearable, limited context | 57.29% | 57.13% | 57.13% | 57.13% | 57.13% |
| Wearable, schedule context | 62.92% | 62.92% | 62.92% | 62.92% | 62.92% |
| Overlapping, limited context | 58.52% | 58.52% | 58.52% | 58.52% | 58.52% |
| Overlapping, schedule context | 65.93% | 65.93% | 65.93% | 65.93% | 65.93% |

PML led in one setting. All five rules used the same public forecast in the three tied settings. The largest gain in that first row was about 0.16 percentage points.

## Two binary examples with exact optimal accuracies

Let $X$ be a binary secret and $Y$ a useful binary flag with $P(Y=1)=1/5$. The mechanism observes only $Y$ and the decoder guesses $Y$ from the release. Evaluate the original three privacy rules at their distribution-free caps $C\le0.16$, $T\le0.20$ and $K\le1.25$. In each example these suffice for the same absolute ceiling, while restricting the posterior in different ways.

| Example | $P(X=1)$ | $P(X=1\mid Y=0)$ | $P(X=1\mid Y=1)$ | PML | χ² | ℓ₁ |
|---|---:|---:|---:|---:|---:|---:|
| A rare state becomes more plausible | 1/100 | 1/400 | 1/25 | 80% | 100% | 100% |
| An answer rules against the state | 1/5 | 49/200 | 1/50 | 100% | 201/205 | 100% |

Let $\theta=P(Y=1\mid U=u)$. The private posterior is $q=P(X=1\mid Y=0)+[P(X=1\mid Y=1)-P(X=1\mid Y=0)]\theta$. The privacy constraint restricts $\theta$ to an interval. Its mean across releases is $1/5$. The Bayes success function $\max(\theta,1-\theta)$ is convex. The largest expected value is achieved by mixing the two interval endpoints with weights chosen to preserve the mean. This mixture is implementable by a randomizer that observes $Y$.

For the first example, the positive flag moves the private probability from 1% to 4% and has Pearson divergence $1/11$. The negative flag also respects the Pearson and TV caps. PML implies $q\le1/80$, so $\theta\le4/15<1/2$. Always guessing zero is optimal and gives 80%. In the second example, exact disclosure has maximum lift $49/40$ and TV 0.18. The Pearson cap implies $q\ge0.04$ and $\theta\le41/45$. Report positive on all positive flags and on $1/41$ of negative flags to attain $201/205\approx98.05\%$.

## Reproduce the results

Run python3 reproduce.py for the reference. The CSV and JSON files in examples/ give all 1,020 grid evaluations, the selected settings, exact rational utility and the audited TV and lift limits. In MATLAB or GNU Octave use addpath('matlab'); run_health_twin. See METHODS.md for the two-vertex calculation of the Hellinger and KL bounds. A missing TV interval in the raw grid means that the exact eligibility test sufficed for that row.

The funded experiment will preregister the twelve new cases, calibration grid and tie rules. Its primary test is whether the mean paired gain of point-wise (strong) ℓ₁ over PML is positive under the same audited event limit. An unsafe accepted prefix, invalid certificate or unsupported accepted export refutes the verification claim. The study also reports χ², squared Hellinger, KL and all results under the relative limit.

## IEEE references

- A. Zamani, T. J. Oechtering and M. Skoglund. A Design Framework for Strongly χ²-Private Data Disclosure. IEEE TIFS 16 (2021), 2312–2325. https://doi.org/10.1109/TIFS.2021.3053462
- A. Zamani, T. J. Oechtering and M. Skoglund. Data Disclosure With Non-Zero Leakage and Non-Invertible Leakage Matrix. IEEE TIFS 17 (2022), 165–179. https://doi.org/10.1109/TIFS.2021.3137755
- S. Saeidian, G. Cervia, T. J. Oechtering and M. Skoglund. Pointwise Maximal Leakage. IEEE TIT 69 (2023), 8054–8080. https://doi.org/10.1109/TIT.2023.3304378
