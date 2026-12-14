<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Pointwise leakage for an entire sharing history

## What a receipt certifies

Let $X$ be one person's fixed, sensitive care routine in a finite alphabet. A recipient's side information $Z=z$ determines a set of possible starting beliefs $\mathcal P_z=\mathrm{conv}\{v_1,\ldots,v_M\}$. Each vertex has full support. The subject specifies the set before release. A policy selects a request or response channel from publicly known context. Its selection, the reported symbol, refusals, and the template used to render the symbol must all have the likelihood specified by the model. The released text is a deterministic function of the mode, public request and symbol. A fresh independent random coin garbles each new binary flag.

Write $h_t$ for the **whole recipient-visible prefix** and $w_i=P(h_t\mid X=i,z)$ for its likelihood. Conditional probabilities at the next step may depend on the observed history. For each possible reported symbol $u$, multiply $w_i$ by $P(u\mid X=i,h_t,z,a_t)$ and normalize by any common positive factor. The model fixes $z$ or assumes that its effect on these probabilities is absorbed into the chosen channel. A prior change alone is insufficient when side information changes the channel. A privately chosen request, mode, timestamp or refusal can carry information and needs its own likelihood. In the pilot, queries are registered and modes are deterministic functions of public information.

For starting prior $p$ the posterior is $q_i=p_iw_i/m$, where $m=p\cdot w>0$. For convex $f$ with $f(1)=0$, define

$$L_f(p,h_t)=D_f(q\Vert p)=\sum_i p_i f(w_i/m).$$

Averaging $L_f$ over model-generated transcripts for a fixed $p$ gives the corresponding joint-versus-product $f$-information. One unusually informative answer can have low probability in this average. Our cap applies to every feasible prefix and every prior in the declared set. It is relative to the recipient's initial knowledge. A physical lifetime is represented by successive prefixes for the same protected attribute and recipient; each new observation must extend the same history. The proof below holds at every finite prefix. Only short registered schedules have been tested.

The receipt shows point-wise (strong) ℓ₁ and χ², KL in nats and squared Hellinger at a reference prior. TV equals half of ℓ₁. Pointwise maximal leakage (PML) is $\log\max_i q_i/p_i$. The interactive receipt also verifies worst-case χ² and TV and shows the maximum PML over the prior set. The benchmark implements release rules for all five quantities across the entire prior set. Its decisions use exact rational comparisons and conservative bounds for square roots and logarithms.

## Why two vertices suffice

Fix a positive attainable normalizer $m$. Write the prior as $p=\sum_j a_jv_j$. On the slice $\sum_j a_j(v_j\cdot w)=m$, the objective $\sum_i p_i f(w_i/m)$ is linear in $a$. The nonnegative weights satisfy two equalities, including $\sum_j a_j=1$. There is an optimal extreme point supported on at most two vertices. For continuous finite generators this gives the global maximum by searching one-dimensional segments between prior vertices. If all means coincide there is an optimal single vertex. The statement also applies to finite-valued boundary extensions such as $0\log 0=0$. The pilot's fresh channels have positive likelihoods. This reduction concerns uncertainty in the initial prior under a fixed likelihood model.

## An exact Pearson certificate

Set $m=p\cdot w$ and $s=p\cdot w^2$, with a componentwise square. Then $L_{\chi^2}=s/m^2-1$. The attainable moment pairs are the convex hull of the $M$ vertex pairs. On the segment $m(t)=m_0+t\Delta m$, $s(t)=s_0+t\Delta s$, a maximum occurs at an endpoint or a stationary point inside $[0,1]$. When $\Delta m\Delta s\ne0$ the candidate is

$$t_*=(\Delta s\,m_0-2\Delta m\,s_0)/(\Delta m\,\Delta s).$$

Degenerate segments need only endpoints. Enumerating the pairs costs $O(Mk+M^2)$ rational operations for $k$ secret states, excluding arithmetic bit length. At most two indices and a rational weight specify the maximizing prior $p_*$.

The verifier independently replays the unscaled likelihoods and checks the claimed value by evaluating Pearson divergence directly at the witness. Put $m_*=p_*\cdot w$, $s_*=p_*\cdot w^2$ and $c=s_*/m_*^2$. It checks at **every** vertex $(m_j,s_j)$ that

$$s_j\le 2c\,m_*m_j-cm_*^2.$$

The inequality extends to every mixture by linearity. Since $2m_*m-m_*^2\le m^2$, every prior satisfies $s/m^2\le c$. The witness achieves equality. At an optimum the directional derivative toward every vertex is nonpositive, which yields precisely the displayed inequality. A valid certificate thus proves both a lower and upper bound using $O(Mk)$ rational operations. It also detects a falsely small bound attained at a real but suboptimal prior.

For example, take two states with likelihoods proportional to $(1,4)$ and second-state prior mass in $[1/20,1/2]$. The worst Pearson divergence is $9/16$, attained at prior mass $1/5$. A check limited to the two endpoints misses that value.

## A certified total variation interval

For any feasible prior, $\mathrm{TV}(q,p)=\sum_i p_i|w_i-m|/(2m)$. On each two-vertex segment, cut the mixing interval wherever $m(t)=w_i$. Between these cuts, $\sum_i p_i(t)|w_i-m(t)|-2b m(t)$ is quadratic. Endpoints and an interior maximum, when present, decide if the TV budget $b$ holds. Bisection encloses the global maximum to width at most $2^{-20}$. For the binary example above, maximum TV is $1/3$ at prior mass $1/3$. The largest χ² and largest TV can occur at different priors.

For the small demo alphabets the independent verifier checks the reported bracket by enumerating events $A$ and applying $\mathrm{TV}(q,p)=\max_A(q(A)-p(A))$. Along each prior segment the test $q(A)-p(A)>b$, after multiplication by $m$, is a quadratic inequality. This oracle uses no sign-partition or optimization code from the TV producer. At the exact zero lower endpoint nonnegativity suffices. Runtime grows exponentially with the number of secret states for this independent event oracle.

## Hellinger and KL over the whole prior set

For $m=p\cdot w$ and $q_i=p_iw_i/m$, the squared Hellinger distance with factor $1/2$ is
$H^2(q,p)=1-(p\cdot\sqrt w)/\sqrt m$. At fixed $m$, minimizing the affinity $1-H^2$ is a linear problem on the prior mixture weights. Two vertices suffice. On a segment write $s=p\cdot\sqrt w$. The affinity has derivative proportional to $2s'm-sm'$, which is affine in the segment parameter. The Python guard bounds each $\sqrt{w_i}$ from below by a dyadic rational. It minimizes $s^2/m$ using the lower moment and checks whether the result is at least $(1-b)^2$ for the squared-distance cap $b$.

The same reduction applies to the KL divergence $D(q\Vert p)=s/m-\log m$ with $s=p\cdot(w\log w)$ and the convention $0\log 0=0$. Given a fixed $m$, maximizing $s$ is linear in the prior mixture. The derivative numerator of $s/m-\log m$ on any segment simplifies to $s'm-sm'-m'm$. It is affine, so the endpoints and its stationary point suffice. For a conservative upper bound, the Python guard rounds each $w_i\log w_i$ upward using a logarithm interval, maximizes the resulting envelope on the segments, and rounds the subtracted logarithm downward at each candidate.

The MATLAB benchmark uses the same mathematical extrema in double precision. The Python benchmark audits the operational TV and lift limits on accepted histories independently of either native guard. The two versions use identical noise choices and public forecasts.

## Repeated releases and utility

For each allowed mode the guard evaluates **all** possible next outputs before reading today's flag. It tries fidelities $1,7/8,3/4,5/8,9/16$, then withholding. The last option has one public symbol and is selected from public history. A previously exported flag can be rendered in a registered second phrasing through a deterministic copy. Its conditional likelihood is one under all states. The current leakage can fall when new evidence points the other way; the running maximum records the largest disclosure already experienced. Neither a fall nor a copy erases what a recipient has seen. We never add ordinary per-round f-divergences to claim a pathwise bound.

The greedy rule selects the most faithful admissible next channel. The reserve rule first identifies the highest fixed fidelity whose entire scheduled tree satisfies the cap. For each candidate it tests whether that fixed fallback could safely complete the remaining schedule after **every** possible next output. A rejected look-ahead can carry an actual unsafe continuation and a witness prior. If the current history admits that fallback, the fixed mode itself remains an available choice. Induction therefore maintains a feasible fallback and never selects a lower-fidelity fresh channel than the single fixed reference. This statement concerns the registered horizon. The stronger comparator may select different fixed fidelities for sleep and activity; the induction does not establish superiority against that comparator.

The policy verifier checks continuation feasibility by an independent polynomial threshold test. For every two-vertex segment it maximizes $s-(1+B)m^2$ and compares with zero. It replays any counterexample suffix, checks its terminal witness and validates the fallback for all successors of an accepted mode. This exhaustive finite-horizon oracle is exponential in the number of fresh queries. The short-schedule pilot is a reference implementation for evaluating faster, conservative extensions.

## Scope of verification

A correct receipt establishes a bound on the supplied, modeled transcript for the declared recipient class. Each event about $X$ changes in probability by at most $\mathrm{TV}\le\sqrt{\chi^2}/2$. This is an absolute shift in belief, and does not bound the fold increase for a rare state independently of its prior. The verifier assumes an authentic model and an independently known public schedule. Matching the model hash identifies bytes and does not establish who issued them. Modeled completeness is enforced for that schedule. Access outside the instrumented path, secret-dependent timing, unregistered free text, recipients who pool outputs and unstated side information require an expanded model. A real receipt could itself disclose private details and should stay with its owner.

## Absolute changes and multiplicative gains

The owner view derives the whole-transcript likelihood up to scale from its independently verified reference posterior. The maximum lift across priors is the largest likelihood component divided by the smallest vertex mean likelihood. Its logarithm is the worst PML. The paired benchmark checks this formula by direct posterior evaluation at each vertex. PML_COMPARISON.md gives the calibration proof, reciprocal threat model, utility trade-offs and exact one-shot comparisons.

## Research foundations

Earlier inference-privacy work compared average leakage with adverse observations, and knowledge-based query policies tested a recipient’s beliefs before answering. The grant question is whether an exact certificate over a declared set of priors can guide sequential choices and improve the measured utility of one person’s health-twin exports. The pilot gives a finite example, and the prospective test in EXPERIMENT.md specifies what would falsify the claim.

- F. du Pin Calmon and N. Fawaz. Privacy against statistical inference (2012). Models average and maximum information leakage through adversarial inference cost. https://arxiv.org/abs/1210.2123
- D. Rebollo-Monedero, J. Parra-Arnau, C. Diaz and J. Forné. On the measurement of privacy as an attacker’s estimation error. Discusses per-observation posterior change, total variation and t-closeness. https://arxiv.org/abs/1111.3567

- A. Zamani, T. J. Oechtering and M. Skoglund. A Design Framework for Strongly χ²-Private Data Disclosure. IEEE TIFS 16 (2021), 2312–2325. Point-wise (strong) Pearson privacy and its relationship to averaged χ²-information. https://doi.org/10.1109/TIFS.2021.3053462
- A. Zamani, T. J. Oechtering and M. Skoglund. Data disclosure with non-zero leakage and non-invertible leakage matrix. IEEE TIFS 17 (2022), 165–179. Per-output ℓ₁ constraints, including singular observation maps. https://doi.org/10.1109/TIFS.2021.3137755
- A. Zamani, T. J. Oechtering and M. Skoglund. On the Privacy-Utility Trade-Off With and Without Direct Access to the Private Data. IEEE Transactions on Information Theory 70 (2024), 2177–2200. https://doi.org/10.1109/TIT.2023.3326070
- A. Zamani, P. Sadeghi and M. Skoglund. An information geometric approach to local information privacy with applications to max-lift and local differential privacy. IEEE ITW (2025). https://doi.org/10.1109/ITW62417.2025.11240250
- A. Zamani, P. Sadeghi and M. Skoglund. Privacy-utility trade-offs under multi-level point-wise leakage constraints (2026). https://arxiv.org/abs/2601.04815
- A. Zamani, S. Daei, P. Sadeghi and M. Skoglund. Sparse point-wise privacy leakage (2026). https://arxiv.org/abs/2601.07523
- S. Saeidian, G. Cervia, T. J. Oechtering and M. Skoglund. Pointwise maximal leakage. IEEE TIT 69 (2023), 8054–8080. Provides the operational max-lift comparison. https://doi.org/10.1109/TIT.2023.3304378
- M. A. Zarrabian, N. Ding and P. Sadeghi. On the lift, related privacy measures, and applications to privacy–utility trade-offs. Entropy 25 (2023), 679. https://doi.org/10.3390/e25040679
- R. Eilat, K. Eliaz and X. Mu. Bayesian privacy. Theoretical Economics 16 (2021), 1557–1603. Relates ex ante and ex post belief change to mechanism design. https://doi.org/10.3982/TE4390
- P. Mardziel and colleagues. Dynamic enforcement of knowledge-based security policies. Earlier belief tracking and decisions before a query is answered. https://research.ibm.com/publications/dynamic-enforcement-of-knowledge-based-security-policies
- B. Jiang, M. Li and R. Tandon. Local information privacy with bounded prior. IEEE ICC (2019). Prior uncertainty in a different privacy criterion. https://doi.org/10.1109/ICC.2019.8761176
