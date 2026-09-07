# BasinLoc: current-project scientific and engineering review

Reviewed 7 September 2026. Scope: the current working tree at Git HEAD `0494b53`, including its uncommitted changes. This is an audit, not a claim of formal verification or a guarantee of publication. Production source, existing experiments, manuscripts and previous results were not edited. New review files are isolated in this directory.

## Executive assessment

The Mode-1 likelihood and derivative core are substantially sound. The experimental design has useful pairing, meaningful baselines, and genuine evidence about rare initialization failures. However, the current manuscripts overstate that evidence, several experiment/reporting bugs remain, and the saved paper PDF is not the localization manuscript. I would not submit or present the current paper as validated yet.

The most promising contribution is **a carefully qualified empirical study of when cheap objective screening is sufficient, when rare initialization failures dominate the tail, and how statistical error differs from optimization error**. The present evidence does not establish a sampling-invariance theorem or universal superiority of LHS/K-means.

## 1. What I inspected and ran

- Inspected all ten Python files in `src`, all eight experiment scripts, test coverage and the full test run, the documentation, both localization LaTeX manuscripts, the stored numerical outputs, and the principal paper figures. Inspected the saved PDF's first page to establish its identity; I did not recompile or certify the layout of a new localization PDF.
- Compared the Hu known-variance equations with the supplied paper text, the Chu model/threshold/metric with its supplied text, and the BCS update formulas with the author's public MATLAB source. Did not execute the authors' MATLAB localization pipeline or independently reproduce every figure of either paper.
- Ran the current suite: **74 passed in 5.07 seconds**, using real CyIpopt.
- Independently checked gradients and Hessians at **200 random points**: 100 squared-loss and 100 Huber-loss cases, away from nondifferentiable transition points.
- Recomputed RMSE for every summary group in both 60,000-row large runs and the quick run. No RMSE-summary discrepancies beyond published rounding; no duplicate scene/noise/method keys.
- Computed paired scene-bootstrap intervals with **4,000 resamples** for selected method contrasts at every noise level. These are exploratory percentile intervals, not multiplicity-adjusted confirmatory inference.
- Regenerated all **1,000 Hu scenes at six noise levels**, checking both raw and ROI-projected estimates.
- Replayed the eight largest stored noiseless LHS Top-3 errors, and separately a boundary-rejection case.
- Ran **300 fresh noise realizations at four positive noise levels for each of two fixed geometries**: 2,400 datasets and 7,200 IPOPT starts. No truth-based initialization was used.
- Re-ran the 20,000-vector ideal sparse-threshold diagnostic, the 20-scene BCS diagnostic, and eight additional paired multi-source scenes with one versus three SDU iterations.
- Checked Fenton-Wilkinson first and second moments independently: maximum relative discrepancies approximately `4.4e-16` and `1.3e-15` in the checked example.
- Ran the original Mode-1 quick CLI successfully and the strict multi-source quick CLI successfully as a program. The latter produced **141 method rows, zero valid localizations**, while every pairing invariant passed. That distinction between a functioning program and a functioning estimator matters. A final repeat of the suite again passed all 74 tests.

The working environment is Python 3.13.14, NumPy 2.5.1, SciPy 1.18.0, CyIpopt 1.7.0 and Pytest 9.1.1. It lacks Matplotlib. Audit JSON contains source SHA-256 hashes and hashes of the large raw-result files. Scripts and numerical details: [review checks](E:/basinloc/audits/2026-09-07/review_checks.py), [review results](E:/basinloc/audits/2026-09-07/review_checks.json), [fixed-geometry check](E:/basinloc/audits/2026-09-07/fixed_geometry_check.py), [fixed-geometry results](E:/basinloc/audits/2026-09-07/fixed_geometry_check.json). The first JSON intentionally retains Python JSON's nonfinite diagnostic values; it is not a strict interchange-JSON contract.

## 2. What the project actually estimates now

| Item | Mode 1 | Current Mode 2 |
|---|---|---|
| Problem | One source from separate anchor RSS measurements | Several simultaneous sources from aggregate linear received power |
| Unknowns | Position `(x,y)` only | `K` positions, `K` powers, one shadow standard deviation: `3K+1` variables |
| Known quantities | Anchors, P0, beta, sigma, reference distance | Sensors, K, path-loss exponent, ROI; grid and numerical choices |
| Objective | Gaussian RSS weighted SSE; optional Huber loss | Fenton-Wilkinson approximate negative log-likelihood |
| Final optimizer | IPOPT, exact analytical 2x2 Hessian | SLSQP, numerical derivatives |
| Constraints | Optional position box; on in the large/presentation runs | Position ROI, plus by default power `[2000,4000]` mW and sigma `[2,12]` dB boxes |
| Other modes | Historical range/common-bias utilities remain, but are not active solvers | Not the old unknown-P0/beta Mode 2 |

Mode 1 has zero general nonlinear constraints (`m=0` in the IPOPT problem). The box is supplied as variable bounds. **P0 and beta are fixed constants, not estimated variables and not inequality constraints.** That is mathematically legitimate only under a known/calibrated-channel assumption; it does not account for calibration uncertainty.

For Mode 1, with `gamma = 10 beta / ln(10)`, residual `r_i = z_i-h_i`, and measurement Jacobian J:

`f = sum(r_i^2)/sigma^2`

`gradient = -2 J.T r / sigma^2`

`Hessian = 2 [J.T J - sum_i r_i Hessian(h_i)] / sigma^2`.

The residual-curvature sign, factors and coordinate-scaling chain rule are correct. The objective is twice the Gaussian negative log-likelihood up to constants, which has the same minimizer. At zero noise it switches to raw SSE; that is a deterministic recovery test, not a regular Gaussian-likelihood experiment. Huber is a robust M-estimator and is not twice differentiable at its knots; derivative tests away from knots do not establish smoothness there.

The largest independent gradient relative error was `1.44e-8`; largest Hessian relative error was `2.92e-9`. This is strong evidence for the checked mathematical core, not proof that every initialization reaches a global solution.

The geography is synthetic. Tehran provides a reference latitude/longitude, not real anchors, buildings, propagation calibration or topographic data. Coordinates use an equirectangular approximation, not a full surveyed ENU transformation. There is no active motion/trajectory model, LoRa/BLE dataset loader, calibrated-uncertainty MAP estimator or two-component RSS mixture likelihood in this branch. Do not imply those earlier requested features or real-world validations are present.

## 3. Findings requiring correction before a paper run

### P1: Boundary-tolerance mismatch creates avoidable rejected solves

[Solver options](E:/basinloc/src/solver.py:365) leave IPOPT's bound relaxation at its default, while [the wrapper](E:/basinloc/src/solver.py:396) rejects excursions larger than `1e-5` metres. A `1e-8` relaxation in coordinates scaled by 2,500 m permits roughly `2.5e-5` m excursions. These policies disagree. IPOPT documents both bound relaxation and optional final projection. [Official IPOPT options](https://coin-or.github.io/Ipopt/OPTIONS.html#OPT_bound_relax_factor).

Reproduction: high-budget scene 258, sigma 2 dB, LHS geometry policy. All three starts return IPOPT status 0 and essentially the same objective `1.37582241015`; the wrapper marks all three unsuccessful because their violations are `2.043e-5`, `1.341e-5`, and `2.043e-5` m. The returned positions are already projected into the ROI.

This is not evidence of an incorrect Hessian. It is an interface/tolerance inconsistency. Align the original-bound policy with the wrapper and verify feasibility and stationarity consistently. An explicit no-relaxation policy is one option to test. Do not silently loosen arbitrary tolerances or simply reinterpret every failure as success.

### P1: Failure handling and best-known-hit accounting contradict each other

In [large-scale `_solve_candidates`](E:/basinloc/experiments/large_scale_sampling_study.py:94), if every solve is rejected, every ranking key becomes infinity and `min` returns the first result, irrespective of its actual objective. The summary still includes its finite localization error; [hit accounting](E:/basinloc/experiments/large_scale_sampling_study.py:298) does not require convergence.

There are **7 unsuccessful method rows in the N=50 run and 21 in N=10**, all carrying IPOPT status 0 and boundary hits. Three rows across the two runs have both `converged=False` and `hit_best_known=True`. Failure rate is not in the large summary table.

Define a deterministic fallback if one is wanted, distinguish optimizer termination from wrapper acceptance, gate successful-hit statistics on the declared policy, and report both unconditional deployed-policy error and successful-run-conditional error. Older experiment summaries instead exclude nonfinite failed errors, so the three harnesses currently measure different things.

### P1: Zero-noise FIM handling changes the geometry policy

[Zero-noise FIM](E:/basinloc/src/crlb.py:360) multiplies a matrix by infinity, producing NaNs where its entries are zero. [The geometry start policy](E:/basinloc/experiments/large_scale_sampling_study.py:108) then falls back to the east-west axis. Therefore its sigma=0 result is **not an experiment with weakest-FIM-eigenvector starts**.

The eigenvectors of `J.T J / sigma^2` do not depend on positive scalar sigma. Use finite, unweighted `J.T J` for the direction, including the noiseless experiment. The [zero-noise CRLB shortcut](E:/basinloc/src/crlb.py:423) also returns zero covariance and condition number 1 without checking geometry or beta; even a degenerate beta=0 example gets a perfect bound. A zero-noise limiting value is meaningful only after appropriate model/rank qualification. The reported `0/0 = 1` efficiency convention is undefined mathematically and should be NA.

### P1: Multi-source aggregation does not implement the paper's RRMSE

[The validation summary](E:/basinloc/experiments/multisource_paper_validation.py:198) averages per-scene RRMSE. Chu Eq. (28) puts the mean over scenes and sources **inside** the square root. Given per-scene values q, the paper quantity is `sqrt(mean(q**2))`, not `mean(q)`. The same issue affects SDU diagnostic summaries. For values 0.1 and 0.9, these are approximately 0.6403 and 0.5, respectively. This systematically changes the comparison to the paper. [Chu paper, Eq. (28)](https://arxiv.org/html/2110.10435v1).

Keep mean scene error if useful, but label it differently and add the correct ensemble RRMSE. The current stored multi-source evidence is mainly diagnostic documentation, not a complete numerical paper reproduction.

### P1: An invalid multi-source likelihood can be declared converged

[Invalid F-W evaluations](E:/basinloc/src/multisource.py:1022) return the finite sentinel `1e100`; [the SLSQP wrapper](E:/basinloc/src/multisource.py:1102) accepts any finite result when the optimizer reports success. In a reproduced `positive_only` case initialized at sigma=1000 dB, it returns `converged=True, objective=1e100`. This is an invalid penalty plateau, not a fitted likelihood. This example is an edge-case diagnostic, not evidence that this happened in the existing default generation-box results.

Validate the final physical parameter vector and actual likelihood terms, and reject penalty-domain solutions independently of the optimizer's success flag. The SDU diagnostic also writes `status='ok'` without recording ML convergence, and the paper-validation `valid_run` only means sparse initialization did not fail.

### P2: K-means-centroid runtime omits the clustering cost

[Centroid timing](E:/basinloc/experiments/large_scale_sampling_study.py:209) reuses clusters built for the preceding best-member method but charges only copying/clipping their means. The best-member runtime includes clustering. Standalone centroid timing must also include its necessary clustering cost, or a shared-work benchmark must be explicitly defined for all methods.

The “exhaustive” branch clusters optimized endpoints but does not use those clusters to choose its returned estimate: it returns the minimum objective computed before clustering. This is best-of-N multistart with an extra diagnostic, not evidence that post-optimization clustering improves estimation. Its timing includes that unused diagnostic, while candidate generation is outside its timer. These issues do not erase the large cost difference between 3 and 50 solves, but exact speedup/Pareto claims need retiming.

### P2: Multi-source matching uses the wrong assignment cost for minimum-RMSE matching

[`matched_position_errors`](E:/basinloc/src/multisource.py:1228) minimizes sum of Euclidean distances, then reports squared-error statistics. Those assignments need not minimize SSE. A reproducible 3-source example yields RMSE 52.88 m using the current assignment, versus 50.01 m with squared-distance assignment.

Specify the evaluation convention. For minimum permutation-invariant RMSE use squared-distance assignment. Identity matching between SDU iterations is a different task and need not use the same metric. The paper does not supply the authors' matching glue here, so do not claim this alone explains the reproduction gap.

### P2: Survivor-only multi-source comparisons can change the population

[SDU-vs-SRML comparisons](E:/basinloc/experiments/multisource_paper_validation.py:232) compare means over each method's separately valid runs. Later SDU failures can selectively remove hard scenes; reporting the failure rates separately is necessary but does not make those means paired. The dedicated SDU diagnostic's fixed-complete cohort is better for isolating iteration effects, but still conditions on surviving the entire trajectory.

Report common-pair contrasts, complete-cohort conditional results, and unconditional failure-inclusive performance separately. Spearman p-values across a few correlated, paired sweep means are not trial-level evidence for the trend.

### P2: The documented environment cannot run the new headline experiment

`large_scale_sampling_study.py --help` fails at [the unconditional Matplotlib import](E:/basinloc/experiments/large_scale_sampling_study.py:24). Matplotlib is missing from the requirements, environment manifest, binary lock and tested environment. All 74 tests still pass because none imports/runs this actual script end to end. The older plotting helper silently returns if plotting imports fail, yet its CLI announces completion.

The large-run metadata records Python **3.13.13**, not the frozen environment's **3.13.14**, and omits numerical-library versions, IPOPT build, source commit and dirty diff. The run may be partially numerically reproducible, as the replay demonstrates, but the frozen environment does not identify the producing environment.

### P2: Duplicate or collapsed points break the clustering contract

[K-means](E:/basinloc/src/clustering.py:32) can return fewer occupied clusters than requested. Thirty identical points with K=3 yield cluster sizes `[30,0,0]`, empty-cluster warnings, and a best-member selection error. This is particularly relevant to clustering nearly identical optimized endpoints. Reject impossible requests based on unique points or handle degenerate clustering explicitly; do not manufacture evidence for three basins from three forced clusters.

Additional validation gaps: a survivor count of exactly three is accepted by study config but rejected by `cluster_candidates(k=3)`; several count/finite-value checks are missing; the new large config's `local_budget` field is not enforced while starts are hard-coded to three. Negative RSS sigma is silently treated as noiseless by simulation/screening but rejected by the solver.

### P2: Prescreening and the optimizer disagree extremely close to anchors

[Propagation](E:/basinloc/src/propagation.py:98) uses a machine-epsilon distance floor; [the solver](E:/basinloc/src/solver.py:164) uses `1e-6` m. In a coincident-anchor diagnostic, screening cost is 16050.43 versus solver cost 3206.25 for the same nominal input. Normal kilometre-scale random cases are unaffected; shared mean/derivative semantics should nevertheless be explicit and tested. This is not a reason to replace the correct ordinary-distance derivative core.

## 4. What the stored results support

### The raw Mode-1 summaries are internally consistent

The N=50 run contains 60,000 method rows representing 1,000 geometries x 6 paired noise values x 10 methods. N=10 has the same structure and reuses those geometries and noise vectors. They are not 2,000 independent geometries or 120,000 independent localization datasets.

Actual solve totals are **744,000** for N=50 and **264,000** for N=10: **1,008,000 combined**. Thus the paper's “over one million” claim is defensible if explicitly referring to both runs together. The generated Markdown's 180,000 solves per run is wrong because it treats every method as a three-solve method.

Reported N=50 LHS Top-3:

| Sigma dB | RMSE m | RMS local CRLB m | Reported best-known hit | Boundary hit |
|---:|---:|---:|---:|---:|
| 0 | 48.63 | 0 | 99.3% | 0% |
| 2 | 340.24 | 298.68 | 99.6% | 0.2% |
| 4 | 730.57 | 597.37 | 98.8% | 4.2% |
| 6 | 1078.95 | 896.05 | 98.9% | 7.9% |
| 8 | 1271.00 | 1194.73 | 98.5% | 11.6% |
| 10 | 1503.72 | 1493.41 | 98.4% | 14.1% |

These are useful descriptive results for this synthetic six-anchor design. “Hit” is objective agreement under the experiment's tolerance, subject to the failure-accounting issues above; it is not location accuracy in percent.

### The headline 33-45% gains are not yet statistically established

At sigma=0, N=10:

| Contrast, first minus second | Observed RMSE difference | Exploratory paired-bootstrap 95% interval |
|---|---:|---:|
| LHS Top-3 minus Uniform Top-3 | -76.16 m | [-173.57, +21.30] m |
| Uniform K-means member minus Uniform Top-3 | -55.46 m | [-144.60, +40.74] m |
| LHS K-means member minus LHS Top-3 | -4.23 m | [-61.58, +58.57] m |
| LHS K-means mean minus LHS member | +45.17 m | [-26.64, +114.93] m |

All cross zero. This is not proof of equivalence or absence of benefit: rare-event uncertainty is large. It means the present point estimates do not justify “critical insurance”, “always”, or “never” recommendations. Additional independent scenes/candidate seeds and prespecified tail outcomes are needed.

In the N=50 noiseless LHS Top-3 data, **only seven of 1,000 scenes exceed 1 m**, and the five worst scenes contribute **95.0% of total squared error**. Uniform Top-3 has six errors above 1 m but a worse RMSE, showing why error severity and failure frequency must be reported separately. P90 and rounded medians conceal essentially the whole noiseless story.

### The non-global minima are real

Scene 177 reproduces an error of **908.61 m**, objective **23.921**, gradient norm about `5.9e-10`, positive Hessian eigenvalues, and no boundary hit. The true noiseless point has zero objective. Six further large errors also reproduce as non-boundary local minima.

Thus “50 starts found the best value in this sample” does not prove local minima are absent. Nor does the Top-3 miss frequency measure how often a geometry possesses other minima: a geometry can have them even when the chosen policy finds the correct basin.

At positive noise, lower objective does not guarantee smaller realized position error. For sigma=4, LHS exhaustive50 has RMSE 748.53 m versus Top-3's 730.57 m despite better optimization. This is possible under noisy nonlinear estimation; it is not by itself a sign the likelihood is wrong. Never use ground truth to choose a deployment estimate.

## 5. Bias and CRLB: the newly run fixed-geometry diagnostic

Large-run records retain error magnitudes but not estimated coordinate vectors. One measurement realization per geometry also cannot identify that geometry's conditional bias. Pooling signed errors over random, symmetric geometries would not solve the conditional-bias problem.

I therefore ran two explicitly diagnostic geometries, with fixed candidates and 300 new Gaussian noise vectors per geometry. Scene 0 is the first stored geometry; scene 177 was deliberately selected because it is a known noiseless failure. This is not an unbiased sample of representative geometry difficulty.

| Scene | Sigma dB | Bias norm m | Trace covariance m2 | Bias squared m2 | MSE m2 | RMSE/CRLB |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.1 | 1.09 | 360.74 | 1.19 | 361.92 | 1.038 |
| 0 | 0.5 | 14.76 | 9742.24 | 217.95 | 9960.19 | 1.089 |
| 0 | 2 | 114.60 | 94892.59 | 13133.04 | 108025.63 | 0.896 |
| 0 | 6 | 245.87 | 334507.79 | 60451.22 | 394959.01 | 0.571 |
| 177 | 0.1 | 908.26 | 104.00 | 824939.55 | 825043.55 | 128.360 |
| 177 | 0.5 | 902.67 | 5357.57 | 814804.77 | 820162.35 | 25.596 |
| 177 | 2 | 497.33 | 229184.26 | 247340.13 | 476524.39 | 4.878 |
| 177 | 6 | 367.54 | 395384.25 | 135086.03 | 530470.28 | 1.715 |

Sample covariance uses normalization N, so `MSE = trace(Cov_N) + ||sample_bias||^2` holds exactly up to floating-point error. With unbiased covariance normalization N-1, multiply its trace by `(N-1)/N` in this identity. Sample bias norms themselves have Monte Carlo uncertainty; for scene 0 at 0.1 dB the mean-error sampling scale is about 1.10 m, so the observed 1.09 m norm does not establish nonzero population bias.

Interpretation:

- Scene 0 is compatible with local low-noise efficiency in this diagnostic.
- Scene 177 shows persistent initialization-induced bias: at 0.1 dB every one of the 300 estimates is more than 500 m from truth. Noise reduction alone cannot repair that fixed three-start policy.
- A below-one ratio is not automatically a bug. Scene 0 at 2 dB has appreciable estimated bias even with zero measured boundary hits. Bias matters independently of boundary clipping.
- On a bounded ROI, estimator error is bounded while the ordinary positive-noise CRLB grows linearly with sigma for fixed geometry. Consequently the RMSE/CRLB ratio can eventually decrease toward zero, not merely one. High-noise ratios close to one are not evidence of asymptotic efficiency.

Use “RMSE relative to the unconstrained local unbiased benchmark,” not “relative estimation efficiency.” The distinction is consistent with the constrained-estimation literature, which shows that ordinary unbiasedness can fail across compact parameter sets under appropriate common-support assumptions. [Somekh-Baruch, Leshem and Saligrama](https://arxiv.org/abs/1609.07415).

The retained `constrained_crlb` function is an active-set equality benchmark, not a formal inequality-constrained bound. `mixture_bound` remains a heuristic combination, not a theorem. Neither repairs the current bounded-position experiment automatically. Some historical docstrings still overstate these interpretations and reference removed files.

## 6. Hu baseline: correct core, undisclosed projection

The bias-corrected transformed LS plus one Gauss-Newton update agrees algebraically with the known-variance construction. Hu's guarantees concern growing measurement counts under stated geometry assumptions; six-sensor finite-sample performance need not attain them. [Hu et al. paper](https://arxiv.org/abs/2505.13070).

The standalone initializer returns the raw estimator. The presentation harness then clips it to the ROI. Regenerating the 1,000 large-study scenes reproduces the separate Hu summary **only after that clipping**:

| Sigma dB | Raw Hu RMSE m | ROI-projected Hu RMSE m / stored result | Raw estimates outside ROI |
|---:|---:|---:|---:|
| 2 | 740.37 | 514.96 | 16/1000 |
| 4 | 2638.26 | 1153.08 | 124/1000 |
| 6 | 9281.75 | 1531.73 | 203/1000 |
| 8 | 36802.79 | 1777.36 | 250/1000 |
| 10 | 132418.81 | 1961.86 | 289/1000 |

Projection is defensible when the ROI is known and benefits this baseline; it is not cheating. It is nevertheless a modified estimator and must be named “Hu two-step + ROI projection.” Include raw and projected versions if claiming paper reproduction. The older start-method script uses raw Hu and an unbounded solver; the newer presentation uses projected Hu and bounded IPOPT. Do not combine their results without recording the different domains.

The separate Hu CSV contains only aggregate values, no per-scene records or provenance. The large-scale script itself does not run Hu. Its reported 0.06 ms timing cannot be independently tied to the concurrent 20-worker IPOPT timing from the archived metadata.

The original `start_method_comparison` runner also defaults to a 20 km square with 10 anchors and sigma=6 dB, while the newer runners use a 5 km square with six anchors. Its quick-run errors are therefore not directly comparable to the large-study table merely because both are called Mode 1.

## 7. Multi-source findings and limits

The additive linear-power simulator, log-normal moment formulas and F-W log-likelihood structure are consistent. The log-variance term is present, and negative objective values are valid because constants are omitted. F-W is still an approximation to a sum-of-lognormals distribution, not the exact observation likelihood.

The sequential BCS updates and fixed-noise selection semantics align with the checked [author's BCS reference](https://raw.githubusercontent.com/shihaoji/bcs/master/BCS_demo/BCS_fast_rvm.m). Exact numerical MATLAB equivalence remains untested. BCS uses signed coefficients; nonnegative power-centroid assumptions need care when interpreting the sparse stage.

The strict threshold diagnostic reproduces exactly:

- Ideal, perfectly three-sparse vectors with powers sampled in the stated range: only **850/20,000 pass**, a **95.75% failure rate**.
- Twenty sampled BCS scenes: **0/20 strict threshold successes**, versus **20/20 spatial-NMS candidate-count successes**.

This establishes a problem with the literal full-vector threshold on these inputs, not a proof that the published paper or unavailable authors' glue code is wrong. The difference between the reference's returned active weights and a zero-padded full grid, plus the exact object used for standard deviation, warrants explicit verification.

Eight new NMS scenes give seven valid first-stage runs and one candidate failure. Three-iteration SDU can improve, repeat or worsen a previous iterate. For example one objective history is `60.89 -> 13.31 -> 60.89`; another is `61.64 -> 61.64 -> 77.14`. The current algorithm returns the last iterate, not the best visited one. This is not evidence of monotonic descent. A best-visited-objective variant would be a separate, clearly named ablation, not a silent paper-reproduction change.

The default ML power/sigma bounds use the simulation's generating ranges. They are additional prior information and numerical stabilization, not implied by the paper's printed coordinate constraints. The documentation rightly admits this; propagate that qualification into every comparison. The NMS success rate is not localization accuracy, and the eight-scene check is far too small to establish a performance benefit.

No multi-source CRLB, measured-data validation, source-count estimation or independent real-world deployment evidence is present in the current research path. Known K and alpha materially simplify the problem.

## 8. Manuscripts and figures

### The saved PDF is stale and unrelated

The inspected first page of `Paper1/main.pdf` is titled **“A Dummy-Based Approach for Preserving Source Rate Privacy”**, with different authors and a queue/traffic privacy subject. PDF metadata reports creation in July 2026. It is not a compiled output of the current localization `main.tex`. The old log/aux/bibliography/figure subdirectories also contain remnants of that template. Do not send this PDF as the project paper. Preserve or quarantine template assets until ownership and intended use are clear; no files were deleted from that implementation during this review.

### Statements that need revision

- [“Visual proof of the sampling invariance theorem”](E:/basinloc/Paper1/main.tex:329): no such theorem is established. The experiment observes tolerance-based objective agreement, not exact identical optima.
- “Exhaustive global optimizer”: N finite starts are empirical best-of-N, not exhaustive search over the continuous ROI. Even exhaustive50 misses the combined best-known value in some noisy scenes.
- [“Guarantee superlinear convergence”](E:/basinloc/Paper1/main.tex:130): exact derivatives alone do not give an unconditional convergence-rate guarantee.
- [CRLB “efficiency” figures](E:/basinloc/Paper1/main.tex:325): need bias, bounds and population qualifications described above.
- [Noiseless “proof” of absent local minima](E:/basinloc/Paper1/main.tex:487): directly contradicted by the reproduced stationary non-global solutions.
- [“34% degradation”](E:/basinloc/Paper1/main.tex:420): going from 87.76 to 132.93 m is approximately **51.5% increase**. The 34% figure describes reduction in the reverse direction, using a different denominator.
- “Members consistently outperform means”: false even in the shown data. At N=10, sigma=0, uniform means have RMSE 106.85 m versus members' 112.68 m. There are other reversals at positive noise.
- [“All methods below 83 m at N=50”](E:/basinloc/Paper1/main.tex:471): false; LHS geometry is 89.66 m and LHS means 91.95 m in the noiseless table.
- [The 1-1.5 km basin-radius assertion](E:/basinloc/Paper1/main.tex:477) has no supporting basin measurements in the stored data. LHS marginal stratification does not guarantee coverage of every 2-D region. Fixed-size uniform sampling is binomial point sampling, not literally an unrestricted Poisson point process.
- “Always use K-means, never means” overgeneralizes a single six-anchor design, two candidate budgets, one pool per scene and unstable rare-tail estimates.

The four-panel PNG figures display the same interpretive problems: “theoretical floor,” “efficiency,” “identical optimum” and “99% accuracy” confuse different quantities. The stacked bar plot truncates its vertical axis at 920/1000, emphasizing small differences; if retained, make that zoom explicit and avoid clipped text. No active script reproduces these exact four-panel figures: the large-scale script currently writes a single-panel plot. The chart-generating source and Hu-run command need preservation.

The presentation Markdown also has a concrete formatting bug: its header contains a boundary-hit column, but [the row formatter](E:/basinloc/experiments/mode1_presentation.py:476) never writes that value. Thus the diagnostic exists in CSV but disappears in the document intended for presentation.

## 9. Architecture and test assessment

The model/solver/candidate separation is useful and should be retained. The main maintenance problem is duplicated experiment machinery, not the 2x2 Hessian. Three different Mode-1 harnesses duplicate winner selection, objective evaluation, clustering, geometry starts, timing and summaries. Their behavior has drifted in exactly the areas identified above.

Smallest useful cleanup after this review:

1. Keep the current derivative core and solver tests.
2. Define one explicit per-method result/status record and one accounting/summary implementation.
3. Share start-policy functions while keeping experiment geometry, seeds, budgets and bounds explicit.
4. Record whether Hu is raw or projected, and whether CRLB is a regular positive-noise benchmark or a noiseless limiting reference.
5. Keep historical range/nuisance utilities clearly marked; do not accidentally use their old mode labels for current multi-source results.
6. Separate strict paper reproduction from experimental NMS/SDU/bounds variants in names and output paths.
7. Keep one authoritative manuscript and regenerate tables/figures from identified runs.

Avoid a new framework or more algorithm options before these contracts are stable. Splitting the 1,200-line multi-source file is optional; eliminating duplicate behavior and testing the boundaries is more valuable than simply creating more files.

The 74 passing tests give useful evidence for local derivatives, geometry, pairing and sparse primitives. They do not cover the new main CLI, real publication metric aggregation, invalid-likelihood convergence, relaxed-bound acceptance, duplicate optimized endpoints, failure-hit contradictions, or plot/manuscript provenance. The existing 500-trial CRLB smoke test initializes close to truth and allows `[0.7,1.5] x CRLB`; that is an explicitly local sanity check, not validation of the deployed global start policy. Its old comments also reference a removed pipeline test.

Pairing tests should include an explicitly successful end-to-end scene as well as failure cases: exact repetition of a sparse failure can satisfy all present invariants without exercising ML or SDU refinement. The 0/141 strict quick-run outcome demonstrates this limitation directly.

## 10. Recommended next steps, in order

1. **Correct accounting and interpretation before more large runs:** resolve the bound-tolerance/status contract, failure policy, zero-noise FIM direction, multi-source RRMSE, invalid-ML acceptance, centroid timing and manuscript claims. Preserve existing raw results as historical snapshots.
2. **Make the main experiment reproducible:** include plotting dependencies; archive exact source state, environment/build information, run arguments, raw estimates, seeds, per-start status/objective and source hashes. The current dirty code cannot be identified by HEAD alone. Do not commit unrelated PDFs/template assets automatically.
3. **Separate statistical and optimization diagnostics:** preselect fixed geometries with many noise realizations, report bias/covariance/MSE, add low positive noise values, and compare the practical policy with a strong non-oracle best-known reference. Keep ROI effects separate.
4. **Test the rare-tail claim:** independent geometry/candidate replications, paired confidence intervals, failure severity, P99/max or declared error-threshold exceedance, and an explicit primary comparison. No need to invent a positive K-means result.
5. **Add the missing small baseline if continuing the study:** best-one prescreened start and Hu-initialized one IPOPT solve. They address whether three starts are necessary and whether a good analytic start supplies the benefit more cheaply. This is a proposed follow-up, not implemented here.
6. **Treat multi-source as a separate study until its threshold and metrics are resolved.** Do not make its reproduction story the validation of the unrelated single-source experiment.
7. Rebuild and visually check the actual manuscript PDF, then review what each figure can honestly claim.

Bottom line: **the project has useful results, but the evidence is stronger than the current paper in some places and weaker in others.** Genuine rare-basin failures, practical compute tradeoffs, and the threshold-reproduction diagnostic are worthwhile. A defensible paper must report their limits instead of turning them into universal claims.
