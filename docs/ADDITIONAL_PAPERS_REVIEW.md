# Reading notes: user-supplied papers, 7 September 2026

These are critical reading notes, not reproductions of the authors' experiments.
They do not change the frozen budgeted-study protocol or its estimators.

## Elngar et al., 2026: UAV geometry and path-loss refinement

*Robust UAV localization of ground sensors in urban environments via path loss
refinement and geometric selection*, IAES International Journal of Artificial
Intelligence 15(1), 412-428. DOI: 10.11591/ijai.v15.i1.pp412-428.
User-supplied source: `papers/Elngar_2026_UAV_Path_Loss_Refinement.pdf`
(original filename: `d7c7c6fa74fbd83309b2cc4098bda476b8cb.pdf`).
This is **not** Chu et al.'s 2022 IEEE paper; that work appears in its reference 19.

### What it does and what its numbers mean

The approach smooths path-loss measurements across nearby UAV waypoints,
calibrates a log-distance model on a known reference sensor, selects four-waypoint
subsets using geometry rules, and averages localization estimates over valid
subsets. WLS and PSO are compared. Section 7 uses Wireless InSite ray tracing
in Rosslyn: a 400 x 500 m deployment, 20 ground nodes, 546 waypoints, 110 m
UAV altitude and 5.9 GHz. These are simulated propagation data, not field trials.

Table 3 reports proposed WLS MAE 8.54 m / RMSE 15.28 m, and PSO MAE 8.42 m /
RMSE 15.08 m. The approximately 8.5 m headline is **MAE, not RMSE**. The distinct
geometry experiment in Section 8.3 uses 50 perturbation runs with fixed ranging
errors +10, -7, +15, -18 m. Do not interpret those as 50 independent urban maps,
or transfer their error magnitudes to our 2 km multisource experiment.

### Useful ideas, with necessary corrections

1. **Separate calibration from localization.** The reference sensor is valuable
   prior information. A fair baseline must receive the same calibration data.
   With real data, split by physical position/region, not random packets, and
   propagate calibration uncertainty instead of treating fitted coefficients as
   exact constants.
2. **Smoothing changes the statistical model.** For a fixed averaging matrix A
   and observations y with mean f(theta) and covariance Sigma, Ay has mean
   A f(theta) and covariance A Sigma A^T. Fitting the unaveraged mean at each
   waypoint can add bias; treating smoothed errors as independent loses their
   induced correlation. More smoothness is not automatically more information.
3. **Anchor collinearity is not the same as local FIM singularity.** Section 6.1
   says collinear anchors make its range-direction matrix rank deficient. That
   is not generally true: anchors (-1,0),(1,0) and target (0,1) give H^T H = I.
   The local information is nonsingular, although the reflected target (0,-1)
   produces the same ranges. Global reflection ambiguity and local conditioning
   must be diagnosed separately. Non-collinearity/spacing rules also do not
   guarantee good conditioning for every distant target.
4. **Equation (9) has a printed area-expression problem.** Visual inspection of
   page 418 confirms x1 lies outside the absolute value and multiplies the whole
   sum. Use the standard determinant area instead:
   |x1(y2-y3)+x2(y3-y1)+x3(y1-y2)|/2. For (0,0),(1,0),(0,1), this equals 1/2;
   the printed expression gives zero. This identifies a typesetting/formula
   issue, not proof that the authors' unavailable implementation used it.
5. **Subset estimates are correlated.** Overlapping subsets share observations;
   averaging them does not create independent information. Bootstrap whole
   scenes/physical geometries rather than individual subsets. Report subset
   count, selection failures, latency and comparisons with all-anchor methods.
6. **Solver and objective definitions need alignment.** Section 6.2.2 gives an
   algebraic WLS estimate with an auxiliary squared-position variable; Section
   8.3 calls a grid search of squared range residuals WLS. These are not generally
   identical estimators. Finite-grid search also does not certify a continuous
   global optimum. Specify the objective and numerical tolerance in a reproduction.

Our next use should be a small, separately declared preprocessing/geometry ablation
with covariance-aware evaluation, not replacing the current RSS likelihood or
asserting that an optimizer upgrade alone will reproduce 8.5 m accuracy.

## Zhang et al., 2025: direct multisource-related work

[RSS-Based Multiple User Terminal Localization With Unknown Propagation Parameters
in 6G Application](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/sil2/5008754),
IET Signal Processing, DOI 10.1049/sil2/5008754.

It combines a Fenton-Wilkinson likelihood, Gaussian-process radio-map search
restriction and secretary-bird optimization, comparing against SDU. Despite the
title, beta is fixed at 3. It reports 5000 Monte Carlo runs, a 2 km square and
500 population members with 50 iterations. Data are available on request.

Our assessment: this is relevant prior work, not evidence that our implementation
beats it. Before reproduction, resolve the contour-to-bounds procedure, count all
objective calls and mapping cost, and test whether data-dependent bounds exclude
truth. Its boundary penalty changes the estimator. Its explanation that stronger
shadowing improves localization is not a general statistical guarantee. Separate
noise-model effects from search restrictions and optimizer performance. Keep the
current solver; consider a radio-map initializer only as a later controlled ablation.

The browser exposed the prose but omitted mathematical formula bodies, so this
review does not claim equation-by-equation verification of the Wiley article.
