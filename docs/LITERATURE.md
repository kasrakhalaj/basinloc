# Evidence map and research direction

Last verified: 2026-08-09. This is a decision document, not a claim that the search is
exhaustive. The review used more than forty targeted searches across IEEE/publisher
pages, arXiv, institutional repositories, standards bodies, open-data archives, and
GitHub. Links below point to the source record or an openly accessible manuscript.

## 1. What the external evidence says about basinloc

### What is sound

For RSS observations that are independent Gaussian variables in dB with known standard
deviation, minimizing squared standardized residuals in dB is maximum likelihood. That
is the objective implemented by basinloc's RSS modes. Jointly estimating reference
power and path-loss exponent is also a legitimate likelihood problem; it is not an
algorithmic mistake.

The range objective is likewise maximum likelihood for additive independent Gaussian
range errors. A common additive range offset is mathematically a pseudorange clock-like
nuisance parameter. It should not be described as a general model of radio NLOS: real
NLOS is normally link-dependent, and often multimodal or heavy-tailed.

Exact derivatives, IPOPT, parameter scaling, bounds, profiling, and multistart are
numerical methods for solving the estimator. They matter for reliability, but none is a
scientific contribution by itself.

### What is not novel

- RSS ML and its Fisher-information/CRLB analysis are established.
- Unknown transmit/reference power and unknown path-loss exponent are established.
- Convex relaxations, differential evolution, closed-form initializers, and one-step
  Gauss-Newton refinements already exist.
- Huber loss, mixture likelihoods, and NLOS link rejection are established robust
  estimation tools.
- Anchor geometry and optimal placement through the FIM are established topics.

Therefore the paper must not claim a new localization algorithm merely because these
pieces are combined in Python.

### The defensible opportunity

The best paper-shaped question supported by the code and the literature is:

> When does explicit nuisance estimation help or hurt model-based localization under
> calibration error, physical bounds, difficult geometry, and mixed LOS/NLOS links,
> and which robust likelihood gives the best accuracy/reliability tradeoff?

The possible value is the controlled evaluation: paired trials, explicit model
misspecification, boundary behavior, geometry-stratified uncertainty, solver-cost
reporting, and real-data validation. Novelty still requires a final systematic search
before submission.

## 2. Papers that directly change the implementation

### A. Statistical model and bounds

1. **Patwari et al. (2003), Relative Location Estimation in Wireless Sensor Networks.**
   Canonical RSS log-normal model and FIM. Use it to justify the RSS likelihood and
   CRLB; do not claim either derivation as new.
   DOI: https://doi.org/10.1109/TSP.2003.814469

2. **Chitte, Dasgupta, and Ding (2009), Distance Estimation From Received Signal
   Strength Under Log-Normal Shadowing: Bias and Variance.** Exponentiating noisy RSS
   creates log-normal range estimates whose bias and variance grow with noise. This is
   why basinloc should retain direct dB-domain ML as the primary RSS estimator and treat
   RSS-to-range trilateration only as a baseline.
   DOI: https://doi.org/10.1109/LSP.2008.2012229

3. **Huang et al. (2016), RSS-Based Method for Sensor Localization with Unknown
   Transmit Power and Uncertainty in Path Loss Exponent.** Direct precedent for treating
   reference power and PLE as uncertain nuisance quantities. It also motivates a third
   treatment beyond fixed-versus-free: calibrated Gaussian priors/MAP estimation.
   Open article: https://doi.org/10.3390/s16091452

4. **Hu et al. (2025), RSS-Based Localization: Ensuring Consistency and Asymptotic
   Efficiency.** Provides deployment conditions, a consistent closed-form start, and a
   single Gauss-Newton refinement that is asymptotically efficient. This is the strongest
   low-cost baseline for basinloc's multistart story.
   arXiv: https://arxiv.org/abs/2505.13070
   DOI: https://doi.org/10.1109/TSP.2025.3641941

5. **Somekh-Baruch, Leshem, and Saligrama (2018), On the Non-Existence of Unbiased
   Estimators in Constrained Estimation Problems.** Compact box constraints can make
   ordinary unbiasedness impossible. Do not report ordinary CRLB efficiency as a valid
   bound when estimates are pinned to a boundary.
   DOI: https://doi.org/10.1109/TIT.2017.2731845

### B. Unknown channel parameters and optimization baselines

6. **Tomic et al. (2015), RSS-based localization in wireless sensor networks using
   convex relaxation.** SOCP/SDP alternatives for known or unknown transmit power and
   simultaneous uncertainty in PLE. Add one published relaxation or transformed-WLS
   baseline if the paper makes optimizer claims.
   DOI: https://doi.org/10.1109/TVT.2014.2334397

7. **Najarro et al. (2020), Fast Localization With Unknown Transmit Power and
   Path-Loss Exponent.** Jointly estimates position, power, and PLE with differential
   evolution and reports simulation plus indoor experiments. Differential evolution is
   a more defensible global-search comparator than K-means centroids.
   DOI: https://doi.org/10.1109/LCOMM.2020.3016710

8. **Li et al. (2024), Experimental Validation of Cooperative RSS-based Localization
   with Unknown Transmit Power, Path Loss Exponent, and Precise Anchor Location.** Uses
   SDP-SOCP and a 50-node BLE campaign with RTK ground truth. It demonstrates that
   unknown anchor locations are a real nuisance dimension missing from basinloc.
   Open manuscript: https://arxiv.org/abs/2406.14664
   DOI: https://doi.org/10.1109/TWC.2024.3441643

### C. NLOS and robust likelihoods

9. **Carlino et al. (2019), Robust Distributed Cooperative RSS-based Localization for
   Directed Graphs in Mixed LoS/NLoS Environments.** Uses a two-component Gaussian
   mixture and adaptively estimates LOS/NLOS channel parameters. This should become the
   principal robust probabilistic comparator to Huber.
   Open article: https://doi.org/10.1186/s13638-018-1335-7

10. **Güvenç and Chong (2009), A Survey on TOA Based Wireless Localization and NLOS
    Mitigation Techniques.** Though TOA-focused, it supplies the standard taxonomy:
    identification/rejection, explicit error models, and robust estimators. It prevents
    the common-offset range model from being overclaimed as general NLOS mitigation.
    DOI: https://doi.org/10.1109/SURV.2009.090306

11. **Qi, Kobayashi, and Suda (2006), Analysis of Wireless Geolocation in a
    Non-Line-of-Sight Environment.** Use for NLOS-aware information bounds and for the
    point that biased links are not equivalent to clean Gaussian range observations.
    DOI: https://doi.org/10.1109/TWC.2006.1611097

### D. Geometry and design

12. **Achanta et al. (2019), Optimum Sensor Placement for Localization of a Hazardous
    Source Under Log Normal Shadowing.** Relates A-, D-, and E-style FIM criteria to
    sensor geometry. Basinloc should stratify geometries by FIM eigenvalue/condition,
    not only by random seed.
    DOI: https://doi.org/10.3934/naco.2019024

13. **Aubry et al. (2023), A Robust Framework to Design Optimal Sensor Locations for
    TOA or RSS Source Localization Techniques.** Optimizes average and worst-case CRB
    over a region rather than at one known target. This is the right precedent for a
    geometry-difficulty generator.
    DOI: https://doi.org/10.1109/TSP.2023.3262182

14. **O'Lone and Buehrer (2016), An Analysis of the Convex Hull's Impact on
    Localization Performance.** Being inside the anchor hull is useful but not a full
    difficulty metric. Report hull status together with FIM eigenvalues, angular spread,
    nearest/farthest range, and nuisance-coupling strength.
    DOI: https://doi.org/10.1109/PLANS.2016.7479741

## 3. Standards and physical reality checks

- **ITU-R P.1238-13 (2025)** is the current indoor propagation recommendation. Use its
  LOS/NLOS, floor/wall, siting, and statistical guidance to choose scenarios instead of
  inventing one universal `beta` and `sigma`.
  https://www.itu.int/rec/R-REC-P.1238/en
- **3GPP TR 38.901** supplies standardized, scenario-specific LOS/NLOS path loss and
  shadow-fading models for cellular-style simulations. It is optional for a BLE paper,
  but useful if basinloc claims broader wireless relevance.
  https://www.3gpp.org/ftp/Specs/archive/38_series/38.901/
- **Bluetooth Core 6.1, Vol. 6 Part A §4.8** states that a device supporting RSSI should
  have accuracy of ±6 dB. A simulation that only explores tiny Gaussian noise is not a
  convincing BLE validation.
  https://www.bluetooth.com/wp-content/uploads/Files/Specification/HTML/Core-61/out/en/low-energy-controller/physical-layer-specification.html

The present simulator assumes independent, homoscedastic links. Real RSS can also have
anchor/device offsets, orientation effects, temporal correlation, censoring from missed
packets, spatially correlated shadowing, and link-dependent variance. These should be
introduced as explicit ablations rather than silently folded into a larger `sigma`.

## 4. Public data and repositories worth importing through adapters

Do not copy entire third-party repositories or PDFs into this repository. Pin a DOI or
commit, document the license, cache raw data outside Git, and import only a small loader
plus processed checksums.

### Recommended first real-data benchmark

**LoRa indoor min-max/trilateration dataset (Mendeley Data, CC BY 4.0).** It has anchor
coordinates/reference RSSI, target RSSI at 380 positions, and separate PLE-calibration
files. Structurally it matches basinloc better than fingerprint-only datasets.
DOI: https://doi.org/10.17632/d998sshcby.1

Use it to test:

1. global `P0,beta` versus per-anchor calibration;
2. held-out-position error with calibration and evaluation points separated;
3. dB-domain ML versus transformed trilateration;
4. Huber and mixture likelihoods;
5. error versus geometry difficulty and RSS residual diagnostics.

### Recommended NLOS stress benchmark

**UJALoc-BLE-NLOS (Zenodo).** Eight BLE beacons, 28 labeled points, raw per-point RSS,
and a floor plan with beacon/point coordinates. It is small, but directly useful for
checking whether the simulated link-contamination patterns resemble residential NLOS.
DOI: https://doi.org/10.5281/zenodo.19076975

### Useful secondary datasets/repos

- **Spachos RSSI dataset repository:** Zigbee, BLE, and Wi-Fi across three rooms, with
  path-loss calibration files and hundreds of readings per point. Useful for
  cross-technology and repeated-sample studies.
  https://github.com/pspachos/RSSI-Dataset-for-Indoor-Localization-Fingerprinting
- **Bluetooth 5.1 AoA + RSS dataset:** four anchors and accurate ground truth. Useful if
  the project later adds hybrid RSS/AoA measurements.
  https://doi.org/10.5281/zenodo.7759557
- **UJIIndoorLoc:** a major Wi-Fi fingerprint benchmark. It is valuable for a learned or
  fingerprint baseline but does not cleanly match model-based lateration because AP
  coordinates are not its central abstraction.
  https://archive.ics.uci.edu/dataset/310/ujiindoorloc
- **IPIN/EvAAL competition work:** use its evaluation philosophy—common data, hidden
  routes, unified metrics—rather than claiming performance from a custom split.
  https://doi.org/10.1109/ACCESS.2020.3037221
- **libRSF:** a robust Ceres/factor-graph library with several non-Gaussian error models.
  It is architectural inspiration, not code to vendor into basinloc.
  https://github.com/TUC-ProAut/libRSF

## 5. Changes recommended for basinloc, in priority order

### P0 — required before a paper claim

1. Add a real-data adapter for the LoRa dataset, with calibration/evaluation splits made
   by physical position—not random rows from repeated measurements.
2. Add a two-component Gaussian-mixture RSS likelihood with stable log-sum-exp and an EM
   or profiled fit. Keep Huber as a simple baseline.
3. Add the Hu et al. two-step initializer and compare it at equal solve/evaluation cost
   with centroid, random, differential-evolution, and profiled starts.
4. Replace “random geometry seed” as the only geometry variable with controlled strata:
   inside/outside hull, FIM minimum eigenvalue, FIM condition number, angular gap,
   distance spread, and nuisance-position coupling.
5. Report paired effect sizes and geometry-cluster bootstrap intervals, not only pooled
   RMSE. Include median, 90/95th percentile, failure rate, boundary-hit rate, objective
   evaluations, wall time, and calibration error.

### P1 — high scientific value

6. Add MAP variants for `P0` and `beta`. “Known” and “completely unknown” are extremes;
   calibration normally provides uncertain information.
7. Add per-anchor power offsets or a hierarchical random-effect model. One global `P0`
   cannot represent device/anchor heterogeneity.
8. Add correlated/heteroscedastic RSS noise and missed-detection censoring. Use GLS when
   covariance is known and sandwich/bootstrap uncertainty when it is estimated.
9. Calibrate Huber/mixture hyperparameters on training geometries only. A threshold
   selected on test truth is leakage.
10. Validate interval coverage. Compare nominal 50/80/95% confidence ellipses with
    empirical coverage; RMSE alone cannot show whether uncertainty is trustworthy.

### P2 — only after P0/P1

11. Add anchor-position uncertainty using the Li et al. formulation.
12. Add temporal tracking only if the research question changes from static localization.
13. Add learned residual weights only after robust statistical baselines are strong.

## 6. Paper experiment matrix

Use a preregistered factorial design rather than many unrelated plots.

| Factor | Suggested levels |
|---|---|
| Data | synthetic matched, synthetic misspecified, LoRa real, BLE-NLOS real |
| Geometry | easy/medium/hard by FIM and hull status |
| Calibration | oracle, biased fixed, joint ML, MAP |
| Contamination | 0, 10, 20, 40% NLOS links |
| Error law | Gaussian, positive-tailed, Gaussian mixture, correlated |
| Estimator | LS/ML, Huber, mixture ML, optional sparse-bias model |
| Initializer | centroid, profiled, Hu two-step, differential evolution |
| Bounds | inactive interior, active truth, misspecified bounds |

Primary endpoint: geometry-level position RMSE with a cluster-bootstrap 95% interval.
Co-primary reliability endpoint: 95th-percentile error or probability of exceeding an
application-relevant threshold. Secondary endpoints: median error, bias magnitude,
failure/boundary rates, interval coverage, objective evaluations, IPOPT iterations, and
wall time.

Use paired noise realizations across estimators, multiple independently generated
geometries, and a held-out real-data test split. Treat the 30-start best objective as
“best known,” never as a proven global optimum.

## 7. Recommended paper thesis

Avoid “a new IPOPT localization algorithm.” A stronger and more honest thesis is:

> Calibration uncertainty and nuisance structure dominate solver sophistication in
> model-based RSS/range localization. Explicit nuisance estimation helps under matched
> models but can amplify error under weak geometry or link-specific NLOS; robust mixture
> likelihoods and calibrated priors restore accuracy and uncertainty reliability.

That thesis is falsifiable and can produce useful negative results. If the mixture model
does not beat Huber, or the two-step initializer makes multistart unnecessary, those are
still publishable observations when supported across controlled difficulty strata and
real measurements.

## 8. Reading order

1. Patwari 2003 — understand the RSS likelihood and FIM.
2. Chitte 2009 — understand why RSS-to-distance conversion is dangerous.
3. Huang 2016 and Li 2024 — understand nuisance and calibration uncertainty.
4. Carlino 2019 — implement the mixture-likelihood baseline.
5. Hu 2025 — implement the efficient initializer baseline.
6. Achanta 2019 and Aubry 2023 — design geometry strata.
7. The LoRa and UJALoc dataset records — design the loaders and splits before tuning.

