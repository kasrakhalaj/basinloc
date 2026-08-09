# Fixed-geometry Monte Carlo and NLOS results

## Reproducibility record

- generating commit: `263602ba68d2c412a840551fefa0659649ca6b26`
- seed: `260809`
- clean trials: 500 per mode
- NLOS trials: 300 paired realizations per condition
- Mode 2 boundary trials: 300
- environment: Python 3.13.14, CyIpopt 1.7.0, Ipopt 3.14.19
- solver start: one fixed good start, `(1300, -3500) m`, for every estimator

The fixed target and all ten fixed anchor coordinates are stored in the JSON artifact.
No K-means or multistart selection is involved in these statistical-efficiency runs.

## Modes 1 and 3: matched-model RMSE versus CRLB

| Mode | trials | RMSE | bootstrap 95% CI | CRLB | RMSE / CRLB | failures |
|---|---:|---:|---:|---:|---:|---:|
| 1, RSS | 500 | 2390.86 m | [2229.22, 2563.97] m | 2036.92 m | 1.174 | 0 |
| 3, range | 500 | 19.39 m | [18.63, 20.17] m | 19.10 m | 1.015 | 0 |

Mode 3 is essentially efficient for this geometry. Mode 1 remains about 17% above its
local CRLB, consistent with a nonlinear finite-SNR RSS estimator rather than an IPOPT
failure: all 500 solves converged from the same local start. The CRLB is a local
asymptotic benchmark, not a promise of finite-sample attainability.

### Mode 1 bias/variance decomposition

For the 500 Mode 1 estimates:

- empirical bias vector: `(-141.53, -4.15) m`;
- bias norm: `141.59 m`;
- `trace(Cov) = 5,696,144.71 m²`;
- `||Bias||² = 20,047.40 m²`;
- empirical `RMSE² = 5,716,192.11 m²`;
- `trace(Cov) + ||Bias||² = 5,716,192.11 m²`.

The decomposition closes to floating-point precision. Bias squared contributes only
`0.351%` of Mode 1 MSE; the RMSE/CRLB gap is therefore mainly a covariance/efficiency
gap, not hidden mean bias. Accordingly, `RMSE/CRLB` is retained only as a diagnostic,
not called pure unbiased-estimator efficiency.

![Cumulative RMSE versus CRLB](../artifacts/fixed_geometry_rmse_crlb.svg)

### RSS-noise sweep

| sigma RSS (dB) | RMSE (m) | CRLB (m) | RMSE/CRLB | bias norm (m) |
|---:|---:|---:|---:|---:|
| 0.10 | 33.58 | 33.95 | 0.989 | 1.95 |
| 0.25 | 87.81 | 84.87 | 1.035 | 10.97 |
| 0.50 | 176.56 | 169.74 | 1.040 | 9.91 |
| 1.00 | 344.53 | 339.49 | 1.015 | 18.53 |
| 2.00 | 687.26 | 678.97 | 1.012 | 57.16 |
| 3.00 | 1014.29 | 1018.46 | 0.996 | 68.78 |
| 4.00 | 1341.08 | 1357.95 | 0.988 | 22.82 |
| 6.00 | 2463.57 | 2036.92 | 1.209 | 116.12 |
| 8.00 | 3558.38 | 2715.90 | 1.310 | 18.25 |
| 10.00 | 4395.86 | 3394.87 | 1.295 | 107.02 |

Small excursions below one are finite Monte Carlo variation, not claimed CRLB
violations. The important pattern is that the ratio stays near one from 0.1–4 dB and
degrades sharply at 6–10 dB. This is strong evidence that the Mode 1 gap at the default
6 dB is a finite-SNR nonlinear effect.

![RSS sigma sweep](../artifacts/rssi_sigma_sweep.svg)

## Boundary regimes are separate

Mode 2 hit the `P0` boundary in 71.0% of trials, the `beta` boundary in 1.0%, and a
position boundary in 1.67%. Its free augmented CRLB therefore must not be presented as
the bound for one homogeneous regular ensemble. The high `P0` rate is itself a major
identifiability finding.

The nuisance diagnostic confirms that interpretation:

- empirical `corr(P0_hat, beta_hat) = 0.985`;
- empirical correlation among fully interior trials: `0.965`;
- free-FIM covariance correlation: `0.9990`;
- fully interior trials: `84 / 300`;
- dimensionless normalized-FIM eigenvalues:
  `[0.000788, 0.4454, 1.3983, 2.1555]`;
- normalized-FIM condition number: `2734.93`.

True `P0=-30 dBm` lies at the center of its `[-45,-15] dBm` box, so the 71% boundary
rate is not explained by a true parameter near the boundary. The estimates are strongly
bimodal at both P0 bounds and move with beta along an almost unidentifiable ridge. This
is evidence of weak joint identifiability among position, P0 and beta for a single RSS
snapshot, not evidence that the constraints merely behave as intended.

![Mode 2 nuisance diagnostics](../artifacts/mode2_nuisance_diagnostics.svg)

For Mode 4 with true common bias `b=0`, the estimated bias hit its lower boundary in
49.0% of trials. This is consistent with the expected one-sided boundary behavior;
an exact 50/50 law is not asserted because it depends on local regularity and symmetry.
The separate references are:

- ordinary free augmented CRLB: 20.87 m;
- active-set local equality-constrained benchmark: 19.10 m;
- descriptive 49%-weighted RMS mixture: 20.03 m;
- empirical Mode 4 RMSE: 19.75 m.

The active-set number is not claimed as the formal CRLB of the original inequality-
constrained estimator. The mixture number is descriptive, not a universal constrained
CRLB. When
the true common bias was 40 m, Mode 4 had zero boundary hits and the ordinary augmented
CRLB of 20.87 m matched its 20.95 m empirical RMSE.

## Central result: common bias versus link-specific NLOS

| condition | estimator | RMSE | P95 |
|---|---|---:|---:|
| common 40 m | Mode 3 LS, `b=0` | 36.80 m | 56.78 m |
| common 40 m | Mode 4 LS, common `b` | **20.95 m** | **34.83 m** |
| link-specific NLOS | Mode 3 LS, `b=0` | 54.56 m | 103.46 m |
| link-specific NLOS | Mode 4 LS, common `b` | 51.84 m | 97.20 m |
| link-specific NLOS | Mode 3 Huber, `b=0` | **32.66 m** | **57.62 m** |
| link-specific NLOS | Mode 4 Huber, common `b` | 39.09 m | 77.35 m |

Under a genuinely common 40 m bias, Mode 4 reduced paired mean position error by
15.81 m relative to Mode 3 LS, bootstrap 95% CI `[-17.33, -14.27] m`. It also recovered
`b` with mean `40.53 m`.

Under sparse link-specific NLOS, the common-bias parameter is misspecified. Mode 3
Huber reduced paired mean error by 17.88 m, CI `[-20.54, -15.39] m`, and had the best
RMSE and tail error. Mode 4 LS improved mean error by only 2.37 m, CI
`[-4.50, -0.21] m`, while Mode 4 Huber was intermediate.

This supports a precise research story:

1. estimating a common bias is highly effective when the physical error is common;
2. it cannot represent sparse anchor-specific obstruction;
3. robust residual loss is substantially better under link contamination;
4. CRLB comparisons are valid only for the matched regular model and must be withheld
   for the misspecified link-specific experiment.

Complete machine-readable results are in `artifacts/fixed_geometry_monte_carlo.json`.
