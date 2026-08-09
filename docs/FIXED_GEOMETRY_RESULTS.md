# Fixed-geometry Monte Carlo and NLOS results

## Reproducibility record

- generating commit: `64875a3fb442b72fc61580e1db01448b82316a65`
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

![Cumulative RMSE versus CRLB](../artifacts/fixed_geometry_rmse_crlb.svg)

## Boundary regimes are separate

Mode 2 hit the `P0` boundary in 71.0% of trials, the `beta` boundary in 1.0%, and a
position boundary in 1.67%. Its free augmented CRLB therefore must not be presented as
the bound for one homogeneous regular ensemble. The high `P0` rate is itself a major
identifiability finding.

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
