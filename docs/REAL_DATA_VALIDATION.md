# Real-data validation report

## Design

The LoRa experiment uses 95 spatially dispersed calibration positions and 285
disjoint evaluation positions. A physical coordinate can occur in only one arm.
Calibration jointly estimates one path-loss slope and six anchor intercepts; the
intercepts are represented as global `P0` plus zero-mean anchor offsets. Evaluation
starts from the bias-corrected transformed-LS initializer and uses the same room
bounds, evaluation records, and objective accounting for every likelihood.

The fitted calibration was:

- `P0 = -32.389 dBm` with standard error `1.080 dB`;
- `beta = 2.1257` with standard error `0.0775`;
- anchor offsets from `-1.330` to `+1.742 dB`;
- anchor residual standard deviations from `5.615` to `7.019 dB`.

These are calibration estimates, not physical constants. In particular, `P0` is a
reference received power incorporating transmitter, antenna, and device effects.

## Held-out LoRa results

| model | median (m) | P90 (m) | P95 (m) | 95% coverage | failures | mean evals |
|---|---:|---:|---:|---:|---:|---:|
| iid Gaussian | 7.547 | 16.438 | 18.040 | 84.6% | 0% | 13.95 |
| anchor offsets + heteroscedasticity | 7.165 | 16.603 | 18.081 | 83.9% | 0% | 13.87 |
| correlated Gaussian | 7.356 | 16.518 | 18.194 | 82.1% | 0% | 13.72 |
| mixture + MAP `P0,beta` | 7.068 | 16.534 | 18.047 | 84.9% | 0% | 13.74 |

The apparent improvements are not yet statistically secure. Paired mean-error
differences relative to iid Gaussian, with physical-region cluster bootstrap 95%
intervals, are:

- offsets + heteroscedasticity: `-0.189 m`, CI `[-0.428, +0.031]`;
- correlation: `-0.085 m`, CI `[-0.419, +0.264]`;
- mixture + MAP: `-0.138 m`, CI `[-0.306, +0.045]`.

All intervals cross zero. The defensible conclusion is therefore **no demonstrated
mean-error improvement on this split**, despite small median changes. The 95% ellipse
coverage of only 82–85% is more important: the nominal likelihoods are overconfident
or spatially misspecified. Geometry stratification behaves sensibly for the baseline:
median error rises from `5.79 m` (easy) to `7.82 m` (medium) and `7.95 m` (hard).

Boundary hits remain frequent (about 38–40%) even after adding a margin beyond the
observed coordinate extrema. They should be inspected spatially; this can mean weak
RSS geometry pushes solutions outward, not merely that the optimizer failed.

## Mixture result and BLE limitation

EM calibration drove the nominal negative NLOS component mean to `0 dB` on LoRa.
On BLE, after per-beacon median centering, the mixture also drove its bias to `0 dB`
and had worse BIC (`1295.3`) than a single Gaussian (`1279.1`). Thus these aggregated
residuals do not support a directional two-population NLOS claim. The likelihood is
implemented and gradient-tested, but it should be retained as a preregistered model,
not advertised as the winner.

UJALoc contains raw RSS packets for 28 points and eight beacons, but its archive does
not provide a numeric coordinate table or trustworthy metre scale. The project
therefore validates its RSS distribution there and explicitly refuses to report a
fake metric localization error from digitized pixels. A numeric coordinate manifest
from the authors would unlock the full BLE localization benchmark.

## Reproduction

```powershell
python experiments/real_data_validation.py
python experiments/global_start_study_v2.py --quick
python -m pytest -q
```

Machine-readable complete results are in `experiments/real_data_results.json`.
