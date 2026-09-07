# Corrected paired Mode-1 study

100 scenes; 76200 actual local solves.

See summary.csv for policy RMSE including declared fallbacks, success-conditional RMSE, tail and failure rates. paired_comparison.csv gives paired-scene bootstrap intervals; intervals crossing zero do not establish equivalence.

The regular CRLB is not a bound for the biased ROI-constrained estimator. Best-of-N does not certify global optimality. Raw Hu and ROI-projected Hu are different estimators. Per-start traces and source snapshots accompany every run.
