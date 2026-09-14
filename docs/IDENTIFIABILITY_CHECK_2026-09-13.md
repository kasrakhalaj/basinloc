# Data-informed secondary check, frozen before fresh confirmation

Exploratory diagnosis on the old seed-5700911 validation set found 0/250, 1/250,
11/250 and 56/250 initial candidate failures across increasing quartiles of the
full F-W information condition number. Coordinates are scaled exactly as stated
in `experiments/multisource_mechanisms.py`: positions/2000, powers/3000, sigma/4.
This is a local surrogate-information diagnostic with nuisance parameters, not
an inequality-constrained CRLB. True parameters enter only this offline diagnostic.

Before inspecting the seed-7130904 replication, freeze log10-condition boundaries:
3.2856906992567247, 3.618981983409048, 4.044939337993793.
Use these fixed boundaries, not re-estimated replication quartiles. The first/last
bins extend to negative/positive infinity. Report failure counts, denominators,
Wilson intervals and highest-minus-lowest failure-rate difference with paired-scene
bootstrap uncertainty (scene resampling; bins are recomputed from fixed cutoffs).
This secondary, data-informed test is separate from the unchanged primary method
comparison. No causal or deployable-predictor claim; no further cutoff tuning.
If it fails to reproduce, report that outcome without changing the cutoffs.

Interpretation note added before fresh replication: the original failed-scene
median minimum eigenvalue is 4.68 versus 3.74 for successful scenes, while the
median maximum is about 153412 versus 12467. Thus the original condition-number
association must NOT be described as demonstrated loss of information in the
weakest direction. Report both spectral ends on both samples. Uneven information,
RSS dynamic range and the sparse model's noise assumptions remain possible
explanations requiring separate intervention; the frozen bin check is unchanged.
