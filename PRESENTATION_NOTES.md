# Basinloc — Presentation Notes

## Project: 4-mode localization via IPOPT, validated against CRLB

### Measurement Models
- **RSSI**: `RSSI_i = P0 - 10β·log10(d_i/d0) + noise_i`, noise ~ N(0, σ_db²), σ_db=6 dB
- **Range**: `z_i = d_i + b + noise_i`, noise ~ N(0, σ_d²), σ_d=30 m, b = NLOS bias

### The 4 modes (cross of {RSSI, Range} × {unconstrained, constrained})

| Mode | Data | Variables | Bounds | Nuisance |
|------|------|-----------|--------|----------|
| 1 | RSSI | x, y | None | P0, β fixed at nominal |
| 2 | RSSI | x, y, P0, β | Geo box + P0∈[-45,-15], β∈[2.5,4.5] | P0, β estimated |
| 3 | Range | x, y | None | b fixed at 0 |
| 4 | Range | x, y, b | Geo box + b∈[0,50] | b estimated |

**"Constrained" = nuisance params are decision variables with box bounds. NOT algebraic constraints.**

### Key insight: NLOS contrast
```
b_true = 40m means every range measurement has +40m systematic offset

Mode 3 (b=0):     error=19.4m  ← absorbs bias as position error
Mode 4 (b est.):  error=8.3m   ← estimates b̂=24.9, removes most of the bias
```

### Why the CRLB is ~2km for RSSI but ~20m for Range
- RSSI: 6 dB shadowing at 8 km range → position uncertainty ~ 8km×0.46 ≈ 3.7km per anchor
- Range: 30 m noise with 10 well-placed anchors → ~20 m CRLB
- **Don't compare RSSI vs Range** on accuracy — compare 1 vs 2, and 3 vs 4

### Why CRLB can be HIGHER than achieved error (modes 1,2)
- CRLB bounds **E[error²] over many trials**, not single-trial error
- Seed 7 was a "lucky" draw — single error(398m) < CRLB(1951m) is fine
- Multistart best-of-N selection creates a **biased** estimator with lower variance than unbiased CRLB

### The scaling fix (critical!)
```python
# Maps all variables to [-1, 1]: theta_scaled = (theta_real - center) / scale
# Position: scale = geo_extent/2 ≈ 5000m → gradient O(1) instead of O(1e-4)
# Without scaling: 1e-4 steps on 1000m scale → IPOPT crawls
# With scaling: 18 iterations, 0.033 seconds, "Optimal Solution Found"
```

### 2 code changes (commits)
1. **tol=1e-6** (was 1e-8) — L-BFGS Hessian can't drive KKT error to 1e-8 in flat valleys
2. **Affine scaling** to [-1,1] — the single biggest accuracy improvement

### Environment gotchas
- Must: `conda activate basinloc` (ipopt-3.dll delay-loaded, needs Library/bin on PATH)
- `SKLEARN_ALLOW_MKL_VCOMP` env var doesn't exist in sklearn 1.9.0 → monkey-patched in `src/clustering.py`

### For presentation: run these
```bash
python -m pytest tests/ -q           # 99 passed
python example.py --b-true 40 --k auto  # produces the 4-mode table
```

### Git state
- Remote: https://github.com/kasrakhalaj/basinloc.git
- Commits: 2 (cb542ce initial, 88d50df fixes)
