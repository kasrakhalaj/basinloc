"""Small, shared reporting utilities; no estimator or solver decisions live here."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np


def objective_tolerance(reference: float) -> float:
    return 1e-5 * (1.0 + abs(reference))


def json_safe(value):
    """Strict JSON: missing/non-finite numerical results become null, not NaN."""
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False), encoding="utf-8")


def provenance(root: Path) -> dict:
    def git(*args):
        result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        return result.stdout.strip() if result.returncode == 0 else None
    # Include untracked experiment code, not just the patch against HEAD.
    paths = sorted({p for folder in ("src", "experiments", "tests")
                    for p in (root / folder).rglob("*.py")}
                   | {root / name for name in ("requirements.txt", "environment.yml",
                                               "environment-win64.lock.txt", "requirements-lock.txt", "pytest.ini")
                      if (root / name).exists()})
    hashes = {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
        "git_diff": git("diff", "HEAD", "--", "src", "experiments", "tests", "requirements.txt", "environment.yml"),
        "source_sha256": hashes,
        "source_bundle_sha256": sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "thread_environment": {name: os.environ.get(name) for name in
                               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions() if d.metadata["Name"])),
    }


def snapshot_sources(root: Path, out_dir: Path) -> dict:
    info = provenance(root)
    for name in info["source_sha256"]:
        dest = out_dir / "source_snapshot" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = (root / name).read_bytes()
        if sha256(data).hexdigest() != info["source_sha256"][name]:
            raise RuntimeError("source changed while capturing provenance; restart the run")
        dest.write_bytes(data)
    return info


def bias_covariance(estimates: np.ndarray, truth: np.ndarray) -> dict:
    """Empirical fixed-geometry decomposition, population normalization (1/N).

    This identity is exact for the sample, not a claim that the estimated bias is
    significantly different from zero. Do not pool different true positions here.
    """
    estimates, truth = np.asarray(estimates, float), np.asarray(truth, float)
    if estimates.ndim != 2 or estimates.shape[1] != 2 or truth.shape != (2,):
        raise ValueError("expected finite (N,2) estimates and one (2,) true position")
    if not len(estimates) or not np.all(np.isfinite(estimates)) or not np.all(np.isfinite(truth)):
        raise ValueError("bias decomposition requires non-empty finite estimates")
    bias = estimates.mean(axis=0) - truth
    centered = estimates - estimates.mean(axis=0)
    covariance = centered.T @ centered / len(estimates)
    mse = float(np.mean(np.sum((estimates - truth)**2, axis=1)))
    return {"n": len(estimates), "bias_vector_m": bias, "bias_norm_m": float(np.linalg.norm(bias)),
            "covariance_m2": covariance, "trace_covariance_m2": float(np.trace(covariance)),
            "bias_squared_m2": float(bias @ bias), "mse_m2": mse,
            "decomposition_residual_m2": mse - float(np.trace(covariance) + bias @ bias),
            "covariance_normalization": "1/N for exact empirical MSE decomposition"}


def paired_rmse_bootstrap(a, b, *, seed: int = 0, n_boot: int = 2000) -> dict:
    """Paired scene bootstrap CI for RMSE(a)-RMSE(b); no equivalence test."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1 or not len(a) or not np.all(np.isfinite([a, b])):
        raise ValueError("paired bootstrap requires equal non-empty finite vectors")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(a), len(a))
        draws[i] = np.sqrt(np.mean(a[idx]**2)) - np.sqrt(np.mean(b[idx]**2))
    return {"n_pairs": len(a), "delta_rmse_m": float(np.sqrt(np.mean(a**2)) - np.sqrt(np.mean(b**2))),
            "ci_low_m": float(np.percentile(draws, 2.5)) if len(a) > 1 else None,
            "ci_high_m": float(np.percentile(draws, 97.5)) if len(a) > 1 else None,
            "bootstrap_unit": "paired scene", "bootstrap_replicates": n_boot}
