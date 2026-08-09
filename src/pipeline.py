"""Legacy candidate -> screen -> K-means -> IPOPT pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .candidates import (
    DEFAULT_N_CANDIDATES,
    DEFAULT_N_SURVIVORS,
    CandidateSet,
    generate_candidates,
    prescreen,
)
from .clustering import (
    DEFAULT_K,
    BasinCheck,
    ClusterResult,
    KSelection,
    check_basin_consistency,
    cluster_candidates,
    polish,
)
from .crlb import CrlbResult, range_crlb, rssi_crlb
from .geometry import DEFAULT_GEO, GeoConfig
from .metrics import MonteCarloEfficiency, monte_carlo_efficiency
from .profiling import profile_nuisance_at_position
from .propagation import MeasurementConfig
from .solver import SolveResult, SolverConfig

#: Status code carried by the synthetic :class:`SolveResult` objects produced when
#: ``polish_centroids=False``. Negative and distinct from every IPOPT status, so an
#: unpolished result can never be mistaken for a converged solve.
UNPOLISHED_STATUS = -99


def _as_unpolished(
    centroids: np.ndarray,
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas_cfg: MeasurementConfig,
) -> list[SolveResult]:
    """Represent raw centroids as non-converged results for the ablation."""
    profiles = [
        profile_nuisance_at_position(c, z, anchors, cfg, meas_cfg)
        for c in centroids
    ]
    return [
        SolveResult(
            position=np.asarray(c, dtype=float),
            objective=float(profile.objective),
            converged=False,
            status=UNPOLISHED_STATUS,
            status_msg="unpolished centroid (polish_centroids=False)",
            params=profile.params,
            mode=cfg.mode,
            x0=np.asarray(c, dtype=float),
            n_iter=0,
        )
        for c, profile in zip(centroids, profiles)
    ]


@dataclass(frozen=True)
class PipelineResult:
    """Intermediate and final outputs from one pipeline run."""

    cfg: SolverConfig
    candidates: CandidateSet
    clusters: ClusterResult
    basin_checks: list[BasinCheck]
    final_solutions: list[SolveResult]
    polished: bool
    crlb: CrlbResult
    p_true: np.ndarray
    z: np.ndarray
    anchors: np.ndarray
    seed: int | None = None
    notes: tuple[str, ...] = ()
    mc: MonteCarloEfficiency | None = None

    # -- Convenience accessors --------------------------------------------------

    @property
    def best_solution(self) -> SolveResult:
        """The final solution with the lowest objective - the pipeline's answer."""
        if not self.final_solutions:
            raise ValueError("this run produced no final solutions")
        return min(self.final_solutions, key=lambda s: s.objective)

    @property
    def best_error_m(self) -> float:
        """Position error of the best final solution, metres."""
        return float(np.linalg.norm(self.best_solution.position - self.p_true))

    @property
    def final_positions(self) -> np.ndarray:
        """Final estimated positions, shape ``(k, 2)``."""
        return np.atleast_2d(np.array([s.position for s in self.final_solutions]))

    @property
    def basin_check_ran(self) -> bool:
        """True when the basin diagnostic actually executed for this run."""
        return any(c.n_probes > 0 for c in self.basin_checks)

    @property
    def all_basins_consistent(self) -> bool:
        """True when every cluster passed its basin-of-attraction check.

        Note this is also ``True`` when nothing was checked - every cluster a
        singleton, or the diagnostic disabled. Pair it with :attr:`basin_check_ran`
        before reporting it as evidence; "no cluster failed" and "no cluster was
        tested" are different claims.
        """
        return all(c.consistent for c in self.basin_checks)


def run_pipeline(
    z: np.ndarray,
    anchors: np.ndarray,
    cfg: SolverConfig,
    meas_cfg: MeasurementConfig,
    p_true: np.ndarray,
    *,
    n_candidates: int = DEFAULT_N_CANDIDATES,
    n_survivors: int = DEFAULT_N_SURVIVORS,
    k: KSelection = DEFAULT_K,
    polish_centroids: bool = True,
    seed: int | None = None,
    points: np.ndarray | None = None,
    run_basin_check: bool = True,
    mc_trials: int = 0,
) -> PipelineResult:
    """Run sampling, screening, clustering, polishing, diagnostics, and CRLB."""
    # Stage 1+2: generate and screen.
    cand = prescreen(
        z, anchors, cfg, meas_cfg,
        n_candidates=n_candidates,
        n_survivors=n_survivors,
        geo=cfg.geo,
        seed=seed,
        points=points,
    )

    # Stage 3: cluster the survivors.
    clusters = cluster_candidates(cand.survivors, k=k, seed=seed)

    notes: list[str] = []

    # Stage 5: polish. Run *before* the basin check, which reuses these solutions as
    # its per-cluster reference rather than paying for them twice.
    if polish_centroids:
        final_solutions = polish(clusters.centroids, z, anchors, cfg, meas_cfg)
    else:
        final_solutions = _as_unpolished(clusters.centroids, z, anchors, cfg, meas_cfg)
        notes.append(
            "polish_centroids=False: final positions are raw cluster centroids, not "
            "converged optima"
        )

    # Stage 4: verify basins (diagnostic only, never a gate).
    do_check = run_basin_check and polish_centroids
    if do_check:
        basin_checks = check_basin_consistency(
            cand.survivors,
            clusters,
            final_solutions,
            z,
            anchors,
            cfg,
            meas_cfg,
        )
    else:
        reason = (
            "needs polished centroids"
            if (run_basin_check and not polish_centroids)
            else "disabled"
        )
        basin_checks = [
            BasinCheck(
                cluster_id=cid,
                consistent=True,
                n_probes=0,
                max_deviation_m=0.0,
                skipped_reason=reason,
            )
            for cid in range(clusters.k)
        ]
        if run_basin_check and not polish_centroids:
            notes.append(
                "basin check skipped: it needs polished centroid solutions as its "
                "reference"
            )
        elif not run_basin_check:
            notes.append("run_basin_check=False: basin checks are vacuous")

    # Stage 6: the CRLB at the true position, augmented when the mode estimates a
    # nuisance parameter jointly.
    if cfg.uses_rssi:
        crlb = rssi_crlb(
            p_true, anchors,
            sigma_db=meas_cfg.rssi.sigma_db,
            beta=cfg.beta_nominal,
            joint_p0_beta=cfg.estimates_nuisance,
        )
    else:
        crlb = range_crlb(
            p_true, anchors,
            sigma_d_m=meas_cfg.range_.sigma_d_m,
            joint_bias=cfg.estimates_nuisance,
        )

    # Stage 7 (optional): the ensemble benchmark. Seeded off the run seed but offset,
    # so the MC noise draws are reproducible yet independent of the draw that produced
    # ``z`` - reusing the same stream would correlate the benchmark with this trial.
    mc = None
    if mc_trials > 0:
        mc = monte_carlo_efficiency(
            p_true, anchors, cfg, meas_cfg,
            n_trials=mc_trials,
            seed=None if seed is None else seed + 10_000,
            crlb_rmse_bound_m=crlb.rmse_bound_m,
        )

    return PipelineResult(
        cfg=cfg,
        candidates=cand,
        clusters=clusters,
        basin_checks=basin_checks,
        final_solutions=final_solutions,
        polished=polish_centroids,
        crlb=crlb,
        p_true=np.asarray(p_true, dtype=float),
        z=np.asarray(z, dtype=float),
        anchors=np.asarray(anchors, dtype=float),
        seed=seed,
        notes=tuple(notes),
        mc=mc,
    )


def run_all_modes(
    z_by_mode: dict[int, np.ndarray],
    anchors: np.ndarray,
    meas_cfg: MeasurementConfig,
    p_true: np.ndarray,
    *,
    geo: GeoConfig | None = None,
    modes: tuple[int, ...] | None = None,
    seed: int | None = None,
    points: np.ndarray | None = None,
    p0_nominal_dbm: float | None = None,
    beta_nominal: float | None = None,
    **pipeline_kwargs: Any,
) -> list[PipelineResult]:
    """Run selected modes on one shared candidate set."""
    geo = geo or DEFAULT_GEO
    p0_nom = meas_cfg.rssi.p0_dbm if p0_nominal_dbm is None else p0_nominal_dbm
    beta_nom = meas_cfg.rssi.beta if beta_nominal is None else beta_nominal
    modes = modes or tuple(sorted(z_by_mode))
    if any(m not in z_by_mode for m in modes):
        raise ValueError(f"z_by_mode must contain every mode in {modes}")

    n_candidates = pipeline_kwargs.pop("n_candidates", DEFAULT_N_CANDIDATES)
    if points is None:
        points = generate_candidates(n_candidates, geo, seed=seed)

    results = [
        run_pipeline(
            z_by_mode[m],
            anchors,
            SolverConfig(
                mode=m, geo=geo,
                p0_nominal_dbm=p0_nom,
                beta_nominal=beta_nom,
            ),
            meas_cfg,
            p_true,
            seed=seed,
            points=points,
            **pipeline_kwargs,
        )
        for m in modes
    ]
    return results
