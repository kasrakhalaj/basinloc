"""The MLSL-style pipeline: candidates -> prescreen -> cluster -> polish.

Wires the cheap half (:mod:`src.candidates`) and the expensive half
(:mod:`src.clustering`) into one call. A single :class:`PipelineResult` carries
everything the app and the report need, from the faint raw 50 points on the map down
to the per-cluster basin flags.

Stage structure (Rinnooy Kan & Timmer 1987):

1. **Sample** 50 candidate starting points by Latin Hypercube Sampling over the box.
2. **Screen** them with one raw-objective evaluation each and keep the 30 best.
3. **Cluster** the survivors with K-means (k=3 by default) into candidate basins.
4. **Verify** each cluster is really one basin (diagnostic only, see
   :func:`src.clustering.check_basin_consistency`).
5. **Polish** - run IPOPT once per centroid, so the final answers are converged
   stationary points of the objective rather than raw cluster means.
6. **Bound** - evaluate the CRLB at the true position, which is what the final error
   is judged against.

The pipeline deliberately knows nothing about the geometry or the measurements: it
receives ``z``, ``anchors``, the mode config and the noise config, and returns a
self-contained result bundle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .candidates import (
    DEFAULT_N_CANDIDATES,
    DEFAULT_N_SURVIVORS,
    CandidateSet,
    evaluate_costs,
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
    """Wrap raw centroids as :class:`SolveResult` for the clustering-only ablation.

    The ablation asks "how much does centroid refinement actually buy?", which is only
    answerable if both arms are scored identically. Rather than returning a different
    shape and forcing every caller to branch, the unpolished arm returns the same type
    with ``converged=False`` and the centroid's *raw* objective, so the comparison
    table, the error metrics and the map all work unchanged.
    """
    costs = evaluate_costs(centroids, z, anchors, cfg, meas_cfg)
    return [
        SolveResult(
            position=np.asarray(c, dtype=float),
            objective=float(cost),
            converged=False,
            status=UNPOLISHED_STATUS,
            status_msg="unpolished centroid (polish_centroids=False)",
            params={},
            mode=cfg.mode,
            x0=np.asarray(c, dtype=float),
            n_iter=0,
        )
        for c, cost in zip(centroids, costs)
    ]


@dataclass(frozen=True)
class PipelineResult:
    """Everything produced by one pipeline run, for the map and the report.

    Attributes
    ----------
    cfg:
        The mode configuration this run used.
    candidates:
        All generated candidates, all raw costs, and the survivor indices.
    clusters:
        K-means partition of the survivors.
    basin_checks:
        One :class:`BasinCheck` per cluster. Vacuous when the check was skipped.
    final_solutions:
        The committed final estimates, one per cluster. With ``polished=True`` these
        are genuine IPOPT solves started from the centroids. With ``polished=False``
        (the clustering-only ablation) they are the raw centroids wrapped in the same
        type, carrying status :data:`UNPOLISHED_STATUS` and their raw objective value,
        so both arms of the ablation are scored by exactly the same code.
    polished:
        Whether centroid refinement ran. Read this before drawing conclusions from
        ``final_solutions``.
    crlb:
        CRLB evaluated at ``p_true`` for this mode (augmented for constrained modes).
    p_true:
        Ground truth the run was scored against.
    z:
        The measurement vector the run consumed.
    anchors:
        The anchor layout.
    notes:
        Any caveats attached to this run (ablation flags, skipped diagnostics).
    mc:
        Ensemble efficiency benchmark over repeated noise draws, or ``None`` when the
        run did not request one. This - not :attr:`best_error_m` - is the quantity the
        CRLB bounds, so any efficiency claim should cite ``mc.efficiency``.
    """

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
    """Run the full multistart pipeline for one mode.

    Parameters
    ----------
    z, anchors, cfg, meas_cfg:
        As in :func:`src.candidates.prescreen`.
    p_true:
        Ground-truth position, used to score the result and to evaluate the CRLB.
    n_candidates, n_survivors:
        Sampling budget and prescreen keep-count.
    k:
        Cluster count for K-means, or ``"auto"`` (silhouette over
        :data:`src.clustering.AUTO_K_RANGE`).
    polish_centroids:
        ``True`` (default): re-solve IPOPT from each centroid - the committed design,
        and the source of all headline results. ``False``: skip refinement entirely
        and report the raw cluster centroids, for the report's clustering-only
        ablation. The ablation arm returns the same result type (see
        :func:`_as_unpolished`) so both arms are scored by identical code.
    seed:
        Seed for the LHS draw and K-means, for reproducibility.
    points:
        Pre-generated candidates, bypassing LHS. Passed through to
        :func:`src.candidates.prescreen`; used by tests and the app to compare all
        four modes on the *same* candidate set.
    run_basin_check:
        ``False`` disables the per-cluster IPOPT probes. The check costs up to
        ``2 * k`` extra solves, which is worth skipping in Monte Carlo loops. It is
        also skipped automatically when ``polish_centroids=False``, since without a
        converged centroid solution there is nothing to compare the probes against.
    mc_trials:
        When positive, additionally run :func:`src.metrics.monte_carlo_efficiency` with
        this many noise redraws and attach it as :attr:`PipelineResult.mc`. Costs
        ``mc_trials`` extra solves, hence off by default - but any *efficiency* claim
        needs it, because the CRLB bounds an ensemble RMSE and not one draw's error.

    Returns
    -------
    :class:`PipelineResult` with the full bundle.
    """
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
            joint_p0_beta=cfg.is_constrained,
        )
    else:
        crlb = range_crlb(
            p_true, anchors,
            sigma_d_m=meas_cfg.range_.sigma_d_m,
            joint_bias=cfg.is_constrained,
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
    """Run every mode against its own measurements on a *shared* candidate set.

    The measurements differ per mode (RSSI for modes 1-2, range for modes 3-4), but
    the candidate *positions* are drawn once and shared, so the four runs differ only
    in mode, not in sampling luck. This is how the app and the CLI produce their
    four-mode comparison tables.

    Parameters
    ----------
    z_by_mode:
        ``{mode: measurement_vector}`` - one entry per mode to run.
    anchors, meas_cfg, p_true:
        As in :func:`run_pipeline`.
    geo:
        Box for the LHS draw; defaults to ``DEFAULT_GEO``. Modes share it because they
        share the candidate set.
    modes:
        Which modes to run. Defaults to ``tuple(sorted(z_by_mode))``.
    points:
        Pre-generated shared candidates; generated once if omitted.
    p0_nominal_dbm, beta_nominal:
        The propagation parameters the *solver* assumes: held fixed in mode 1, used as
        the initial guess in mode 2, and used to evaluate the RSSI CRLB. Both default
        to the corresponding **true** values in ``meas_cfg``, which is what makes mode 1
        correctly specified and makes its position-only CRLB the right bound for it.

        Passing a value that differs from ``meas_cfg`` deliberately misspecifies the
        RSSI modes, which is a legitimate experiment - but it must be explicit. Before
        these arguments existed the nominals silently fell back to the module defaults
        (``beta=3``, ``P0=-30 dBm``) regardless of the channel actually simulated, so
        any caller sweeping ``beta`` generated data at one exponent and solved at
        another without saying so.
    pipeline_kwargs:
        Forwarded to :func:`run_pipeline` (``n_survivors``, ``k``,
        ``polish_centroids``, ``run_basin_check``, ...).
    """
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
