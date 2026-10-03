"""Sparse recovery backends and their explicit dispatcher."""
from __future__ import annotations

import numpy as np
from .multisource_model import MultiSourceConfig, SparseRecoveryResult


def sparse_recovery_fista(
    observed: np.ndarray,
    dictionary: np.ndarray,
    lam: float,
    max_iter: int = 2500,
    tol: float = 1e-8,
    coefficient_scale: float = 1.0,
) -> np.ndarray:
    """Solve a non-negative L1 sparse-recovery surrogate with FISTA.

    The paper uses BCS after introducing its relaxed sparse objective.  This compact
    surrogate minimizes a squared-L2 variant with a non-negative L1 penalty.  To keep
    the numerical scale stable *without changing relative penalties across grid atoms*,
    the observation and the entire dictionary are scaled by one common scalar and the
    coefficients are represented in one common physical scale.  Unlike the previous
    implementation, no column-by-column normalization is used.
    """
    r = np.asarray(observed, dtype=float).reshape(-1)
    A = np.atleast_2d(np.asarray(dictionary, dtype=float))
    if A.shape[0] != len(r):
        raise ValueError("dictionary row count must equal number of observations")
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(r)) or np.any(r < 0):
        raise ValueError("sparse recovery inputs must be finite and RSS must be non-negative")
    if coefficient_scale <= 0 or not np.isfinite(coefficient_scale):
        raise ValueError("coefficient_scale must be finite and positive")

    # One global scaling preserves the relative geometry of dictionary columns.
    # q is dimensionless and s = coefficient_scale*q remains in physical power units.
    r_norm = max(float(np.linalg.norm(r)), 1e-15)
    B = A * (float(coefficient_scale) / r_norm)
    y_obs = r / r_norm

    # Frobenius norm is a safe upper bound on the spectral norm, therefore this is a
    # conservative Lipschitz constant for grad ||y-Bq||_2^2.
    L = max(2.0 * float(np.sum(B * B)), 1e-12)
    threshold = float(lam) / L
    x = np.zeros(B.shape[1], dtype=float)
    y = x.copy()
    t = 1.0
    Bt = B.T
    for _ in range(max_iter):
        grad = 2.0 * (Bt @ (B @ y - y_obs))
        x_new = np.maximum(0.0, y - grad / L - threshold)
        denom = max(1.0, float(np.linalg.norm(x)))
        if np.linalg.norm(x_new - x) / denom < tol:
            x = x_new
            break
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = x_new + ((t - 1.0) / t_new) * (x_new - x)
        x, t = x_new, t_new
    return x * float(coefficient_scale)


def sparse_recovery_bcs_fast_rvm(
    observed: np.ndarray,
    dictionary: np.ndarray,
    *,
    max_iter: int = 10000,
    tol: float = 1e-8,
    coefficient_scale: float = 1.0,
    initial_noise_fraction: float = 1e-2,
) -> SparseRecoveryResult:
    """Reference-semantics port of Ji/Xue/Carin ``BCS_fast_rvm.m``.

    The target localization paper explicitly says that its sparse stage adopts BCS.
    This routine follows Shihao Ji's public MATLAB reference implementation:

    * initialize the first relevance vector from ``(Phi.T @ t)^2 / ||phi_j||^2``;
    * keep the supplied noise variance fixed during sequential basis selection;
    * use the Tipping--Faul add/re-estimate/delete marginal-likelihood formulas;
    * stop with the MATLAB code's relative marginal-likelihood criterion;
    * return the signed posterior mean on the full, zero-padded grid support.

    ``initial_noise_fraction=1e-2`` corresponds to the reference recommendation
    ``sigma2 = std(t)^2 / 1e2`` for noisy/non-exactly-sparse data. NumPy uses
    ``ddof=1`` because MATLAB ``std(t)`` is normalized by N-1 by default.

    ``coefficient_scale`` is retained only for API compatibility with older BasinLoc
    revisions. The reference algorithm is run on the raw dictionary and observations;
    no per-column normalization, global coefficient rescaling, or post-hoc positivity
    clipping is applied.
    """
    t = np.asarray(observed, dtype=float).reshape(-1)
    Phi = np.atleast_2d(np.asarray(dictionary, dtype=float))
    if Phi.shape[0] != len(t):
        raise ValueError("dictionary row count must equal number of observations")
    if not np.all(np.isfinite(Phi)) or not np.all(np.isfinite(t)):
        raise ValueError("BCS inputs must be finite")
    if coefficient_scale <= 0 or not np.isfinite(coefficient_scale):
        raise ValueError("coefficient_scale must be finite and positive")
    if max_iter <= 0 or tol <= 0:
        raise ValueError("max_iter and tol must be positive")
    if not 0.0 < initial_noise_fraction < 1.0:
        raise ValueError("initial_noise_fraction must be in (0,1)")

    n_obs, n_basis = Phi.shape
    if n_obs < 2:
        raise ValueError("BCS_fast_rvm requires at least two observations")

    phi2 = np.sum(Phi * Phi, axis=0)
    usable = phi2 > np.finfo(float).tiny
    if not np.any(usable):
        zeros = np.zeros(n_basis, dtype=float)
        return SparseRecoveryResult(
            weights=zeros,
            solver="bcs_fast_rvm",
            iterations=0,
            residual_norm=float(np.linalg.norm(t)),
            active_count=0,
            signed_weights=zeros.copy(),
            active_indices=(),
            noise_variance=float("nan"),
        )

    sample_var = float(np.std(t, ddof=1) ** 2)
    sigma2 = max(float(initial_noise_fraction) * sample_var, np.finfo(float).tiny)
    phit = Phi.T @ t
    ratio = np.full(n_basis, -np.inf, dtype=float)
    ratio[usable] = (phit[usable] ** 2) / phi2[usable]
    first = int(np.argmax(ratio))
    max_ratio = float(ratio[first])

    if not np.isfinite(max_ratio) or max_ratio <= sigma2:
        raise RuntimeError(
            "BCS_fast_rvm reference initialization requires "
            "max((Phi.T t)^2/||phi||^2) > sigma2; reduce initial_noise_fraction"
        )

    # MATLAB reference initialization.
    index: list[int] = [first]
    alpha = np.array([phi2[first] / (max_ratio - sigma2)], dtype=float)
    phi = Phi[:, [first]].copy()
    hessian = float(alpha[0] + phi2[first] / sigma2)
    Sig = np.array([[1.0 / hessian]], dtype=float)
    mu = np.array([Sig[0, 0] * phit[first] / sigma2], dtype=float)
    left = (Phi.T @ phi[:, 0]) / sigma2
    S = phi2 / sigma2 - Sig[0, 0] * left * left
    Q = phit / sigma2 - Sig[0, 0] * phit[first] / sigma2 * left

    ml_history: list[float] = []
    iterations = 0
    tiny = np.finfo(float).tiny

    for count in range(1, max_iter + 1):
        iterations = count
        active_idx = np.asarray(index, dtype=int)
        s_vec = S.copy()
        q_vec = Q.copy()

        denom = alpha - S[active_idx]
        if np.any(np.abs(denom) <= tiny):
            raise RuntimeError("BCS_fast_rvm encountered singular alpha-S")

        s_vec[active_idx] = alpha * S[active_idx] / denom
        q_vec[active_idx] = alpha * Q[active_idx] / denom
        theta = q_vec * q_vec - s_vec

        ml = np.full(n_basis, -np.inf, dtype=float)
        positive_theta = np.flatnonzero(theta > 0.0)
        position = {basis: pos for pos, basis in enumerate(index)}

        # Re-estimate active bases with theta > 0.
        ire = np.asarray([j for j in positive_theta if j in position], dtype=int)
        if ire.size:
            which = np.asarray([position[int(j)] for j in ire], dtype=int)
            Alpha = s_vec[ire] ** 2 / theta[ire]
            delta = (alpha[which] - Alpha) / (Alpha * alpha[which])
            arg = 1.0 + S[ire] * delta
            valid = arg > 0.0
            values = np.full(ire.size, -np.inf, dtype=float)
            values[valid] = (
                Q[ire[valid]] ** 2 * delta[valid] / arg[valid]
                - np.log(arg[valid])
            )
            ml[ire] = values

        # Add inactive bases with theta > 0.
        iad = np.asarray([j for j in positive_theta if j not in position], dtype=int)
        if iad.size:
            valid = (S[iad] > 0.0) & (Q[iad] != 0.0)
            values = np.full(iad.size, -np.inf, dtype=float)
            ii = iad[valid]
            values[valid] = (
                (Q[ii] ** 2 - S[ii]) / S[ii]
                + np.log(S[ii] / (Q[ii] ** 2))
            )
            ml[iad] = values

        # Delete active bases with theta <= 0.
        nonpositive_theta = np.flatnonzero(theta <= 0.0)
        ide = np.asarray([j for j in nonpositive_theta if j in position], dtype=int)
        if ide.size:
            which = np.asarray([position[int(j)] for j in ide], dtype=int)
            arg = 1.0 - S[ide] / alpha[which]
            valid = (arg > 0.0) & ((S[ide] - alpha[which]) != 0.0)
            values = np.full(ide.size, -np.inf, dtype=float)
            values[valid] = (
                Q[ide[valid]] ** 2
                / (S[ide[valid]] - alpha[which[valid]])
                - np.log(arg[valid])
            )
            ml[ide] = values

        chosen = int(np.argmax(ml))
        best_ml = float(ml[chosen])
        if not np.isfinite(best_ml):
            break

        ml_history.append(best_ml)
        if (
            count > 2
            and len(ml_history) >= 2
            and abs(ml_history[-1] - ml_history[-2])
            < abs(ml_history[-1] - ml_history[0]) * tol
        ):
            break

        which = position.get(chosen)
        if theta[chosen] > 0.0:
            Alpha = float(s_vec[chosen] ** 2 / theta[chosen])

            if which is not None:  # re-estimate
                Sigii = float(Sig[which, which])
                mui = float(mu[which])
                Sigi = Sig[:, which].copy()
                delta = Alpha - float(alpha[which])
                kappa = delta / (1.0 + Sigii * delta)
                mu = mu - kappa * mui * Sigi
                Sig = Sig - kappa * np.outer(Sigi, Sigi)
                comm = (Phi.T @ (phi @ Sigi)) / sigma2
                S = S + kappa * comm * comm
                Q = Q + kappa * mui * comm
                alpha[which] = Alpha

            else:  # add
                phii = Phi[:, chosen]
                Sigii = 1.0 / (Alpha + S[chosen])
                mui = Sigii * Q[chosen]
                comm1 = (Sig @ (phi.T @ phii)) / sigma2
                ei = phii - phi @ comm1
                off = -Sigii * comm1
                Sig = np.block([
                    [Sig + Sigii * np.outer(comm1, comm1), off[:, None]],
                    [off[None, :], np.array([[Sigii]])],
                ])
                mu = np.concatenate([mu - mui * comm1, [mui]])
                comm2 = (Phi.T @ ei) / sigma2
                S = S - Sigii * comm2 * comm2
                Q = Q - mui * comm2
                index.append(chosen)
                alpha = np.concatenate([alpha, [Alpha]])
                phi = np.column_stack([phi, phii])

        elif which is not None:  # delete
            if len(index) == 1:
                break
            Sigii = float(Sig[which, which])
            mui = float(mu[which])
            Sigi = Sig[:, which].copy()
            Sig = Sig - np.outer(Sigi, Sigi) / Sigii
            Sig = np.delete(np.delete(Sig, which, axis=0), which, axis=1)
            mu = mu - (mui / Sigii) * Sigi
            mu = np.delete(mu, which)
            comm = (Phi.T @ (phi @ Sigi)) / sigma2
            S = S + comm * comm / Sigii
            Q = Q + (mui / Sigii) * comm
            index.pop(which)
            alpha = np.delete(alpha, which)
            phi = np.delete(phi, which, axis=1)

    full = np.zeros(n_basis, dtype=float)
    used = np.asarray(index, dtype=int)
    full[used] = mu

    residual = t - phi @ mu
    noise_denom = float(n_obs - len(index) + alpha @ np.diag(Sig))
    sigma2_reestimated = (
        float(np.dot(residual, residual)) / noise_denom
        if noise_denom > tiny
        else float("nan")
    )

    return SparseRecoveryResult(
        weights=full,
        solver="bcs_fast_rvm",
        iterations=iterations,
        residual_norm=float(np.linalg.norm(Phi @ full - t)),
        active_count=int(len(used)),
        signed_weights=full.copy(),
        active_indices=tuple(int(j) for j in used),
        noise_variance=sigma2_reestimated,
    )


def sparse_recovery_bcs_em(
    observed: np.ndarray,
    dictionary: np.ndarray,
    *,
    max_iter: int = 250,
    tol: float = 1e-6,
    coefficient_scale: float = 1.0,
    alpha_max: float = 1e12,
    damping: float = 0.35,
    initial_noise_fraction: float = 1e-2,
) -> SparseRecoveryResult:
    """ARD/BCS evidence updates following Ji, Xue & Carin (2008).

    The BCS paper gives the Gaussian posterior

    ``mu = Sigma Phi.T g / sigma^2`` and
    ``Sigma = (Phi.T Phi / sigma^2 + A)^-1``

    together with the Type-II/EM updates ``alpha_i = gamma_i/mu_i^2`` and a
    residual-based noise update.  This implementation evaluates the same posterior
    through the MxM dual covariance ``C = sigma^2 I + Phi A^-1 Phi.T`` so a 441-point
    grid does not require inverting a 441x441 matrix on every iteration.

    Important reproduction guardrail: the localization paper uses the *fast RVM* BCS
    implementation, whereas this routine uses the simpler simultaneous EM/ARD updates.
    It is therefore named ``bcs_em`` and must not be described as an exact port of
    ``BCS_fast_rvm``.  Because source powers are non-negative, the final posterior mean
    is projected to its positive part before Eq. (23); the signed posterior itself is
    still used during evidence learning.
    """
    y_raw = np.asarray(observed, dtype=float).reshape(-1)
    A_raw = np.atleast_2d(np.asarray(dictionary, dtype=float))
    if A_raw.shape[0] != len(y_raw):
        raise ValueError("dictionary row count must equal number of observations")
    if not np.all(np.isfinite(A_raw)) or not np.all(np.isfinite(y_raw)) or np.any(y_raw < 0):
        raise ValueError("BCS inputs must be finite and RSS must be non-negative")
    if coefficient_scale <= 0 or not np.isfinite(coefficient_scale):
        raise ValueError("coefficient_scale must be finite and positive")
    if max_iter <= 0 or tol <= 0:
        raise ValueError("max_iter and tol must be positive")
    if not 0.0 < damping <= 1.0:
        raise ValueError("damping must be in (0,1]")

    # One common scale only.  q is dimensionless and physical power is
    # s = coefficient_scale*q.  Unlike the old code, no atom gets its own scale.
    y_scale = max(float(np.linalg.norm(y_raw)), 1e-15)
    B = A_raw * (float(coefficient_scale) / y_scale)
    y = y_raw / y_scale
    m, n = B.shape

    # A neutral unit-variance ARD prior in q-space.  The noise initialization is a
    # small fraction of the normalized observation energy and is subsequently learned.
    alpha = np.ones(n, dtype=float)
    sigma2 = max(
        float(initial_noise_fraction) * float(np.dot(y, y)) / max(m, 1),
        1e-10,
    )
    mu = np.zeros(n, dtype=float)
    eye_m = np.eye(m, dtype=float)
    eps_mu2 = 1e-18
    iterations = 0

    for it in range(1, max_iter + 1):
        iterations = it
        inv_alpha = 1.0 / np.clip(alpha, 1e-18, alpha_max)
        C = sigma2 * eye_m + (B * inv_alpha[None, :]) @ B.T
        # Tiny trace-scaled jitter is numerical insurance, not an algorithmic prior.
        jitter = max(1e-14, 1e-12 * float(np.trace(C)) / max(m, 1))
        try:
            Cinv_y = np.linalg.solve(C + jitter * eye_m, y)
            Cinv_B = np.linalg.solve(C + jitter * eye_m, B)
        except np.linalg.LinAlgError:
            Cinv = np.linalg.pinv(C + jitter * eye_m, rcond=1e-12)
            Cinv_y = Cinv @ y
            Cinv_B = Cinv @ B

        mu_new = inv_alpha * (B.T @ Cinv_y)
        quad = np.sum(B * Cinv_B, axis=0)
        gamma = np.clip(inv_alpha * quad, 0.0, 1.0)

        alpha_target = gamma / np.maximum(mu_new * mu_new, eps_mu2)
        inactive = (gamma < 1e-10) & (np.abs(mu_new) < 1e-8)
        alpha_target[inactive] = alpha_max
        alpha_target = np.clip(alpha_target, 1e-12, alpha_max)

        residual = y - B @ mu_new
        denom = max(float(m) - float(np.sum(gamma)), 1.0)
        sigma2_target = max(float(np.dot(residual, residual)) / denom, 1e-12)

        # Log-space damping keeps positive hyperparameters stable when evidence
        # updates are aggressive on highly coherent localization dictionaries.
        log_alpha = (1.0 - damping) * np.log(alpha) + damping * np.log(alpha_target)
        alpha_new = np.clip(np.exp(log_alpha), 1e-12, alpha_max)
        sigma2_new = float(np.exp(
            (1.0 - damping) * np.log(max(sigma2, 1e-18))
            + damping * np.log(sigma2_target)
        ))

        rel_mu = float(np.linalg.norm(mu_new - mu) / max(1.0, np.linalg.norm(mu)))
        rel_alpha = float(
            np.max(np.abs(np.log(alpha_new) - np.log(alpha)))
        )
        rel_noise = abs(np.log(sigma2_new) - np.log(max(sigma2, 1e-18)))
        mu, alpha, sigma2 = mu_new, alpha_new, sigma2_new
        if rel_mu < tol and rel_alpha < max(10.0 * tol, 1e-5) and rel_noise < max(10.0 * tol, 1e-5):
            break

    signed_physical = mu * float(coefficient_scale)
    physical = np.maximum(signed_physical, 0.0)
    residual_norm = float(np.linalg.norm(A_raw @ physical - y_raw))
    active = int(np.count_nonzero(alpha < min(alpha_max * 1e-3, 1e9)))
    return SparseRecoveryResult(
        weights=physical,
        solver="bcs_em",
        iterations=iterations,
        residual_norm=residual_norm,
        active_count=active,
        signed_weights=signed_physical,
    )


def _run_sparse_recovery(
    observed: np.ndarray,
    dictionary: np.ndarray,
    cfg: MultiSourceConfig,
) -> SparseRecoveryResult:
    power_scale = 0.5 * (cfg.power_low_mw + cfg.power_high_mw)
    if cfg.sparse_method == "bcs_fast_rvm":
        return sparse_recovery_bcs_fast_rvm(
            observed,
            dictionary,
            max_iter=cfg.bcs_max_iter,
            tol=cfg.bcs_tol,
            coefficient_scale=power_scale,
            initial_noise_fraction=cfg.bcs_initial_noise_fraction,
        )
    if cfg.sparse_method == "bcs_em":
        return sparse_recovery_bcs_em(
            observed,
            dictionary,
            max_iter=cfg.bcs_max_iter,
            tol=cfg.bcs_tol,
            coefficient_scale=power_scale,
            alpha_max=cfg.bcs_alpha_max,
            damping=cfg.bcs_damping,
            initial_noise_fraction=cfg.bcs_initial_noise_fraction,
        )
    weights = sparse_recovery_fista(
        observed,
        dictionary,
        cfg.l1_lambda,
        cfg.fista_max_iter,
        cfg.fista_tol,
        coefficient_scale=power_scale,
    )
    return SparseRecoveryResult(
        weights=weights,
        solver="fista",
        iterations=cfg.fista_max_iter,
        residual_norm=float(np.linalg.norm(dictionary @ weights - np.asarray(observed, dtype=float))),
        active_count=int(np.count_nonzero(weights > max(1e-15, 1e-12 * float(np.max(weights))))),
    )
