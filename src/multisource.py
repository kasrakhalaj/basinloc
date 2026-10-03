"""Compatibility imports for the multisource aggregate-RSS pipeline.

Implementation stages live in multisource_model, multisource_sparse,
multisource_candidates, multisource_likelihood and multisource_sdu.
Existing callers may continue importing the public API from this module.
Strict paper_eq23 remains the default; experimental candidates are opt-in.
SDU uses the documented magnitude-based deletion rule, not a verified exact
reproduction of the authors' end-to-end implementation.
"""
from .multisource_model import (
    MultiSourceConfig,
    MultiSourceScene,
    MultiSourceEstimate,
    EvaluationBudgetExceeded,
    SparseInitialization,
    SparseRecoveryResult,
    SparseCandidateError,
    MultiSourceLatents,
    sample_scene_latents,
    scene_from_latents,
    regular_grid,
    _pairwise_distances,
    localization_dictionary,
    simulate_scene,
    matched_position_errors,
    relative_rmse,
    INVALID_OBJECTIVE,
)
from .multisource_sparse import (
    sparse_recovery_fista,
    sparse_recovery_bcs_fast_rvm,
    sparse_recovery_bcs_em,
    _run_sparse_recovery,
)
from .multisource_candidates import (
    adaptive_candidate_mask,
    _sparse_threshold_diagnostics,
    spatial_nms_candidate_mask,
    _candidate_selection_diagnostics,
    weighted_cluster_centers,
    sparse_kmeans_initializer,
    match_centers_to_reference,
)
from .multisource_likelihood import (
    _shadow_moment_factor,
    fenton_wilkinson_terms,
    fenton_wilkinson_objective,
    refine_ml_slsqp,
)
from .multisource_sdu import (
    _replace_weak_grid_points,
    estimate_multisource,
)
