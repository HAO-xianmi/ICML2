"""Phase 1 mathematical APIs for adaptive censoring."""

from .belief_volatility import (
    estimate_markov_parameters,
    fit_global_blending,
    fit_state_conditional_blending,
)
from .bellman_optimizer import (
    BellmanSolution,
    apply_reservation_policy,
    solve_convex_bellman,
    solve_k1_asi,
    solve_weighted_l2_pava,
)
from .censored_policy_gradient import (
    censored_sibling_rloo_baselines,
    compute_per_token_advantages,
    compute_prefix_sum_pg,
    ipw_critic_mse_loss,
)
from .exact_martingale_ci import (
    exact_martingale_cumulant,
    gpt_psi_aipcw_ci,
    naive_empirical_bernstein_ci,
    safe_lambda_max,
    smartmix_exact_ci,
    telescoping_aipcw_estimate,
    wsr_betting_ci,
)
from .tim_is import (
    compute_ess,
    select_tim_mode,
    sequence_is_martingale_scores,
    token_is_martingale_scores,
)
from .unbiased_passk import (
    analytical_passk_var_bound,
    audit_passk_variance,
    unbiased_passk_dp,
)

__all__ = [
    "BellmanSolution",
    "analytical_passk_var_bound",
    "apply_reservation_policy",
    "audit_passk_variance",
    "censored_sibling_rloo_baselines",
    "compute_ess",
    "compute_per_token_advantages",
    "compute_prefix_sum_pg",
    "estimate_markov_parameters",
    "exact_martingale_cumulant",
    "fit_global_blending",
    "fit_state_conditional_blending",
    "gpt_psi_aipcw_ci",
    "ipw_critic_mse_loss",
    "naive_empirical_bernstein_ci",
    "safe_lambda_max",
    "select_tim_mode",
    "sequence_is_martingale_scores",
    "smartmix_exact_ci",
    "solve_convex_bellman",
    "solve_k1_asi",
    "solve_weighted_l2_pava",
    "telescoping_aipcw_estimate",
    "token_is_martingale_scores",
    "unbiased_passk_dp",
    "wsr_betting_ci",
]
