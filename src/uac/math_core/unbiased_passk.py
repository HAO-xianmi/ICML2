"""Unbiased pass@k via a normalized elementary symmetric polynomial."""

from math import comb
from operator import index

import numpy as np


def _rollout_matrix(estimate):
    estimate = np.asarray(estimate, dtype=float)
    if estimate.ndim != 2 or not estimate.size or np.any(~np.isfinite(estimate)):
        raise ValueError("rollout estimates must form a nonempty finite (N, R) array")
    return estimate


def _pass_order(r, k):
    k = index(k)
    if not 1 <= k <= r:
        raise ValueError("require 1 <= k <= R")
    return k


def unbiased_passk_dp(y_tilde_matrix, k):
    """Return per-prompt estimates and their unclipped mean in O(N R k) time."""
    estimate = _rollout_matrix(y_tilde_matrix)
    n, r = estimate.shape
    k = _pass_order(r, k)
    normalized = np.zeros((n, k + 1))
    normalized[:, 0] = 1
    orders = np.arange(1, k + 1)
    for seen, failure in enumerate((1 - estimate).T, start=1):
        size = min(k, seen)
        add = orders[:size] / seen
        # e_j / C(seen,j) is the average product over j-subsets, with or
        # without the new rollout. Normalizing each step avoids large C(R,k).
        normalized[:, 1:size + 1] = (
            (1 - add) * normalized[:, 1:size + 1] + add * failure[:, None] * normalized[:, :size]
        )
    per_prompt = 1 - normalized[:, k]
    return per_prompt, per_prompt.mean()


def audit_passk_variance(y_tilde_matrix, v_aipcw_matrix, threshold=1.0):
    """Return the estimated second moment of 1-Y_tilde and the strict safe mask."""
    estimate = _rollout_matrix(y_tilde_matrix)
    v = _rollout_matrix(v_aipcw_matrix)
    if v.shape != estimate.shape or np.any(v < 0) or not np.isfinite(threshold):
        raise ValueError("aligned nonnegative variance proxies and a finite threshold are required")
    second_moment = 1 - estimate.mean(axis=1) + v.mean(axis=1)
    return second_moment, second_moment < threshold


def analytical_passk_var_bound(failure_mean, failure_second_moment, r, k):
    """Exact iid variance, or an upper bound if the second moment is an upper bound."""
    r = index(r)
    k = _pass_order(r, k)
    first, second = float(failure_mean), float(failure_second_moment)
    if not np.isfinite(first) or not np.isfinite(second) or second < first**2:
        raise ValueError("failure moments must be finite and satisfy E[X^2] >= E[X]^2")
    total = comb(r, k)
    return sum(
        (comb(k, j) * comb(r - k, k - j) / total) * first**(2 * (k - j))
        * (second**j - first**(2 * j))
        for j in range(max(1, 2 * k - r), k + 1)
    )
