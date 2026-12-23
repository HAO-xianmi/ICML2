"""Detached AIPCW score coefficients for one on-policy update."""

from operator import index

import numpy as np


def _path_inputs(m_seq, q_seq, u):
    m, q = (np.asarray(x, dtype=float) for x in (m_seq, q_seq))
    if m.ndim != 1 or m.shape != q.shape or not 0 <= u <= 1:
        raise ValueError("require aligned checkpoint vectors and a threshold in [0, 1]")
    if np.any(~np.isfinite(q) | (q <= 0) | (q > 1)) or np.any(np.diff(q) > 0):
        raise ValueError("reservations must be in (0, 1] and nonincreasing")
    return m, q


def _score_coefficients(reward, m, q, u, m0):
    weights = np.r_[1.0, (u <= q) / q]
    observed = weights > 0
    beliefs = np.r_[m0, m, reward]
    if np.any(~np.isfinite(beliefs[:-1][observed])) or np.any(~np.isfinite(beliefs[1:][observed])):
        raise ValueError("the reward or belief of an observed increment is missing")
    terms = np.zeros_like(weights)
    terms[observed] = weights[observed] * (beliefs[1:][observed] - beliefs[:-1][observed])
    return terms


def compute_per_token_advantages(reward, m_seq, q_seq, u, checkpoint_indices, seq_len, m0):
    """Return (detached advantages through T_obs, T_obs, abort token or None).

    Checkpoints are 1-based token positions. A natural finish at a checkpoint
    takes precedence over its reservation decision. A censored reward or
    a belief beyond the abort may be NaN.
    """
    m, q = _path_inputs(m_seq, q_seq, u)
    checkpoints = np.asarray(checkpoint_indices)
    seq_len = index(seq_len)
    if (checkpoints.shape != q.shape or seq_len < 0
            or (checkpoints.size and not np.issubdtype(checkpoints.dtype, np.integer))
            or np.any(checkpoints <= 0) or np.any(np.diff(checkpoints) <= 0)):
        raise ValueError("checkpoints must be aligned strictly increasing positive integers")
    checkpoints = checkpoints.astype(np.intp)
    if seq_len == 0:
        return np.empty(0), 0, None

    unfinished = np.searchsorted(checkpoints, seq_len)
    next_q = np.r_[1, q][unfinished]
    natural = checkpoints >= seq_len
    q = np.where(natural, next_q, q)
    m = np.where(natural, reward, m)
    failures = np.flatnonzero((u > q) & ~natural)
    aborted_at = int(checkpoints[failures[0]]) if failures.size else None
    t_obs = seq_len if aborted_at is None else aborted_at
    terms = _score_coefficients(reward, m, q, u, m0)
    segment_advantages = np.cumsum(terms[::-1])[::-1]
    lengths = np.diff(np.r_[0, np.minimum(checkpoints, t_obs), t_obs])
    return np.repeat(segment_advantages, lengths), t_obs, aborted_at


def compute_prefix_sum_pg(reward, m_seq, q_seq, u, prefix_scores, m0):
    """Sum the K checkpoint-score terms and terminal-score term explicitly.

    Prefix rows have shape (K+1, ...). Supply the effective belief/reservation
    path for natural completion and the full prefix at each completed checkpoint.
    """
    m, q = _path_inputs(m_seq, q_seq, u)
    prefix = np.asarray(prefix_scores, dtype=float)
    if prefix.ndim < 1 or prefix.shape[0] != q.size + 1:
        raise ValueError("supply one row per checkpoint followed by the terminal prefix")
    terms = _score_coefficients(reward, m, q, u, m0)
    used = terms != 0
    if np.any(~np.isfinite(prefix[used])):
        raise ValueError("an active score prefix is missing")
    return np.tensordot(terms[used], prefix[used], axes=1)


def censored_sibling_rloo_baselines(y_tilde_group):
    """Leave-one-out AIPCW means across the final group axis."""
    group = np.asarray(y_tilde_group, dtype=float)
    if group.ndim == 0 or group.shape[-1] < 2 or np.any(~np.isfinite(group)):
        raise ValueError("each RLOO group requires at least two finite estimates")
    return (group.sum(axis=-1, keepdims=True) - group) / (group.shape[-1] - 1)


def ipw_critic_mse_loss(preds, targets, survived_all, q_final):
    """Horvitz-Thompson MSE over the whole batch; censored targets may be NaN."""
    preds, targets, q = (np.asarray(x, dtype=float) for x in (preds, targets, q_final))
    survived = np.asarray(survived_all)
    if (preds.ndim != 1 or not preds.size or any(x.shape != preds.shape for x in (targets, q, survived))
            or np.any(~np.isfinite(q) | (q <= 0) | (q > 1))
            or not np.all((survived == 0) | (survived == 1))):
        raise ValueError("require aligned vectors, valid probabilities and binary survival")
    observed = survived.astype(bool)
    if np.any(~np.isfinite(preds[observed])) or np.any(~np.isfinite(targets[observed])):
        raise ValueError("survivors must have finite predictions and targets")
    return np.sum((preds[observed] - targets[observed])**2 / q[observed]) / preds.size
