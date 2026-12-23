"""Importance-sampling score prefixes and normalized ESS routing."""

import numpy as np
from scipy.special import logsumexp


def compute_ess(log_ratios_seq):
    """Normalized ESS of complete sequence log-weights."""
    log_weights = np.asarray(log_ratios_seq, dtype=float)
    if log_weights.ndim != 1 or not log_weights.size or np.any(np.isnan(log_weights) | np.isposinf(log_weights)):
        raise ValueError("ESS requires a nonempty vector of finite or -inf log-weights")
    peak = np.max(log_weights)
    if peak == -np.inf:
        return 0.0
    shifted = log_weights - peak
    log_ess = 2 * logsumexp(shifted) - logsumexp(2 * shifted) - np.log(len(shifted))
    return float(min(1.0, np.exp(log_ess)))


def _tim_inputs(token_scores, log_ratios, checkpoint_indices):
    scores, ratios = (np.asarray(x, dtype=float) for x in (token_scores, log_ratios))
    if (scores.ndim < 1 or not len(scores) or ratios.shape != (len(scores),)
            or np.any(~np.isfinite(scores)) or np.any(np.isnan(ratios) | np.isposinf(ratios))):
        raise ValueError("require finite scores and one finite or -inf log-ratio per token")
    if checkpoint_indices is None:
        positions = slice(None)
    else:
        checkpoints = np.asarray(checkpoint_indices)
        if (checkpoints.ndim != 1 or (checkpoints.size and not np.issubdtype(checkpoints.dtype, np.integer))
                or np.any(checkpoints <= 0) or np.any(checkpoints > len(scores))
                or np.any(np.diff(checkpoints) <= 0)):
            raise ValueError("checkpoints must be strictly increasing token positions in [1, T]")
        positions = np.union1d(checkpoints.astype(np.intp), [len(scores)]) - 1
    return scores, ratios, positions


def sequence_is_martingale_scores(token_scores, log_ratios, *, checkpoint_indices=None):
    """Multiply each cumulative score by its cumulative likelihood ratio."""
    scores, ratios, positions = _tim_inputs(token_scores, log_ratios, checkpoint_indices)
    weights = np.exp(np.cumsum(ratios)[positions])
    prefixes = np.cumsum(scores, axis=0)[positions]
    return np.einsum("t,t...->t...", weights, prefixes)


def token_is_martingale_scores(token_scores, log_ratios, *, checkpoint_indices=None):
    """Cumulate scores weighted by their individual token likelihood ratios."""
    scores, ratios, positions = _tim_inputs(token_scores, log_ratios, checkpoint_indices)
    weighted = np.einsum("t,t...->t...", np.exp(ratios), scores)
    return np.cumsum(weighted, axis=0)[positions]


def select_tim_mode(ess, threshold=0.80):
    """Choose sequence IS when normalized ESS meets the threshold."""
    if not 0 <= ess <= 1 or not 0 <= threshold <= 1:
        raise ValueError("ESS and its threshold must lie in [0, 1]")
    return "sequence_is" if ess >= threshold else "token_is"
