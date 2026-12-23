"""Out-of-fold belief blending and checkpoint transition/cost estimation."""

import numpy as np


def _blending_terms(y, m_prev, eta_next):
    y, m_prev, eta_next = (np.asarray(x, dtype=float) for x in (y, m_prev, eta_next))
    if y.ndim != 1 or y.shape != m_prev.shape or y.shape != eta_next.shape:
        raise ValueError("y, m_prev and eta_next must be aligned vectors")
    if any(np.any(~np.isfinite(x) | (x < 0) | (x > 1)) for x in (y, m_prev, eta_next)):
        raise ValueError("outcomes and beliefs must be in [0, 1]")
    delta = eta_next - m_prev
    return (y - m_prev) * delta, delta**2


def _state_ids(states, n_states):
    states = np.asarray(states)
    if np.any(~np.isfinite(states) | (states < 0) | (states >= n_states)):
        raise ValueError("observed state IDs must be in [0, n_states)")
    integer_states = states.astype(np.intp)
    if np.any(integer_states != states):
        raise ValueError("state IDs must be integers")
    return integer_states


def fit_state_conditional_blending(y, m_prev, eta_next, states, n_states):
    """Project each state's Brier optimum onto [0, 1]; flat/empty states use zero."""
    numerator, denominator = _blending_terms(y, m_prev, eta_next)
    states = _state_ids(states, n_states)
    if states.shape != numerator.shape or n_states < 1:
        raise ValueError("states must align with the observations and n_states must be positive")
    numerators = np.bincount(states, weights=numerator, minlength=n_states)
    denominators = np.bincount(states, weights=denominator, minlength=n_states)
    gamma = np.divide(numerators, denominators, out=np.zeros(n_states), where=denominators > 0)
    return np.clip(gamma, 0, 1)


def fit_global_blending(y, m_prev, eta_next):
    """Project the unconditional Brier optimum onto [0, 1]."""
    numerator, denominator = _blending_terms(y, m_prev, eta_next)
    total = denominator.sum()
    return float(np.clip(numerator.sum() / total, 0, 1)) if total > 0 else 0.0


def estimate_markov_parameters(
    states_seq, y, m_seq, costs_seq, n_states, done_state_id,
    sample_weights=None, min_volatility=1e-6,
):
    """Return (P, nu, cost) from aligned (N, K) checkpoints and (N,) outcomes.

    Column k weights the interval from checkpoint k to the next observation.
    The last column weights terminal observations. If a stage includes rows with
    unknown outcomes, use terminal IPW weights for that stage's Brier gains.
    Unobserved cells can be NaN at zero weight. Unseen nonterminal transition
    rows self-loop, and every final transition enters the absorbing state.
    """
    states = np.asarray(states_seq)
    y, m, costs = (np.asarray(x, dtype=float) for x in (y, m_seq, costs_seq))
    if states.ndim != 2 or 0 in states.shape or m.shape != states.shape or costs.shape != states.shape:
        raise ValueError("states, beliefs and costs must share a nonempty (N, K) shape")
    n, k_max = states.shape
    if y.shape != (n,) or np.any(np.isinf(y) | (y < 0) | (y > 1)):
        raise ValueError("y must contain one outcome in [0, 1] or NaN per trajectory")
    if not isinstance(done_state_id, (int, np.integer)) or not 0 <= done_state_id < n_states:
        raise ValueError("done_state_id must be a valid state ID")
    if not np.isfinite(min_volatility) or min_volatility < 0:
        raise ValueError("min_volatility must be finite and nonnegative")
    weights = np.ones(states.shape) if sample_weights is None else np.asarray(sample_weights, dtype=float)
    if weights.shape != states.shape or np.any(~np.isfinite(weights) | (weights < 0)):
        raise ValueError("sample_weights must be a finite nonnegative (N, K) array")
    missing_outcome = np.isnan(y)
    if np.any(missing_outcome & (weights[:, -1] > 0)):
        raise ValueError("a positive terminal weight requires an observed outcome")

    transition = np.empty((k_max, n_states, n_states))
    nu = np.full((k_max, n_states), min_volatility, dtype=float)
    cost = np.zeros_like(nu)
    identity = np.eye(n_states)
    for k in range(k_max):
        observed = weights[:, k] > 0
        state = _state_ids(states[observed, k], n_states)
        w = weights[observed, k]
        duration = np.where(state == done_state_id, 0, costs[observed, k])
        if np.any(~np.isfinite(duration) | (duration < 0)):
            raise ValueError("observed costs must be finite and nonnegative")
        total = np.bincount(state, weights=w, minlength=n_states)
        counts = np.bincount(state, weights=w * duration, minlength=n_states)
        np.divide(counts, total, out=cost[k], where=total > 0)

        if k + 1 < k_max:
            next_state = _state_ids(
                np.where(state == done_state_id, done_state_id, states[observed, k + 1]),
                n_states,
            )
            counts = np.bincount(state * n_states + next_state, weights=w,
                                 minlength=n_states**2).reshape(n_states, n_states)
            transition[k] = np.divide(counts, total[:, None], out=identity.copy(),
                                      where=total[:, None] > 0)
        else:
            transition[k] = identity[done_state_id]

        w_vol = weights[:, -1] if np.any(missing_outcome & observed) else weights[:, k]
        rows = np.flatnonzero(w_vol > 0)
        state = _state_ids(states[rows, k], n_states)
        active = state != done_state_id
        rows, state = rows[active], state[active]
        w = w_vol[rows]
        current = m[rows, k]
        following = m[rows, k + 1] if k + 1 < k_max else y[rows]
        if any(np.any(~np.isfinite(x) | (x < 0) | (x > 1)) for x in (current, following)):
            raise ValueError("Brier gains require observed beliefs in [0, 1]")
        gain = (y[rows] - current)**2 - (y[rows] - following)**2
        total = np.bincount(state, weights=w, minlength=n_states)
        counts = np.bincount(state, weights=w * gain, minlength=n_states)
        np.divide(counts, total, out=nu[k], where=total > 0)

    np.maximum(nu, min_volatility, out=nu)
    nu[:, done_state_id] = 0
    transition[:, done_state_id] = identity[done_state_id]
    return transition, nu, cost
