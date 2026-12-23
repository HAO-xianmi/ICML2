"""Monotone checkpoint reservations by convex Bellman recursion."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BellmanSolution:
    q_star: np.ndarray
    q_grid: np.ndarray
    value_table: np.ndarray


def _allocation_inputs(nu, cost, lam, q_min):
    nu, cost = np.broadcast_arrays(np.asarray(nu, dtype=float), np.asarray(cost, dtype=float))
    if not 0 < q_min <= 1 or not np.isfinite(lam) or lam < 0:
        raise ValueError("require 0 < q_min <= 1 and finite lam >= 0")
    rate = lam * cost
    if any(np.any(~np.isfinite(x) | (x < 0)) for x in (nu, cost, rate)):
        raise ValueError("volatility, cost and penalized cost must be finite and nonnegative")
    return nu, rate


def solve_k1_asi(var_residual, cost, lam, q_min=0.20):
    """Exact one-stage allocation; choose Q=1 in a flat objective."""
    nu, rate = _allocation_inputs(var_residual, cost, lam, q_min)
    ratio = np.divide(nu, rate, out=np.full(nu.shape, np.inf), where=rate > 0)
    optimum = np.clip(np.sqrt(ratio), q_min, 1)
    return optimum.item() if optimum.ndim == 0 else optimum


def _prepend_block(blocks, start, nu, rate, q_min):
    """Maintain suffix blocks in reverse checkpoint order."""
    stop = start + 1
    while True:
        q = float(np.clip(np.sqrt(nu / rate), q_min, 1)) if rate > 0 else 1.0
        if not blocks or q >= blocks[-1][4]:
            blocks.append((start, stop, nu, rate, q))
            return
        _, stop, pooled_nu, pooled_rate, _ = blocks.pop()
        nu += pooled_nu
        rate += pooled_rate


def solve_weighted_l2_pava(nu, cost, lam, q_min=0.20):
    """Solve a deterministic path exactly by pooling adjacent violating blocks."""
    nu, rate = _allocation_inputs(nu, cost, lam, q_min)
    if nu.ndim != 1 or not nu.size:
        raise ValueError("PAVA requires a nonempty path vector")
    blocks = []
    for k in reversed(range(nu.size)):
        _prepend_block(blocks, k, nu[k], rate[k], q_min)
    q = np.empty_like(nu)
    for start, stop, _, _, optimum in blocks:
        q[start:stop] = optimum
    return q


def solve_convex_bellman(nu, cost, transitions, lam, q_min=0.20, q_grid_size=201, done_state_id=None):
    """Compute unconstrained reservations and V(k, state, previous reservation).

    S=1 uses exact suffix PAVA. General states use the piecewise-linear grid
    interpolant of the continuation value with exact minimization per interval.
    """
    if np.shape(nu) != np.shape(cost):
        raise ValueError("nu and cost must have identical (K, S) shapes")
    nu, rate = _allocation_inputs(nu, cost, lam, q_min)
    if nu.ndim != 2 or 0 in nu.shape or q_grid_size < 2:
        raise ValueError("require a nonempty (K, S) array and at least two grid points")
    k_max, n_states = nu.shape
    p = np.asarray(transitions, dtype=float)
    if (p.shape != (k_max, n_states, n_states) or np.any(~np.isfinite(p) | (p < 0))
            or not np.allclose(p.sum(axis=-1), 1, rtol=0, atol=1e-12)):
        raise ValueError("transitions must have shape (K, S, S) with stochastic rows")
    if done_state_id is not None and not 0 <= done_state_id < n_states:
        raise ValueError("done_state_id must be a valid state ID")

    q = np.linspace(q_min, 1.0, q_grid_size)
    q_star = np.ones((k_max, n_states))
    values = np.zeros((k_max, n_states, q_grid_size))
    if n_states == 1 and done_state_id is None:
        blocks = []
        for k in reversed(range(k_max)):
            _prepend_block(blocks, k, nu[k, 0], rate[k, 0], q_min)
            q_star[k, 0] = blocks[-1][4]
            pooled = np.array([block[2:] for block in blocks])
            capped = np.minimum(pooled[:, 2, None], q)
            values[k, 0] = np.sum(pooled[:, 0, None] / capped + pooled[:, 1, None] * capped, axis=0)
        return BellmanSolution(q_star, q, values)

    next_value = np.zeros((n_states, q_grid_size))
    for k in reversed(range(k_max)):
        continuation = p[k] @ next_value
        for s in range(n_states):
            if s == done_state_id:
                continue
            if q_min == 1:
                values[k, s] = nu[k, s] + rate[k, s] + continuation[s]
                continue
            # ponytail: continuation interpolation is grid-dependent. Refine the
            # grid or certify an error bound when the pilot needs closer policies.
            slope = np.diff(continuation[s]) / np.diff(q)
            linear_rate = rate[k, s] + slope
            ratio = np.divide(nu[k, s], linear_rate, out=np.full_like(slope, np.inf),
                              where=linear_rate > 0)
            candidates = np.clip(np.sqrt(ratio), q[:-1], q[1:])
            objectives = (nu[k, s] / candidates + rate[k, s] * candidates
                          + continuation[s, :-1] + slope * (candidates - q[:-1]))
            # Choose the largest minimizing reservation in a flat objective.
            q_star[k, s] = candidates[q_grid_size - 2 - np.argmin(objectives[::-1])]
            at_floor = nu[k, s] / q_min + rate[k, s] * q_min + continuation[s, 0]
            values[k, s] = np.minimum.accumulate(np.r_[at_floor, objectives])
        next_value = values[k]
    return BellmanSolution(q_star, q, values)


def apply_reservation_policy(q_star, state_seq, q_min=0.20, done_state_id=None):
    """Apply state lookups to one (K,) path or a batch of (N, K) paths."""
    q_star = np.asarray(q_star, dtype=float)
    states = np.asarray(state_seq)
    if (q_star.ndim != 2 or 0 in q_star.shape or states.ndim not in (1, 2)
            or states.shape[-1] != q_star.shape[0] or not 0 < q_min <= 1):
        raise ValueError("require (K, S) targets and (K,) or (N, K) states")
    if (not np.issubdtype(states.dtype, np.integer) or np.any(states < 0)
            or np.any(states >= q_star.shape[1])):
        raise ValueError("state IDs must be valid integers")
    chosen = q_star[np.arange(q_star.shape[0]), states]
    if done_state_id is not None:
        if not 0 <= done_state_id < q_star.shape[1]:
            raise ValueError("done_state_id must be a valid state ID")
        chosen = np.where(states == done_state_id, 1, chosen)
    if np.any(~np.isfinite(chosen)):
        raise ValueError("visited reservations must be finite")
    return np.minimum.accumulate(np.clip(chosen, q_min, 1), axis=-1)
