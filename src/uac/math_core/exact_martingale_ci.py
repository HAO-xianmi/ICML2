"""Telescoping AIPCW and confidence intervals for censoring and sampling error."""

import numpy as np
from scipy.optimize import bisect
from scipy.special import logsumexp


_GRID_FRACS = (0.05, 0.15, 0.30, 0.50, 0.75, 0.92)


def _trajectories(m_seq, q_seq, y):
    m, q, y = (np.asarray(x, dtype=float) for x in (m_seq, q_seq, y))
    single = m.ndim == 1
    if (m.ndim not in (1, 2) or m.shape != q.shape or m.size == 0
            or y.shape != m.shape[:-1]):
        raise ValueError("require (K,) beliefs/reservations and scalar y, or aligned (N, K) inputs")
    m, q, y = np.atleast_2d(m), np.atleast_2d(q), np.atleast_1d(y)
    if np.any(~np.isfinite(q) | (q <= 0) | (q > 1)) or np.any(np.diff(q, axis=1) > 0):
        raise ValueError("reservations must be in (0, 1] and nonincreasing")
    return m, q, y, single


def _aligned_vector(x, n, single):
    x = np.asarray(x)
    if x.shape != (() if single else (n,)):
        raise ValueError("require one entry per trajectory")
    return np.atleast_1d(x)


def _check_unit_interval(values):
    if np.any(~np.isfinite(values) | (values < 0) | (values > 1)):
        raise ValueError("observed beliefs and outcomes must lie in [0, 1]")


def _survival_flags(flags, n, single):
    flags = _aligned_vector(flags, n, single)
    if not np.all((flags == 0) | (flags == 1)):
        raise ValueError("survived_all must contain booleans or binary indicators")
    return flags.astype(bool)


def telescoping_aipcw_estimate(m_seq, q_seq, y, u):
    """Return the estimate, terminal survival, and unbiased variance proxy.

    Unobserved suffix beliefs and censored outcomes may be NaN.
    """
    m, q, y, single = _trajectories(m_seq, q_seq, y)
    u = _aligned_vector(u, len(m), single)
    _check_unit_interval(u)
    observed = u[:, None] <= q
    survived = observed[:, -1]
    following = np.column_stack((m[:, 1:], y))
    _check_unit_interval(m[:, 0])
    _check_unit_interval(following[observed])
    # Monotone reservations imply all preceding beliefs were observed too.
    increments = np.zeros_like(q)
    increments[observed] = (following[observed] - m[observed]) / q[observed]
    estimate = m[:, 0] + increments.sum(axis=1)
    variance = np.zeros(len(m))
    inverse = 1 / q[survived]
    inverse_changes = np.diff(inverse, axis=1, prepend=1)
    variance[survived] = inverse[:, -1] * (
        inverse_changes * (y[survived, None] - m[survived])**2
    ).sum(axis=1)
    if single:
        return estimate.item(), survived.item(), variance.item()
    return estimate, survived, variance


def safe_lambda_max(q_min):
    """Universal open symmetric lambda domain; no censoring means no bound."""
    if not 0 < q_min <= 1:
        raise ValueError("q_min must be in (0, 1]")
    return float(-np.log1p(-q_min)) if q_min < 1 else np.inf


def _outcome_law(m, q, y):
    _check_unit_interval(m)
    _check_unit_interval(y)
    p = -np.diff(q, axis=1, prepend=1)
    log_p = np.log(p, out=np.full_like(p, -np.inf), where=p > 0)
    # Summation by parts avoids cancellation between the original telescoping
    # estimate and y. The last column is the residual on terminal survival.
    inverse_change = np.diff(1 / q, axis=1, prepend=1)
    residual = m - y[:, None]
    offset = np.column_stack((np.zeros(len(m)), np.cumsum(inverse_change * residual, axis=1)))
    censored_d = residual / np.column_stack((np.ones(len(m)), q[:, :-1])) - offset[:, :-1]
    return log_p, np.log(q[:, -1]), np.column_stack((censored_d, -offset[:, -1]))


def _log_cumulant(log_p, log_q_final, d, lam):
    exponents = lam * d
    log_removed = logsumexp(log_p + exponents[:, :-1], axis=1)
    if np.any(log_removed >= 0):
        raise ValueError("lambda is outside the admissible exact cumulant domain")
    log_available = np.log(-np.expm1(log_removed))
    cumulant = log_q_final + exponents[:, -1] - log_available

    # At small exponents use E[exp(lambda D)-1-lambda D] and E[D]=0.
    # This keeps quadratic cumulants visible even for very small lambda.
    small = np.max(np.abs(exponents), axis=1) < 0.25
    x = exponents[small]
    remainder = np.expm1(x) - x
    near_zero = np.abs(x) < 1e-3
    z = x[near_zero]
    remainder[near_zero] = z**2 / 2 * (1 + z * (1/3 + z * (1/12 + z * (1/60 + z/360))))
    probabilities = np.exp(np.column_stack((log_p[small], log_q_final[small])))
    excess = (probabilities * remainder).sum(axis=1)
    cumulant[small] = np.log1p(excess / np.exp(log_available[small]))
    if np.any(~np.isfinite(cumulant) | (cumulant < -1e-15)):
        raise ArithmeticError("the exact cumulant must be finite and nonnegative")
    return np.maximum(cumulant, 0.0)


def exact_martingale_cumulant(m_seq, q_seq, y, survived_all, lam):
    """Evaluate the survival-only exact cumulant for a real scalar lambda."""
    m, q, y, single = _trajectories(m_seq, q_seq, y)
    survived = _survival_flags(survived_all, len(m), single)
    if not np.isfinite(lam):
        raise ValueError("lambda must be finite")
    result = np.zeros(len(m))
    active = survived & (q[:, -1] < 1)
    if lam != 0 and active.any():
        result[active] = _log_cumulant(*_outcome_law(m[active], q[active], y[active]), lam)
    return result.item() if single else result


def _ci_inputs(y_tilde, q_min, alpha):
    estimate = np.asarray(y_tilde, dtype=float)
    if estimate.ndim != 1 or not estimate.size or np.any(~np.isfinite(estimate)):
        raise ValueError("y_tilde must be a nonempty finite vector")
    if not 0 < alpha < 1 or not 0 < q_min <= 1:
        raise ValueError("require alpha in (0, 1) and q_min in (0, 1]")
    return estimate


def _mixture_error(n, lambdas, log_weights, penalties, alpha):
    threshold = np.log(2 / alpha)
    rates = n * lambdas
    upper = np.min((threshold + penalties - log_weights) / rates)
    # A single summand at the threshold gives a bracket for the full mixture.
    upper += 8 * np.finfo(float).eps * (1 + upper)
    return bisect(lambda x: logsumexp(log_weights + rates * x - penalties) - threshold,
                  0, upper, xtol=1e-12)


def smartmix_exact_ci(
    y_tilde, m_seq, q_seq, y, survived_all, q_min, alpha=0.05,
    grid_fracs=_GRID_FRACS, weights=None,
):
    """Two-sided SmartMix interval for the realized finite-benchmark mean."""
    estimate = _ci_inputs(y_tilde, q_min, alpha)
    m, q, y, single = _trajectories(m_seq, q_seq, y)
    survived = _survival_flags(survived_all, len(m), single)
    if len(estimate) != len(m) or np.any(q < q_min):
        raise ValueError("estimates must align with trajectories and reservations must be >= q_min")
    if np.any(~survived & (q[:, -1] == 1)):
        raise ValueError("a trajectory with terminal reservation 1 must survive")
    center = estimate.mean()
    if q_min == 1:
        return center, center, 0.0
    fractions = np.asarray(grid_fracs, dtype=float)
    if (fractions.ndim != 1 or not fractions.size
            or np.any(~np.isfinite(fractions) | (fractions <= 0) | (fractions >= 1))):
        raise ValueError("grid fractions must be a nonempty vector in (0, 1)")
    weights = np.ones_like(fractions) if weights is None else np.asarray(weights, dtype=float)
    if (weights.shape != fractions.shape or np.any(~np.isfinite(weights) | (weights < 0))
            or not np.any(weights > 0)):
        raise ValueError("mixture weights must align with the grid and have positive mass")
    lambdas = fractions[weights > 0] * safe_lambda_max(q_min)
    log_weights = np.log(weights[weights > 0])
    log_weights -= logsumexp(log_weights)
    active = survived & (q[:, -1] < 1)
    law = _outcome_law(m[active], q[active], y[active]) if active.any() else None
    errors = []
    for sign in (1, -1):
        penalties = np.zeros_like(lambdas) if law is None else np.array([
            _log_cumulant(*law, sign * lam).sum() for lam in lambdas
        ])
        errors.append(_mixture_error(len(m), lambdas, log_weights, penalties, alpha))
    positive_error, negative_error = errors
    return center - positive_error, center + negative_error, (positive_error + negative_error) / 2


def gpt_psi_aipcw_ci(y_tilde, v_aipcw, q_min, alpha=0.05):
    """Conservative closed-form variance-penalty mixture for censoring error.

    Bennett's bound gives M(lambda)-1 <= Var(D) * phi(lambda) for |D| <= B.
    With X = S*Var(D)/Q_K <= X_max, the exact cumulant is bounded by
    -log(1-X*a), where a = phi(lambda)*exp(|lambda|*B). The secant on
    [0, X_max] yields the linear penalty X * (-log(1-X_max*a)/X_max).
    """
    estimate = _ci_inputs(y_tilde, q_min, alpha)
    v = np.asarray(v_aipcw, dtype=float)
    center = estimate.mean()
    b_max = 1 / q_min
    x_max = (b_max - 1) * b_max
    if v.shape != estimate.shape or np.any(~np.isfinite(v) | (v < 0) | (v > x_max + 1e-12)):
        raise ValueError("variance proxies must align with y_tilde and be in [0, X_max]")
    if q_min == 1:
        return center, center, 0.0

    def scaled_phi(z):
        return x_max / b_max**2 * (np.expm1(z) - z) * np.exp(z)

    # log1p gives a bracket with scaled_phi(z) >= 1 for z >= 2.
    z_upper = 2 + np.log1p(b_max**2 / x_max)
    z_boundary = bisect(lambda z: scaled_phi(z) - 1, 0, z_upper, xtol=1e-12)
    fractions = np.asarray(_GRID_FRACS)
    lambdas = fractions * z_boundary / b_max
    psi = -np.log1p(-scaled_phi(fractions * z_boundary)) / x_max
    log_weights = np.full(len(fractions), -np.log(len(fractions)))
    half = _mixture_error(len(estimate), lambdas, log_weights, psi * v.sum(), alpha)
    return center - half, center + half, half


def naive_empirical_bernstein_ci(y_tilde, q_min, alpha=0.05):
    """Two-sided Maurer-Pontil interval on the bounded AIPCW observations."""
    estimate = _ci_inputs(y_tilde, q_min, alpha)
    low, high = 1 - 1 / q_min, 1 / q_min
    if np.any(estimate < low - 1e-12) or np.any(estimate > high + 1e-12):
        raise ValueError("y_tilde outside its AIPCW range")
    n = len(estimate)
    if n == 1:
        return low, high, (high - low) / 2
    log_term = np.log(4 / alpha)
    half = np.sqrt(2 * estimate.var(ddof=1) * log_term / n) + 7 * (high - low) * log_term / (3 * (n - 1))
    center = estimate.mean()
    return center - half, center + half, half


def wsr_betting_ci(y_tilde, q_min, alpha=0.05):
    """Invert the WSR predictable plug-in hedged betting confidence sequence.

    The running capital threshold is simultaneous over time. This targets the
    population mean under a common conditional mean for the input observations.
    Bounds are mapped back and intersected with the outcome range [0, 1].
    """
    estimate = _ci_inputs(y_tilde, q_min, alpha)
    low, high = 1 - 1 / q_min, 1 / q_min
    x = (estimate - low) / (high - low)
    if np.any(x < -1e-12) or np.any(x > 1 + 1e-12):
        raise ValueError("y_tilde outside its AIPCW range")
    x = np.clip(x, 0, 1)
    t = np.arange(1, len(x) + 1)
    running_mean = (0.5 + np.cumsum(x)) / (t + 1)
    variance_previous = np.r_[0.25, (0.25 + np.cumsum((x - running_mean)**2))[:-1] / t[1:]]
    threshold = np.log(2 / alpha)
    bets = np.sqrt(2 * threshold / (t * np.log1p(t) * variance_previous))

    def log_capital(values, candidate):
        wager = bets if candidate == 0 else np.minimum(bets, 0.5 / candidate)
        return np.max(np.cumsum(np.log1p(wager * (values - candidate)))) - threshold

    lower, upper = [
        bisect(lambda candidate: log_capital(values, candidate), 0, 1, xtol=1e-12)
        if log_capital(values, 0) >= 0 else 0
        for values in (x, 1 - x)
    ]
    lo = max(0.0, low + (high - low) * lower)
    hi = min(1.0, high - (high - low) * upper)
    return lo, hi, max(0.0, (hi - lo) / 2)
