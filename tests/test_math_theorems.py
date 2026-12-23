"""Phase 1 gate. Discrete laws are enumerated where feasible."""

from itertools import combinations, product
from math import comb

import numpy as np
import pytest
from scipy.special import expit, logsumexp
from scipy.stats import norm


def _censor_outcomes(q):
    """Return the masses and representative uniforms for each censoring outcome."""
    bounds = np.column_stack((np.ones(len(q)), q, np.zeros(len(q))))
    # The upper endpoint is included and stays representable for adjacent floats.
    return bounds[:, :-1] - bounds[:, 1:], bounds[:, :-1]


def test_1_universal_safe_domain_and_exact_martingale():
    from uac.math_core import (
        exact_martingale_cumulant,
        safe_lambda_max,
        telescoping_aipcw_estimate,
    )

    rng = np.random.default_rng(2101)
    q_min = 0.20
    boundary = safe_lambda_max(q_min)
    assert boundary == -np.log1p(-q_min)
    for k in range(2, 7):
        scale = 10 ** rng.uniform(-2, 2, size=(1_000, 1))
        q = q_min + (1 - q_min) * np.sort(rng.random((1_000, k)) ** scale)[:, ::-1]
        q[:3] = [np.ones(k), np.full(k, q_min), [1.0] * (k - 1) + [q_min]]
        vertices = np.array(list(product((0.0, 1.0), repeat=k)))
        if k == 6:
            vertices = vertices[np.r_[0, 63, rng.choice(np.arange(1, 63), 24, replace=False)]]
        q = np.repeat(q, 2 * len(vertices), axis=0)
        m = np.tile(np.repeat(vertices, 2, axis=0), (1_000, 1))
        y = np.tile([0.0, 1.0], len(q) // 2)
        mass, uniforms = _censor_outcomes(q)

        # Outcome r has exactly r preceding inverse-probability increments.
        increments = np.diff(np.column_stack((m, y)), axis=1) / q
        d = (m[:, 0] - y)[:, None] + np.column_stack(
            (np.zeros(len(q)), np.cumsum(increments, axis=1))
        )
        assert np.max(np.abs(np.sum(mass * d, axis=1))) < 1e-12
        for sign in (-1, 1):
            shell = np.sum(mass[:, :-1] * np.exp(sign * boundary * d[:, :-1]), axis=1)
            assert shell.max() <= 1 + 1e-12
            for frac in (0.05, 0.50, 0.92, 0.999):
                lam = sign * frac * boundary
                c = exact_martingale_cumulant(m, q, y, np.ones(len(q), bool), lam)
                assert np.min(c) >= 0
                assert np.all(c[np.all(q == 1, axis=1)] == 0)
                exponent = lam * d
                exponent[:, -1] -= c
                assert np.max(np.abs(np.sum(mass * np.exp(exponent), axis=1) - 1)) < 1e-12

        for outcome in range(k + 1):
            positive = mass[:400, outcome] > 0
            rows = np.flatnonzero(positive)
            est, survived, variance = telescoping_aipcw_estimate(
                m[rows], q[rows], y[rows], uniforms[rows, outcome]
            )
            np.testing.assert_allclose(est - y[rows], d[rows, outcome], rtol=0, atol=1e-12)
            assert np.all(survived == (outcome == k))
            if outcome < k:
                assert not variance.any()
                assert not exact_martingale_cumulant(m[rows], q[rows], y[rows], survived, 0.1).any()

    assert telescoping_aipcw_estimate([0.4, 1, 1], [0.5, 0.5, 0.5], 1, 0.2) == (
        1.6, True, pytest.approx(0.72)
    )
    assert exact_martingale_cumulant([1], [0.2], 0, True, 0) == 0
    assert exact_martingale_cumulant([1], [0.2], 0, True, 1e-10) > 0


def test_2_smartmix_coverage_and_dominance():
    from uac.math_core import (
        exact_martingale_cumulant,
        gpt_psi_aipcw_ci,
        naive_empirical_bernstein_ci,
        safe_lambda_max,
        smartmix_exact_ci,
        telescoping_aipcw_estimate,
        wsr_betting_ci,
    )

    rng = np.random.default_rng(2102)
    n, trials, q_min = 768, 128, 0.20
    alpha = 0.05
    lam_high = 0.999 * safe_lambda_max(q_min)
    for scenario in ("clean", "shock", "adversarial"):
        covered = 0
        widths = []
        for trial in range(trials):
            regime = rng.choice(3, n, p=[0.50, 0.30, 0.20])
            p = np.array([0.85, 0.58, 0.25])[regime]
            y = rng.binomial(1, p).astype(float)
            m = np.column_stack((p, 0.8 * p + 0.2 * y, 0.6 * p + 0.4 * y))
            q = np.array([[1, 1, 1], [0.90, 0.65, 0.42], [0.75, 0.45, q_min]])[regime]
            if scenario == "shock":
                shock = rng.choice(n, round(n * 0.10), replace=False)
                y[shock], m[shock], q[shock] = 0, 0.98, q_min
            if scenario == "adversarial":
                y[:], m[:], q[:] = 0, 1, q_min
            estimate, survived, v = telescoping_aipcw_estimate(m, q, y, rng.random(n))
            lo, hi, half = smartmix_exact_ci(estimate, m, q, y, survived, q_min, alpha)
            covered += lo <= y.mean() <= hi
            assert half == pytest.approx((hi - lo) / 2)
            if scenario != "adversarial":
                gpt_half = gpt_psi_aipcw_ci(estimate, v, q_min, alpha)[2]
                eb_half = naive_empirical_bernstein_ci(estimate, q_min, alpha)[2]
                widths.append((half, gpt_half, eb_half))
            if scenario == "shock":
                c = exact_martingale_cumulant(m, q, y, survived, lam_high)
                fixed_upper_error = (np.log(2 / alpha) + c.sum()) / (n * lam_high)
                assert estimate.mean() - lo < fixed_upper_error
                if trial == 0:
                    lambdas = safe_lambda_max(q_min) * np.array([0.05, 0.15, 0.30, 0.50, 0.75, 0.92])
                    for sign, delta in ((1, estimate.mean() - lo), (-1, hi - estimate.mean())):
                        cumulants = [
                            exact_martingale_cumulant(m, q, y, survived, sign * lam).sum()
                            for lam in lambdas
                        ]
                        log_capital = logsumexp(n * lambdas * delta - cumulants) - np.log(len(lambdas))
                        assert log_capital == pytest.approx(np.log(2 / alpha), abs=1e-9, rel=0)
                    masked = smartmix_exact_ci(
                        estimate, np.where(survived[:, None], m, np.nan), q,
                        np.where(survived, y, np.nan), survived, q_min, alpha
                    )
                    assert masked == (lo, hi, half)
        assert covered / trials >= 0.95
        if widths:
            smart, gpt, eb = np.asarray(widths).T
            assert np.all(smart < gpt)
            assert np.all(smart < eb)

    with pytest.raises(ValueError):
        exact_martingale_cumulant([0.98], [q_min], 0, True, 1.1 * safe_lambda_max(q_min))
    no_censor = smartmix_exact_ci([0, 1], [[0], [1]], [[1], [1]], [0, 1], [1, 1], 1)
    assert no_censor == (0.5, 0.5, 0)
    low = wsr_betting_ci(np.zeros(500), q_min)
    high = wsr_betting_ci(np.ones(500), q_min)
    assert low[0] == 0 < low[1] < 0.5 < high[0] < high[1] == 1
    assert high[:2] == pytest.approx((1 - low[1], 1 - low[0]), abs=0.02)


def test_3_bellman_equals_l2_pava_and_absorbing_state():
    from uac.math_core import (
        apply_reservation_policy,
        solve_convex_bellman,
        solve_k1_asi,
        solve_weighted_l2_pava,
    )

    nu = np.array([0.15, 0.37, 0.09, 0.14, 0.005])
    cost = np.array([1.3, 0.7, 1.1, 0.35, 1.0])
    exact = solve_weighted_l2_pava(nu, cost, 1)
    expected = np.sqrt([0.52 / 2, 0.52 / 2, 0.23 / 1.45, 0.23 / 1.45, 0.04])
    np.testing.assert_allclose(exact, expected, rtol=0, atol=1e-12)
    for block in (slice(0, 2), slice(2, 4)):
        gradient = -nu[block] / exact[block] ** 2 + cost[block]
        assert gradient[0] > 0
        assert gradient.sum() == pytest.approx(0, abs=1e-12)
    solution = solve_convex_bellman(nu[:, None], cost[:, None], np.ones((5, 1, 1)), 1)
    assert tuple(solution.q_grid[[0, -1]]) == (0.2, 1)
    lookup = apply_reservation_policy(solution.q_star, np.zeros(5, dtype=int))
    assert np.max(np.abs(lookup - exact)) < 1e-4
    for j in range(len(nu)):
        suffix = solve_weighted_l2_pava(nu[j:], cost[j:], 1)
        assert solution.value_table[j, 0, -1] == pytest.approx(
            np.sum(nu[j:] / suffix + cost[j:] * suffix), abs=1e-12, rel=0
        )
    assert solve_k1_asi([0, 0.36, 1], [1, 1, 0], 1) == pytest.approx([0.2, 0.6, 1])
    assert solve_weighted_l2_pava([0.16, 0, 0.81], [1, 0, 1], 1) == pytest.approx(
        np.full(3, np.sqrt(0.97 / 2))
    )

    # Ignoring completion fits the successor law on the paths still running.
    active = 0.25
    transition = np.array([[[active, 1 - active], [0, 1]], [[0, 1], [0, 1]]])
    nu = np.array([[0.04, 0], [0.64, 0]])
    cost = np.array([[1.0, 0], [0.5, 0]])
    aware = solve_convex_bellman(nu, cost, transition, 1, done_state_id=1)
    oblivious = solve_convex_bellman(nu[:, :1], cost[:, :1], np.ones((2, 1, 1)), 1)
    assert aware.q_star[0, 0] == pytest.approx(np.sqrt(0.20 / 1.125), abs=0.002)
    assert np.all(aware.value_table[:, 1] == 0)
    running = apply_reservation_policy(aware.q_star, [0, 0], done_state_id=1)
    completed = apply_reservation_policy(aware.q_star, [0, 1], done_state_id=1)
    old = apply_reservation_policy(oblivious.q_star, [0, 0])
    assert completed[0] == completed[1]
    assert sum((nu[:, 0] / running + cost[:, 0] * running) * [1, active]) < sum(
        (nu[:, 0] / old + cost[:, 0] * old) * [1, active]
    )


def test_4_state_conditional_vs_global_blending():
    from uac.math_core import (
        estimate_markov_parameters,
        fit_global_blending,
        fit_state_conditional_blending,
    )

    y = np.array([1, 1, 1, 0], dtype=float)
    m = np.full(4, 0.25)
    eta = np.full(4, 0.75)
    state = np.array([0, 0, 0, 1])
    gamma = fit_state_conditional_blending(y, m, eta, state, 3)
    assert gamma == pytest.approx([1, 0, 0])
    assert fit_global_blending([0, 1], [0.3, 0.7], [0.3, 0.7]) == 0
    assert fit_global_blending([0, 0, 1, 1], [0.6, 0.6, 0.4, 0.4],
                               [0, 0.6, 1, 0.4]) == pytest.approx(1)
    assert fit_global_blending([1, 0], [0.6, 0.9], [1, 0.95]) == pytest.approx(
        (0.4**2 - 0.9 * 0.05) / (0.4**2 + 0.05**2)
    )
    gain = (y - m) ** 2 - (y - m - gamma[state] * (eta - m)) ** 2
    assert all(gain[state == s].mean() >= -1e-12 for s in (0, 1))
    global_gamma = fit_global_blending(y, m, eta)
    global_gain = (y - m) ** 2 - (y - m - global_gamma * (eta - m)) ** 2
    assert global_gain.mean() > 0
    assert global_gain[state == 1].mean() < 0

    transition, nu, cost = estimate_markov_parameters(
        [[0, 0], [0, 1], [1, 1], [0, 0]], [1, 0, 0, np.nan],
        [[0.2, 0.6], [0.2, 0], [0, 0], [0.4, np.nan]],
        [[4, 5], [8, 0], [0, 0], [np.nan, np.nan]], 3, 1,
        sample_weights=[[1, 2], [3, 3], [1, 1], [0, 0]],
    )
    np.testing.assert_allclose(transition[0, 0], [0.25, 0.75, 0])
    np.testing.assert_allclose(transition[:, 1], [[0, 1, 0], [0, 1, 0]])
    np.testing.assert_allclose(transition[-1], [[0, 1, 0]] * 3)
    np.testing.assert_allclose(cost[:, 0], [7, 5])
    np.testing.assert_allclose(nu[:, 0], [0.15, 0.16])
    assert np.all(cost[:, 1:] == 0)
    assert np.all(nu[:, 1] == 0)
    transition, nu, cost = estimate_markov_parameters(
        [[0, 0], [0, 1], [1, 1], [0, 0]], [1, 0, 0, np.nan],
        [[0.2, 0.6], [0.2, 0], [0, 0], [0.4, 0.7]],
        [[4, 5], [8, 0], [0, 0], [6, np.nan]], 3, 1,
        sample_weights=[[1, 2], [3, 3], [1, 1], [1, 0]],
    )
    np.testing.assert_allclose(transition[0, 0], [0.4, 0.6, 0])
    np.testing.assert_allclose(nu[:, 0], [0.216, 0.16])
    np.testing.assert_allclose(cost[:, 0], [6.8, 5])


def test_5_unbiased_passk_dp_and_variance():
    from uac.math_core import (
        analytical_passk_var_bound,
        audit_passk_variance,
        telescoping_aipcw_estimate,
        unbiased_passk_dp,
    )

    rng = np.random.default_rng(2105)
    tiny = rng.uniform(-2.0, 3.0, (8, 7))
    for k in range(1, tiny.shape[1] + 1):
        actual, mean = unbiased_passk_dp(tiny, k)
        exact = 1 - np.mean(
            [np.prod(1 - tiny[:, subset], axis=1) for subset in combinations(range(7), k)],
            axis=0,
        )
        assert max(abs(exact - actual)) < 1e-12
        assert abs(mean - exact.mean()) < 1e-12
    assert unbiased_passk_dp([[2.0, 2.0]], 1)[1] == 2
    with pytest.raises(ValueError):
        unbiased_passk_dp(tiny, 8)

    trials, r, k = 20_000, 16, 3
    p, belief = 0.60, 0.55
    y = rng.binomial(1, p, trials * r)
    q = rng.choice([0.2, 1.0], size=y.size)
    estimate, _, v = telescoping_aipcw_estimate(
        np.full((y.size, 1), belief), q[:, None], y, rng.random(y.size)
    )
    passes, mean = unbiased_passk_dp(estimate.reshape(trials, r), k)
    extra_var = 0.5 * (1 / 0.2 - 1) * (p * (1 - belief)**2 + (1 - p) * belief**2)
    expected_m2 = 1 - p + extra_var
    m2, safe = audit_passk_variance(estimate.reshape(trials, r), v.reshape(trials, r))
    assert np.array_equal(safe, m2 < 1)
    assert m2.mean() == pytest.approx(expected_m2, abs=0.01)
    assert expected_m2 < 1
    variance = sum(
        comb(k, j) * comb(r - k, k - j) / comb(r, k)
        * (expected_m2**j * (1 - p)**(2 * (k - j)) - (1 - p)**(2 * k))
        for j in range(1, k + 1)
    )
    assert analytical_passk_var_bound(1 - p, expected_m2, r, k) == pytest.approx(variance)
    assert abs(mean - (1 - (1 - p)**k)) / np.sqrt(variance / trials) < 3
    assert abs(np.var(passes, ddof=1) / variance - 1) < 0.03


def test_6_single_pass_per_token_advantage_equivalence():
    from uac.math_core import (
        compute_per_token_advantages,
        compute_prefix_sum_pg,
        ipw_critic_mse_loss,
    )

    rng = np.random.default_rng(2106)
    checkpoints = np.array([2, 5, 9])
    flags = set()
    for _ in range(500):
        length = rng.integers(1, 15)
        score = rng.normal(size=(length, 4))
        m = rng.random(3)
        q = np.sort(rng.uniform(0.2, 1, 3))[::-1]
        u, m0, reward = rng.random(3)
        natural = checkpoints >= length
        effective_q = q.copy()
        effective_q[natural] = np.r_[1, q][np.count_nonzero(~natural)]
        aborted = np.flatnonzero(u > effective_q)
        abort_token = int(checkpoints[aborted[0]]) if aborted.size else None
        t_expected = length if abort_token is None else abort_token
        flags.add("abort" if abort_token is not None else "early" if natural.any() else "full")

        # Censored suffix beliefs/reward are unavailable on an actual rollout.
        observed_m = np.where(checkpoints <= t_expected, m, np.nan)
        observed_reward = reward if abort_token is None else np.nan
        advantages, t_obs, aborted_at = compute_per_token_advantages(
            observed_reward, observed_m, q, u, checkpoints, length, m0
        )
        assert (t_obs, aborted_at, advantages.shape) == (t_expected, abort_token, (t_expected,))
        prefix_scores = np.cumsum(score, axis=0)[np.r_[np.minimum(checkpoints, length), length] - 1]
        expected = compute_prefix_sum_pg(
            reward, np.where(natural, reward, m), effective_q, u, prefix_scores, m0
        )
        np.testing.assert_allclose(advantages @ score[:t_obs], expected, rtol=0, atol=1e-12)
    assert flags == {"abort", "early", "full"}
    assert ipw_critic_mse_loss([0.2, 0.4], [1.0, np.nan], [1, 0], [0.5, 0.2]) == pytest.approx(0.64)


def _tree():
    """All leaves of a depth-six scalar-parameter, history-dependent softmax."""
    actions = np.array(list(product((0, 1), repeat=6)))
    history = np.cumsum(actions, axis=1) - actions
    logits = np.linspace(-0.85, 0.45, 6) + 0.34 * history
    p = expit(logits)
    likelihood = np.where(actions, p, 1 - p)
    token_scores = actions - p
    target = likelihood.prod(axis=1)
    reward = ((actions[:, -1] == 1) & (actions[:, 1] + actions[:, 3] + actions[:, 4] >= 1)).astype(float)
    m = np.column_stack((0.18 + 0.52 * actions[:, 0],
                         0.73 - 0.44 * actions[:, 2],
                         0.26 + 0.42 * actions[:, 4]))
    q = np.column_stack((0.87 - 0.16 * actions[:, 0],
                         0.66 - 0.24 * actions[:, 2],
                         0.39 - 0.19 * actions[:, 4]))
    return actions, logits, token_scores, likelihood, target, reward, m, q


def _tree_censored_gradient(score_prefix, y, m, q, m0):
    from uac.math_core import compute_prefix_sum_pg

    _, uniforms = _censor_outcomes(q)
    return np.array([
        [compute_prefix_sum_pg(reward, belief, reserve, u, prefix, m0) for u in row]
        for prefix, reward, belief, reserve, row in zip(score_prefix, y, m, q, uniforms)
    ])


def test_7_exact_tree_pg_unbiasedness_and_four_failure_modes():
    from uac.math_core import censored_sibling_rloo_baselines, telescoping_aipcw_estimate

    actions, logits, scores, _, target, reward, belief, q = _tree()
    prefix = np.cumsum(scores, axis=1)[:, [0, 2, 4, 5]]
    true_gradient = target @ (reward * prefix[:, -1])
    baseline = target @ reward
    mass, uniforms = _censor_outcomes(q)
    weight = (target[:, None] * mass).ravel()
    leaf_reward = np.repeat(reward, 4)
    est, _, v = telescoping_aipcw_estimate(
        np.repeat(belief, 4, axis=0), np.repeat(q, 4, axis=0), leaf_reward, uniforms.ravel()
    )
    full_gradient = _tree_censored_gradient(prefix, reward, belief, q, 0).ravel()
    l1 = np.repeat(prefix[:, 0], 4)
    sibling_estimates = np.stack(np.broadcast_arrays(est[:, None], est[None, :]), axis=-1)
    censored_m0 = censored_sibling_rloo_baselines(sibling_estimates)
    assert censored_m0[3, 17] == pytest.approx([est[17], est[3]])
    group_grad = (full_gradient[:, None] + full_gradient[None, :]
                  - l1[:, None] * censored_m0[..., 0] - l1[None, :] * censored_m0[..., 1]) / 2
    uncensored_baseline_grad = (full_gradient[:, None] + full_gradient[None, :]
                                 - l1[:, None] * leaf_reward[None, :]
                                 - l1[None, :] * leaf_reward[:, None]) / 2
    group_weight = weight[:, None] * weight[None, :]
    group_mean = np.sum(group_weight * group_grad)
    assert abs(group_mean - true_gradient) < 1e-12
    observed_extra = np.sum(group_weight * (group_grad - true_gradient)**2) - np.sum(
        group_weight * (uncensored_baseline_grad - true_gradient)**2
    )
    assert observed_extra == pytest.approx((weight @ v) * (target @ prefix[:, 0]**2) / (2 * (2 - 1)),
                                           abs=1e-12)

    naive = np.zeros_like(mass)
    naive[:, -1] = (reward - baseline) * prefix[:, -1]
    bootstrap = np.column_stack(((belief - baseline) * prefix[:, :-1], naive[:, -1]))

    # Fitting an in-batch intercept to the two observed AIPCW labels includes
    # the focal rollout. Integrate out the other label by linearity.
    fitted_first = (est.reshape(-1, 4) + baseline) / 2
    inverse_q1 = (uniforms <= q[:, :1]) / q[:, :1]
    fitted = full_gradient.reshape(-1, 4) - baseline * prefix[:, :1] + (
        fitted_first - belief[:, :1]
    ) * (prefix[:, :1] - inverse_q1 * prefix[:, 1:2])

    # PPO clipping can alter a gradient once ratios move away from one.
    p_old = expit(logits - 0.7)
    old = np.prod(np.where(actions, p_old, 1 - p_old), axis=1)
    ratio = target / old
    advantage = reward - baseline
    use_gradient = np.where(advantage >= 0, ratio <= 1.2, ratio >= 0.8)
    unclipped = ratio * advantage * prefix[:, -1]
    assert old @ unclipped == pytest.approx(true_gradient, abs=1e-12)
    clipped = unclipped * use_gradient

    def normal_p(values, probability):
        # Exact standardized bias at the stated nominal independent draw count.
        mean = np.sum(values * probability)
        sd = np.sqrt(np.sum(probability * (values - mean)**2))
        return 2 * norm.sf(abs(mean - true_gradient) * np.sqrt(50_000) / sd)

    assert normal_p(group_grad, group_weight) > 0.05
    for values in (naive, bootstrap, fitted):
        assert normal_p(values.ravel(), weight) < 1e-6
    assert normal_p(clipped, old) < 1e-6


def test_8_tim_exact_tree_sequence_vs_token_is():
    from uac.math_core import (
        compute_ess,
        select_tim_mode,
        sequence_is_martingale_scores,
        token_is_martingale_scores,
    )

    actions, logits, score, likelihood, target, reward, m, q = _tree()
    p_sampler = expit(logits + np.array([0.16, -0.35, 0.24, 0.52, -0.41, 0.83]))
    sampler_likelihood = np.where(actions, p_sampler, 1 - p_sampler)
    sampler = sampler_likelihood.prod(axis=1)
    log_ratios = np.log(likelihood) - np.log(sampler_likelihood)
    mass, _ = _censor_outcomes(q)
    baseline = target @ reward
    true_gradient = target @ (reward * score.sum(axis=1))
    naive = sampler @ (q[:, -1] * (reward - baseline) * score.sum(axis=1))
    uncensored_naive = sampler @ ((reward - baseline) * score.sum(axis=1))
    assert abs(naive - uncensored_naive) > 1e-3

    for fn in (token_is_martingale_scores, sequence_is_martingale_scores):
        prefix = np.array([
            fn(token_score, log_ratio, checkpoint_indices=[1, 3, 5])
            for token_score, log_ratio in zip(score, log_ratios)
        ])
        censored = np.sum((sampler[:, None] * mass)
                          * _tree_censored_gradient(prefix, reward, m, q, baseline))
        uncensored = sampler @ ((reward - baseline) * prefix[:, -1])
        assert abs(censored - uncensored) < 1e-12
        if fn is token_is_martingale_scores:
            assert abs(censored - true_gradient) > 1e-3
        else:
            assert abs(censored - true_gradient) < 1e-12
    ess = compute_ess(np.log([1, 1, 4]) + 1000)
    assert ess == pytest.approx(2 / 3)
    assert select_tim_mode(ess) == "token_is"
    assert select_tim_mode(0.80) == "sequence_is"
