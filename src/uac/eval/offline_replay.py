"""Stage A offline replay over a balanced panel of full-horizon rollouts."""

from dataclasses import dataclass

import numpy as np

from uac.data.math_verifier import is_answer_correct
from uac.data.trace_io import validate_checkpoints
from uac.features.belief_pipeline import PrefixBeliefPipeline
from uac.features.prefix_features import extract_checkpoint_features
from uac.math_core import (
    apply_reservation_policy,
    audit_passk_variance,
    estimate_markov_parameters,
    gpt_psi_aipcw_ci,
    smartmix_exact_ci,
    solve_convex_bellman,
    solve_k1_asi,
    solve_weighted_l2_pava,
    telescoping_aipcw_estimate,
    unbiased_passk_dp,
    wsr_betting_ci,
)

METHOD_NAMES = (
    "full_horizon_oracle",
    "uniform_prompt_subsampling",
    "hard_truncation",
    "belt_deterministic_stopping",
    "pure_ipcw",
    "k1_asi",
    "static_l2_pava",
    "ours_bellman_gpt_ci",
    "ours_bellman_smartmix",
)
_BUDGET_TOLERANCE = 0.005


@dataclass(frozen=True)
class Allocation:
    q: np.ndarray
    beliefs: np.ndarray
    expected_budget_frac: float
    tuning: dict


def _match_budget(policy, first_cost, costs, total, target):
    def evaluate(lam):
        q = policy(lam)
        budget = (first_cost + np.sum(q * costs)) / total
        return q, float(budget)

    q_lo, budget_lo = evaluate(0.0)
    if budget_lo <= target:
        return q_lo, budget_lo, 0.0
    hi = 1.0
    q_hi, budget_hi = evaluate(hi)
    while budget_hi > target and hi < 2**50:
        hi *= 2
        q_hi, budget_hi = evaluate(hi)
    if budget_hi > target:
        return q_hi, budget_hi, hi
    lo = 0.0
    for _ in range(36):
        mid = (lo + hi) / 2
        q, budget = evaluate(mid)
        if abs(budget - target) <= 1e-5:
            return q, budget, mid
        if budget > target:
            lo, q_lo, budget_lo = mid, q, budget
        else:
            hi, q_hi, budget_hi = mid, q, budget
    if target - budget_hi <= budget_lo - target:
        return q_hi, budget_hi, hi
    return q_lo, budget_lo, lo


def _static_parameters(m, y, costs):
    following = np.column_stack((m[:, 1:], y))
    gain = (y[:, None] - m)**2 - (y[:, None] - following)**2
    return np.maximum(0.0, gain.mean(axis=0)), costs.mean(axis=0)


def _allocations(beliefs, y, first_cost, total, target, q_min):
    m, states, done, costs = (
        beliefs.m_seq, beliefs.states_seq, beliefs.done_mask, beliefs.interval_costs,
    )
    done_id, n_states = beliefs.done_state_id, beliefs.n_states
    ipcw_beliefs = np.where(done, y[:, None], 0.0)
    training = {name: [] for name in ("pure_ipcw", "k1_asi", "static_l2_pava", "bellman")}
    for fold in beliefs.folds:
        train = fold.train_indices
        tm, ts, ty, tc = fold.training_beliefs, fold.training_states, y[train], costs[train]
        test, vs = fold.test_indices, states[fold.test_indices]
        ipcw_m = np.where(done[train], ty[:, None], 0.0)
        p, nu, cost = estimate_markov_parameters(ts, ty, ipcw_m, tc, n_states, done_id,
                                                 min_volatility=0)
        training["pure_ipcw"].append((test, vs, (p, nu, cost)))
        _, nu1, cost1 = estimate_markov_parameters(
            ts[:, :1], ty, tm[:, :1], tc.sum(axis=1, keepdims=True),
            n_states, done_id, min_volatility=0,
        )
        training["k1_asi"].append((test, vs, (nu1[0], cost1[0])))
        training["static_l2_pava"].append((test, vs, _static_parameters(tm, ty, tc)))
        training["bellman"].append((test, vs, fold.markov_params))

    allocations = {}
    for method, folds in training.items():
        def policy(lam):
            if lam == 0:
                return np.ones_like(m)
            q = np.empty_like(m)
            for rows, state, params in folds:
                if method == "k1_asi":
                    nu, cost = params
                    q[rows] = solve_k1_asi(nu, cost, lam, q_min)[state[:, :1]]
                elif method == "static_l2_pava":
                    schedule = solve_weighted_l2_pava(*params, lam, q_min)
                    q[rows] = np.minimum.accumulate(np.where(done[rows], 1.0, schedule), axis=1)
                else:
                    p, nu, cost = params
                    solution = solve_convex_bellman(nu, cost, p, lam, q_min, done_state_id=done_id)
                    q[rows] = apply_reservation_policy(solution.q_star, state, q_min, done_id)
            return q

        q, budget, lam = _match_budget(policy, first_cost, costs, total, target)
        # A K=1 stop cannot use later beliefs. Survival at c1 observes the full suffix.
        if method == "k1_asi":
            q = q[:, :1]
            method_beliefs = m[:, :1]
        else:
            method_beliefs = ipcw_beliefs if method == "pure_ipcw" else m
        allocations[method] = Allocation(q, method_beliefs, budget, {"lambda": lam})
    return allocations


def _deterministic_controls(m, done, y, lengths, checkpoints, prefix_correct, target):
    observations = np.minimum(lengths[:, None], checkpoints)
    stops = np.column_stack((observations, lengths))
    answers = np.column_stack((prefix_correct, y))
    k_max = m.shape[1]
    fractions = stops.sum(axis=0) / lengths.sum()

    def distance(budget):
        return abs(budget - target), budget > target

    hard_stop = min(range(k_max + 1), key=lambda k: distance(fractions[k]))
    hard = (answers[:, hard_stop], float(fractions[hard_stop]), {
        "tokens": int(checkpoints[hard_stop]) if hard_stop < k_max else None,
    })
    # ponytail: finite threshold mesh. Refine the grid if BELT needs a closer
    # discrete budget match. Retain its measured budget even when unmatched.
    grid = np.linspace(0, 0.5, 26)
    rows = np.arange(len(y))
    best = None
    for lo in grid:
        for hi in 1 - grid:
            stop_mask = ~done & ((m < lo) | (m > hi))
            first = np.where(stop_mask.any(axis=1), stop_mask.argmax(axis=1), k_max)
            budget = float(stops[rows, first].sum() / lengths.sum())
            if best is None or distance(budget) < distance(best[1]):
                best = (answers[rows, first], budget, {"tau_lo": float(lo), "tau_hi": float(hi)})
    return hard, best


def _summary(estimates, true_mean, savings, budget, target, tuning, **extra):
    estimates, savings = np.asarray(estimates), np.asarray(savings)
    errors = estimates - true_mean
    mse = float(np.mean(errors**2))
    return {
        "mean_estimate": float(estimates.mean()),
        "true_mean": float(true_mean),
        "bias": float(errors.mean()),
        "rmse": float(np.sqrt(mse)),
        "mse": mse,
        "token_savings_pct": float(savings.mean()),
        "p95_token_savings_pct": float(np.percentile(savings, 95)),
        "expected_budget_frac": budget,
        "budget_gap_pp": 100 * (budget - target),
        "matched_budget": abs(budget - target) <= _BUDGET_TOLERANCE,
        "tuning": tuning,
        **dict.fromkeys(("ci_full_width", "ci_half_width", "ci_coverage",
                         "wsr_ci_full_width", "wsr_ci_half_width", "wsr_ci_coverage")),
        **extra,
    }


def _ci_summary(intervals, truth, prefix=""):
    runs = np.asarray(intervals)
    half = float(runs[:, 2].mean())
    return {
        f"{prefix}ci_full_width": 2 * half,
        f"{prefix}ci_half_width": half,
        f"{prefix}ci_coverage": float(((runs[:, 0] <= truth) & (truth <= runs[:, 1])).mean()),
    }


def _volatility(m, y, done):
    following = np.column_stack((m[:, 1:], y))
    gain = (y[:, None] - m)**2 - (y[:, None] - following)**2
    bins = np.minimum((10 * m).astype(int), 9)
    deciles = []
    for j in range(10):
        by_checkpoint = [gain[(bins[:, k] == j) & ~done[:, k], k] for k in range(m.shape[1])]
        deciles.append({
            "lo": j / 10, "hi": (j + 1) / 10,
            "count": [len(bucket) for bucket in by_checkpoint],
            "nu": [float(bucket.mean()) if bucket.size else None for bucket in by_checkpoint],
        })
    tail = ~done[:, 0] & ((m[:, 0] <= 0.1) | (m[:, 0] >= 0.9))
    flips = int(np.count_nonzero(tail & ((m[:, 0] >= 0.5) != y)))
    return deciles, {"count": int(tail.sum()), "flips": flips,
                     "p_tail": float(flips / tail.sum()) if tail.any() else None}


def run_offline_replay(
    traces, target_budget_frac=0.60, q_min=0.20, n_resamples=500, seed=42,
    n_active_states=4, classifier="logistic", l_max=16384,
):
    """Run nine methods with paired censoring draws and fold-trained allocations."""
    if (not 0 < target_budget_frac <= 1 or not 0.20 <= q_min <= 1
            or type(n_resamples) is not int or n_resamples < 1):
        raise ValueError("Require budget in (0, 1], q_min in [0.20, 1] and positive n_resamples")
    traces = sorted(traces, key=lambda t: t.key)
    if not traces:
        raise ValueError("At least one trace is required")
    first = traces[0]
    checkpoints = np.array(first.checkpoints)
    validate_checkpoints(first.checkpoints, l_max)
    if any((t.benchmark, t.model, t.checkpoints) != (first.benchmark, first.model, first.checkpoints)
           or t.total_tokens > l_max for t in traces):
        raise ValueError("Replay requires one benchmark, model, checkpoint schedule and valid horizon")
    prompt_ids, r_counts = np.unique([t.prompt_id for t in traces], return_counts=True)
    n_prompts, r = len(prompt_ids), int(r_counts[0])
    if np.any(r_counts != r) or any(t.rollout_idx != i % r for i, t in enumerate(traces)):
        raise ValueError("Replay requires a complete balanced panel with rollout indices 0..R-1")
    y = np.array([t.correct for t in traces], dtype=float)
    lengths = np.array([t.total_tokens for t in traces])
    total = lengths.sum()
    if total <= 0:
        raise ValueError("Cannot measure token budgets for an all-empty panel")
    observed = np.minimum(lengths[:, None], np.r_[checkpoints, l_max])
    first_cost, costs = observed[:, 0].sum(), np.diff(observed, axis=1)
    x, done = map(np.stack, zip(*(extract_checkpoint_features(t, first.checkpoints, l_max) for t in traces)))
    pipeline = PrefixBeliefPipeline(n_active_states=n_active_states, classifier=classifier, random_state=seed)
    beliefs = pipeline.fit_predict_oof(
        x, done, y, np.repeat(prompt_ids, r), costs, first.checkpoints,
    )
    allocations = _allocations(beliefs, y, first_cost, total, target_budget_frac, q_min)
    if first.benchmark == "LiveCodeBench":
        prefix_correct = np.zeros(done.shape)
        for row, trace in enumerate(traces):
            for k in np.flatnonzero(lengths[row] > checkpoints):
                saved = trace.checkpoint_features[k] if trace.checkpoint_features else None
                score = saved.get("code_correct") if isinstance(saved, dict) else None
                if type(score) is not int or score not in (0, 1):
                    raise ValueError(f"Missing judged LiveCodeBench prefix at {trace.key!r}, c={checkpoints[k]}")
                prefix_correct[row, k] = score
    else:
        prefix_correct = np.array([
            [is_answer_correct(draft, t.gold_answer, t.benchmark) for draft in
             (t.checkpoint_answers or [None] * len(checkpoints))]
            for t in traces
        ], dtype=float)
    prefix_correct = np.where(lengths[:, None] <= checkpoints, y[:, None], prefix_correct)
    hard, belt = _deterministic_controls(
        beliefs.m_seq, done, y, lengths, checkpoints, prefix_correct, target_budget_frac,
    )
    truth = float(y.mean())
    methods = {"full_horizon_oracle": _summary([truth], truth, [0], 1.0, target_budget_frac, {})}
    for name, (est, frac, tuning) in zip(METHOD_NAMES[2:4], (hard, belt)):
        methods[name] = _summary([est.mean()], truth, [100 * (1 - frac)], frac, target_budget_frac, tuning)

    rng = np.random.default_rng(seed)
    sampling_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    est = {name: [] for name in (*allocations, METHOD_NAMES[1])}
    savings = {name: [] for name in est}
    smartmix, gpt_psi, wsr, wsr_empirical = [], [], [], []
    orders = [k for k in (1, 4, 8, 16) if r >= 4 * k]
    passk_runs = {k: [] for k in orders}
    audited_moments = []
    first_moment = None
    for _ in range(n_resamples):
        u = rng.random(len(y))       # Independent uniforms across sibling rollouts.
        keep = rng.random(n_prompts) <= target_budget_frac
        est[METHOD_NAMES[1]].append((y.reshape(-1, r).mean(axis=1) * keep).mean() / target_budget_frac)
        savings[METHOD_NAMES[1]].append(100 * (1 - lengths.reshape(-1, r).sum(axis=1) @ keep / total))
        for name, a in allocations.items():
            estimate, survive, variance = telescoping_aipcw_estimate(a.beliefs, a.q, y, u)
            remaining = costs.sum(axis=1, keepdims=True) if name == "k1_asi" else costs
            spent = first_cost + np.sum((u[:, None] <= a.q) * remaining)
            est[name].append(estimate.mean())
            savings[name].append(100 * (1 - spent / total))
            if name != "bellman":
                continue
            ci_floor = 1.0 if np.all(a.q == 1) else q_min
            smartmix.append(smartmix_exact_ci(estimate, a.beliefs, a.q, y, survive, ci_floor))
            gpt_psi.append(gpt_psi_aipcw_ci(estimate, variance, ci_floor))
            prompt_values = estimate.reshape(-1, r).mean(axis=1)
            wsr.append(wsr_betting_ci(prompt_values[sampling_rng.permutation(n_prompts)], ci_floor))
            # An independent resampling experiment has an empirical population
            # with a known mean, one outcome cluster per sampled prompt.
            sample = sampling_rng.integers(n_prompts, size=n_prompts)
            rows = (sample[:, None] * r + np.arange(r)).ravel()
            bootstrap, _, _ = telescoping_aipcw_estimate(
                a.beliefs[rows], a.q[rows], y[rows], sampling_rng.random(len(rows)),
            )
            wsr_empirical.append(wsr_betting_ci(bootstrap.reshape(-1, r).mean(axis=1), ci_floor))
            if orders:
                matrix = estimate.reshape(-1, r)
                m2, safe = audit_passk_variance(matrix, variance.reshape(-1, r))
                if first_moment is None:
                    first_moment = m2
                audited_moments.append(safe)
                for k in orders:
                    _, mean = unbiased_passk_dp(matrix, k)
                    passk_runs[k].append(float(mean))
    uniform = METHOD_NAMES[1]
    methods[uniform] = _summary(est[uniform], truth, savings[uniform], target_budget_frac,
                                target_budget_frac, {"inclusion_probability": target_budget_frac})
    for name in ("pure_ipcw", "k1_asi", "static_l2_pava"):
        a = allocations[name]
        methods[name] = _summary(est[name], truth, savings[name], a.expected_budget_frac,
                                 target_budget_frac, a.tuning)
    a = allocations["bellman"]
    wsr_metrics = _ci_summary(wsr, truth, prefix="wsr_")
    wsr_metrics["wsr_ci_coverage"] = _ci_summary(wsr_empirical, truth)["ci_coverage"]
    for name, intervals in zip(METHOD_NAMES[-2:], (gpt_psi, smartmix)):
        extra = _ci_summary(intervals, truth)
        if name == METHOD_NAMES[-1]:
            extra.update(wsr_metrics)
        methods[name] = _summary(est["bellman"], truth, savings["bellman"], a.expected_budget_frac,
                                 target_budget_frac, a.tuning, **extra)

    for result in methods.values():
        for label, baseline in (("uniform", uniform), ("ipcw", "pure_ipcw"), ("k1_asi", "k1_asi")):
            result[f"mse_ratio_vs_{label}"] = (
                methods[baseline]["mse"] / result["mse"] if result["mse"] > 0 else None
            )

    passk = {}
    audit = []
    if orders:
        safe_rate = np.mean(audited_moments, axis=0)
        audit = [
            {"prompt_id": prompt, "m2_hat_i": float(v), "safe": bool(v < 1),
             "mc_safe_fraction": float(rate)}
            for prompt, v, rate in zip(prompt_ids.tolist(), first_moment, safe_rate)
        ]
    for k in orders:
        _, true_passk = unbiased_passk_dp(y.reshape(-1, r), k)
        true_passk = float(true_passk)
        passk[str(k)] = {
            "mean_estimate": float(np.mean(passk_runs[k])),
            "true_mean": true_passk,
            "mc_mse": float(np.mean((np.asarray(passk_runs[k]) - true_passk)**2)),
            "mean_safe_fraction": float(np.mean(audited_moments)),
            "per_prompt_audit": audit,
        }
    deciles, tail = _volatility(beliefs.m_seq, y, beliefs.done_mask)
    return {
        "benchmark": first.benchmark, "model": first.model, "n_prompts": n_prompts,
        "rollouts_per_prompt": r, "n_rollouts": len(y), "checkpoints": first.checkpoints,
        "l_max": l_max, "target_budget_frac": target_budget_frac, "q_min": q_min,
        "n_resamples": n_resamples, "seed": seed, "classifier": classifier,
        "n_active_states": n_active_states, "budget_tolerance_pp": 100 * _BUDGET_TOLERANCE,
        "full_horizon_tokens": int(total),
        "methods": {name: methods[name] for name in METHOD_NAMES},
        "passk": passk, "belief_volatility": deciles, **tail,
    }
