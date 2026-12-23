"""Sweep Stage A budgets, and optionally evaluate source-frozen model transfer."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_pilot_gate import _load_panels, synthetic_traces
from uac.eval.offline_replay import _match_budget, run_offline_replay
from uac.eval.pilot_report import PILOT_MODELS, SMARTMIX
from uac.features.belief_pipeline import PrefixBeliefPipeline
from uac.features.prefix_features import extract_checkpoint_features
from uac.math_core import (
    apply_reservation_policy, audit_passk_variance, smartmix_exact_ci,
    solve_convex_bellman, telescoping_aipcw_estimate, unbiased_passk_dp, wsr_betting_ci,
)


def _panel_arrays(traces, horizon):
    traces = sorted(traces, key=lambda item: item.key)
    grid = traces[0].checkpoints
    if any(t.checkpoints != grid or t.total_tokens > horizon for t in traces):
        raise ValueError("Transfer panels require a common checkpoint grid and valid horizon")
    ids = np.array([t.prompt_id for t in traces])
    _, counts = np.unique(ids, return_counts=True)
    r = int(counts[0])
    if any(counts != r) or any(t.rollout_idx != i % r for i, t in enumerate(traces)):
        raise ValueError("Transfer requires balanced panels with rollout indices 0..R-1")
    x, done = map(np.stack, zip(*(extract_checkpoint_features(t, grid, horizon) for t in traces)))
    observed = np.minimum(np.array([t.total_tokens for t in traces])[:, None], [*grid, horizon])
    return x, done, np.array([t.correct for t in traces]), ids, np.diff(observed, axis=1), grid, r, int(observed[:, 0].sum())


def _transfer(source, target, budgets, q_min, resamples, seed):
    (source_key, (source_traces, horizon)), (target_key, (target_traces, target_horizon)) = source, target
    if source_key[0] != target_key[0] or source_key[1] == target_key[1] or horizon != target_horizon:
        raise ValueError("Transfer requires different models with the same benchmark and horizon")
    x, done, y, ids, costs, grid, _, first = _panel_arrays(source_traces, horizon)
    xt, dt, yt, ids_t, ct, grid_t, r, first_t = _panel_arrays(target_traces, horizon)
    if grid != grid_t:
        raise ValueError("Source and target checkpoints differ")
    tasks = {row.prompt_id: (row.prompt_text, row.gold_answer) for row in source_traces}
    if any(row.prompt_id in tasks and tasks[row.prompt_id] != (row.prompt_text, row.gold_answer)
           for row in target_traces):
        raise ValueError("Shared prompt IDs must refer to the same questions and gold answers")
    overlap = len(set(ids) & set(ids_t))
    if first + costs.sum() <= 0 or first_t + ct.sum() <= 0:
        raise ValueError("Transfer requires nonempty token budgets on both panels")
    pipeline = PrefixBeliefPipeline(random_state=seed)
    pipeline.fit_predict_oof(x, done, y, ids, costs, grid)
    source_fit = pipeline.predict_frozen(x, done)
    # Target labels enter only when the full answer has already been observed.
    target_fit = pipeline.predict_frozen(xt, dt)
    mt = np.where(dt, yt[:, None], target_fit.m_seq)
    done_id = source_fit.done_state_id
    p, nu, cost = source_fit.markov_params

    def lookup(lam):
        if lam == 0:
            return np.ones(nu.shape)
        return solve_convex_bellman(nu, cost, p, lam, q_min, done_state_id=done_id).q_star

    for budget in budgets:
        _, source_spend, lam = _match_budget(
            lambda value: apply_reservation_policy(lookup(value), source_fit.states_seq, q_min, done_id),
            first, costs, first + costs.sum(), budget,
        )
        table = lookup(lam)
        q = apply_reservation_policy(table, target_fit.states_seq, q_min, done_id)
        floor = 1.0 if np.all(q == 1) else q_min
        rng = np.random.default_rng(seed)
        truth = float(yt.mean())
        estimates, savings, smart, wsr = [], [], [], []
        orders = [k for k in (1, 4, 8, 16) if 4 * k <= r]
        pass_values = {k: [] for k in orders}
        first_audit = None
        safe_counts = np.zeros(len(yt) // r)
        for _ in range(resamples):
            u = rng.random(len(yt))
            estimate, survived, var = telescoping_aipcw_estimate(mt, q, yt, u)
            estimates.append(float(estimate.mean()))
            savings.append(1 - (first_t + np.sum((u[:, None] <= q) * ct)) / (first_t + ct.sum()))
            smart.append(smartmix_exact_ci(estimate, mt, q, yt, survived, floor))
            matrix = estimate.reshape(-1, r)
            wsr.append(wsr_betting_ci(matrix.mean(axis=1), floor))
            if orders:
                moment, safe = audit_passk_variance(matrix, var.reshape(-1, r))
                if first_audit is None:
                    first_audit = moment
                safe_counts += safe
                for k in orders:
                    pass_values[k].append(unbiased_passk_dp(matrix, k)[1])

        def interval_summary(rows):
            lo, hi, half = rows[0]
            return {"first_draw": [float(lo), float(hi)], "first_draw_half_width": float(half),
                    "full_width": float(2 * np.mean(np.asarray(rows)[:, 2])),
                    "half_width": float(np.mean(np.asarray(rows)[:, 2]))}

        passk = {}
        if orders:
            audit = [{"prompt_id": pid, "m2_hat_i": float(v), "safe": bool(v < 1),
                      "mc_safe_fraction": float(rate / resamples)}
                     for pid, v, rate in zip(ids_t[::r], first_audit, safe_counts)]
            for k in orders:
                _, actual = unbiased_passk_dp(yt.reshape(-1, r), k)
                passk[str(k)] = {"mean_estimate": float(np.mean(pass_values[k])), "true_mean": float(actual),
                                 "mc_mse": float(np.mean((np.array(pass_values[k]) - actual)**2)),
                                 "per_prompt_audit": audit}
        yield {
            "benchmark": target_key[0], "source_model": source_key[1], "target_model": target_key[1],
            "target_budget_frac": budget, "source_expected_spend": source_spend,
            "target_expected_spend": float((first_t + np.sum(q * ct)) / (first_t + ct.sum())),
            "shared_prompt_count": overlap, "target_prompt_count": len(set(ids_t)),
            "mean_estimate": float(np.mean(estimates)), "true_mean": truth,
            "token_savings_pct": 100 * float(np.mean(savings)),
            "mse": float(np.mean((np.array(estimates) - truth)**2)),
            "smartmix": interval_summary(smart), "wsr": interval_summary(wsr), "passk": passk,
            "policy": {"q_star": table.tolist(), "q_min": q_min, "checkpoints": grid,
                       "l_max": horizon, "done_state_id": done_id, "lambda": lam,
                       "state_edges": [e.tolist() for e in pipeline.discretizer_.edges_],
                       "gamma_seq": source_fit.gamma_seq.tolist(),
                       "source_model": source_key[1], "source_benchmark": source_key[0],
                       "target_model": target_key[1]},
        }


def _render(payload):
    lines = ["# Stage A multi-budget evaluation", "",
             "Synthetic protocol check." if payload["synthetic"] else "Measured full-horizon trace replay.",
             "", "SmartMix targets finite-benchmark censoring error. WSR targets the population mean "
             "under the common conditional mean assumption for prompt averages. Within-model fold replay "
             "uses empirical-population coverage diagnostics. Transfer WSR requires independent target "
             "prompts for inference conditional on the fitted source policy. Shared prompts are reported.", "",
             "| Panel | Target % | Method | Expected spend % | Savings % | MSE | SmartMix full / half pp | WSR full / half pp |",
             "| --- | ---: | --- | ---: | ---: | ---: | --- | --- |"]

    def widths(full, half):
        return "—" if full is None else f"{100 * full:.2f} / {100 * half:.2f}"

    def passk_summary(passk):
        return "; ".join(f"@{k} estimate {row['mean_estimate']:.4f}, "
                         f"{100 * np.mean([p['mc_safe_fraction'] for p in row['per_prompt_audit']]):.1f}% safe"
                         for k, row in passk.items()) or "Unavailable for R < 4"

    audits = []
    for row in payload["results"]:
        panel = f"{row['benchmark']} / {row['model']}"
        target = 100 * row["target_budget_frac"]
        for name, m in row["methods"].items():
            sm = widths(m["ci_full_width"], m["ci_half_width"]) if name == SMARTMIX else "—"
            ws = widths(m["wsr_ci_full_width"], m["wsr_ci_half_width"])
            lines.append(f"| {panel} | {target:g} | {name} | {100 * m['expected_budget_frac']:.2f} | "
                         f"{m['token_savings_pct']:.2f} | {m['mse']:.6g} | {sm} | {ws} |")
        audits.append(f"- {panel}, {target:g}% target. {passk_summary(row['passk'])}.")
    lines += ["", "## Zero-shot transfer (M1 -> M2)", ""]
    for row in payload["transfer"]:
        sm, ws = row["smartmix"], row["wsr"]
        b = 100 * row["target_budget_frac"]
        lines += [f"- {row['source_model']} → {row['target_model']} on {row['benchmark']}, "
                  f"{b:g}% target. Source spend {100 * row['source_expected_spend']:.2f}%, "
                  f"target spend {100 * row['target_expected_spend']:.2f}%, "
                  f"{row['shared_prompt_count']} shared prompt IDs. "
                  f"SmartMix {widths(sm['full_width'], sm['half_width'])} pp and "
                  f"WSR {widths(ws['full_width'], ws['half_width'])} pp (full / half)."]
        audits.append(f"- Transfer, {b:g}% target. {passk_summary(row['passk'])}.")
    return "\n".join([*lines, "", "## Unbiased pass@k and per-prompt variance audit", "",
                      *audits, "", "The JSON contains each prompt's m2_hat_i and safe fraction.", ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dirs", nargs="+", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--target-dir", type=Path)
    parser.add_argument("--gate-metrics", type=Path, help="Measured Gate 2 GO JSON for real panels")
    parser.add_argument("--budgets", default="0.50,0.60,0.70")
    parser.add_argument("--q-min", type=float, default=0.20)
    parser.add_argument("--n-resamples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-md", type=Path, default=Path("artifacts/eval/stage_a_summary.md"))
    parser.add_argument("--output-json", type=Path, default=Path("artifacts/eval/stage_a_metrics.json"))
    parser.add_argument("--dry-run-synthetic", action="store_true")
    args = parser.parse_args(argv)
    budgets = list(dict.fromkeys(float(v) for v in args.budgets.split(",")))
    transfer_dirs = [p for p in (args.source_dir, args.target_dir) if p is not None]
    outputs = {args.output_md.resolve(), args.output_json.resolve()}
    if (not all(0 < b <= 1 for b in budgets) or not 0.20 <= args.q_min <= 1
            or args.n_resamples < 1 or args.seed < 0 or len(outputs) != 2
            or len(transfer_dirs) == 1
            or (args.dry_run_synthetic and (args.trace_dirs or transfer_dirs))):
        parser.error("Invalid budgets, paths, seed or resamples. Supply both transfer directories together.")
    directories = args.trace_dirs or transfer_dirs
    if args.dry_run_synthetic:
        panels = {("MATH-500", model): (list(synthetic_traces(
            model, "MATH-500", 12, 4, seed=args.seed,
        )), 16384) for model in PILOT_MODELS}
        transfer = tuple(panels.items())
        synthetic = True
    else:
        if not directories:
            parser.error("Supply --trace-dirs or a pair of transfer directories")
        panels, synthetic = _load_panels(directories, None)
        if not synthetic:
            if not args.gate_metrics or args.gate_metrics.resolve() in outputs:
                parser.error("Real Stage A requires a separate measured --gate-metrics file")
            gate = json.loads(args.gate_metrics.read_text(encoding="utf-8"))
            if gate.get("gate2") != "GO" or gate.get("synthetic") is not False:
                parser.error("Phase 3 is locked until a real Gate 2 GO")
        transfer = []
        for p in transfer_dirs:
            entries, source_synthetic = _load_panels([p], None)
            if len(entries) != 1 or source_synthetic != synthetic:
                parser.error("Each transfer directory must identify one comparable panel")
            transfer.append(next(iter(entries.items())))
    results = [run_offline_replay(traces, budget, args.q_min, args.n_resamples, args.seed, l_max=horizon)
               for _, (traces, horizon) in sorted(panels.items()) for budget in budgets]
    payload = {"synthetic": synthetic, "budgets": budgets, "q_min": args.q_min,
               "n_resamples": args.n_resamples, "seed": args.seed, "results": results,
               "trace_dirs": [str(p.resolve()) for p in directories],
               "transfer_dirs": [str(p.resolve()) for p in transfer_dirs],
               "transfer": list(_transfer(*transfer, budgets, args.q_min, args.n_resamples, args.seed))
               if transfer else []}
    for path, content in ((args.output_md, _render(payload)), (args.output_json,
                           json.dumps(payload, indent=2, allow_nan=False) + "\n")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
