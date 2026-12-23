"""Write pilot decisions, Stage A comparisons and machine-readable metrics."""

import json
from pathlib import Path

PILOT_MODELS = ("Qwen/Qwen3-1.7B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
PILOT_PANELS = {"MATH-500": (500, 4, 30.0), "AIME24": (30, 32, 40.0)}
SMARTMIX = "ours_bellman_smartmix"


def _fmt(value, scale=1, precision=3):
    return "—" if value is None else f"{value * scale:.{precision}f}"


def _check(name, value, threshold, relation, units=""):
    passed = value is not None and (value >= threshold if relation == ">=" else value <= threshold)
    return {"check": name, "value": value, "relation": relation,
            "threshold": threshold, "units": units, "passed": passed}


def _checks(entry):
    method = entry["methods"][SMARTMIX]
    prompts, rollouts, savings = PILOT_PANELS[entry["benchmark"]]
    matched = all(entry["methods"][name]["matched_budget"] for name in
                  ("uniform_prompt_subsampling", "pure_ipcw", "k1_asi", SMARTMIX))
    return [
        _check("Prompt count", entry["n_prompts"], prompts, ">="),
        _check("Rollouts per prompt", entry["rollouts_per_prompt"], rollouts, ">="),
        _check("SmartMix and MSE baselines matched budget", int(matched), 1, ">="),
        _check("Token savings", method["token_savings_pct"], savings, ">=", "%"),
        _check("MSE ratio vs Uniform Prompt Subsampling", method["mse_ratio_vs_uniform"], 2.0, ">=", "×"),
        _check("MSE ratio vs Pure IPCW", method["mse_ratio_vs_ipcw"], 1.5, ">=", "×"),
        _check("MSE ratio vs K=1 ASI", method["mse_ratio_vs_k1_asi"], 1.5, ">=", "×"),
        _check("SmartMix 95% CI full width", 100 * method["ci_full_width"], 2.5, "<=", "pp"),
    ]


def generate_pilot_gate_report(results, output_md_path, output_json_path=None):
    """Write the report and optional strict JSON. Return the emitted payload."""
    payload = dict(results) if isinstance(results, dict) else {"results": list(results)}
    panels = payload["results"]
    synthetic = bool(payload.get("synthetic"))
    stage_a = payload.get("stage") == "stage_a"
    actual = {(item["benchmark"], item["model"]) for item in panels}
    expected = {(benchmark, model) for benchmark in PILOT_PANELS for model in PILOT_MODELS}
    missing = sorted(expected - actual)
    passed, tail_passed = True, True
    described = []
    for entry in panels:
        cohort = (entry["benchmark"], entry["model"])
        checks = _checks(entry) if cohort in expected and not stage_a else []
        tail = _check("Phase 5 tail flip rate (p_tail)", entry["p_tail"], 0.03, "<=")
        if checks:
            passed &= all(check["passed"] for check in checks)
            tail_passed &= tail["passed"]
        described.append({**entry, "gate2_checks": checks, "phase5_tail_check": tail})
    gate2 = ("NOT_EVALUATED" if synthetic or stage_a else
             "GO" if passed and not missing else "NO_GO")
    phase5 = ("NOT_EVALUATED" if synthetic or stage_a else
              "UNLOCKED" if gate2 == "GO" and tail_passed else "LOCKED")
    payload.update(results=described, synthetic=synthetic, gate2=gate2,
                   phase5=phase5, missing_pilot_panels=[] if stage_a else missing)
    lines = [
        "# Stage A matched-budget offline evaluation" if stage_a else "# Phase 2 pilot gate report",
        "",
        f"**Gate 2 Go/No-Go** {gate2}",
        "",
        f"**Phase 5 RLVR unlock** {phase5}",
        "",
    ]
    if synthetic:
        lines += ["Synthetic traces exercise the pipeline. Gate decisions require measured pilot traces.", ""]
    if missing and not stage_a:
        lines += ["Missing pilot panels", ""] + [f"- {bench} / {model}" for bench, model in missing] + [""]
    lines += [
        "SmartMix and GPT ψ target the finite benchmark under independent rollout censoring. "
        "WSR uses prompt averages as the observations and requires a common conditional mean. "
        "Its reported coverage comes from independent prompt resampling under the fitted empirical "
        "population. Population validity for real prompts requires a frozen policy and independent "
        "evaluation prompts, or a justified common-mean design.",
        "",
        "The oracle spends the full horizon. Adaptive expected budgets are calibrated retrospectively "
        "from replay token costs. Hard truncation selects an available checkpoint or the full horizon. "
        "BELT and hard truncation score the answer visible when stopped and may miss the budget.",
        "",
        "The tail contains active first-checkpoint beliefs at or beyond 0.1/0.9. A flip means the "
        "thresholded first belief disagrees with the terminal correctness label. Missing tails "
        "leave the tail check unverified.",
        "",
    ]

    for entry in described:
        method = entry["methods"][SMARTMIX]
        lines += [
            f"## {entry['benchmark']} / {entry['model']}",
            "",
            f"{entry['n_prompts']} prompts × {entry['rollouts_per_prompt']} rollouts, "
            f"{entry['n_resamples']} censoring resamples, {_fmt(entry['target_budget_frac'], 100, 1)}% target spend.",
            "",
            "### Gate 2 checklist" if not stage_a else "### First-checkpoint tail diagnostic",
            "",
            "| Check | Measured | Required | Status |",
            "| --- | ---: | ---: | --- |",
        ]
        for check in (*entry["gate2_checks"], entry["phase5_tail_check"]):
            status = "Diagnostic" if synthetic or stage_a else "PASS" if check["passed"] else "FAIL"
            units = check["units"]
            lines.append(f"| {check['check']} | {_fmt(check['value'])}{units} | "
                         f"{check['relation']} {_fmt(check['threshold'])}{units} | {status} |")
        lines += [
            "",
            f"SmartMix 95% CI **full width** {_fmt(method['ci_full_width'], 100)} pp, "
            f"**half-width** {_fmt(method['ci_half_width'], 100)} pp. "
            f"Tail flips {entry['flips']} of {entry['count']} active extreme-belief rollouts.",
            "",
            "### Nine-method comparison",
            "",
            "| Method | Mean | Truth | Bias | RMSE | MSE | × Uniform | × IPCW | × ASI | "
            "Savings % | P95 savings % | Expected spend % | Match | CI full / half pp | CI cov. % | "
            "WSR full / half pp | WSR empirical cov. % |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | --- | ---: | ---: | ---: | ---: |",
        ]
        for name, metrics in entry["methods"].items():
            points = " | ".join(_fmt(metrics[k], precision=6) for k in
                                ("mean_estimate", "true_mean", "bias", "rmse", "mse"))
            ratios = " | ".join(_fmt(metrics[f"mse_ratio_vs_{k}"]) for k in ("uniform", "ipcw", "k1_asi"))
            spend = " | ".join(_fmt(metrics[k], 100 if k == "expected_budget_frac" else 1)
                               for k in ("token_savings_pct", "p95_token_savings_pct", "expected_budget_frac"))
            match = "Reference" if name == "full_horizon_oracle" else "Yes" if metrics["matched_budget"] else "No"
            ci = f"{_fmt(metrics['ci_full_width'], 100)} / {_fmt(metrics['ci_half_width'], 100)}"
            wsr = f"{_fmt(metrics['wsr_ci_full_width'], 100)} / {_fmt(metrics['wsr_ci_half_width'], 100)}"
            lines.append(f"| {name} | {points} | {ratios} | {spend} | {match} | {ci} | "
                         f"{_fmt(metrics['ci_coverage'], 100)} | {wsr} | {_fmt(metrics['wsr_ci_coverage'], 100)} |")
        lines += [
            "",
            "### Belief-volatility by decile",
            "",
            "Cells show mean Brier gain (number of active rollouts).",
            "",
            "| Belief decile | " + " | ".join(f"c={c}" for c in entry["checkpoints"]) + " |",
            "| --- |" + " ---: |" * len(entry["checkpoints"]),
        ]
        for row in entry["belief_volatility"]:
            values = " | ".join(f"{_fmt(nu, precision=5)} ({n})" for nu, n in zip(row["nu"], row["count"]))
            lines.append(f"| {row['lo']:.1f}–{row['hi']:.1f} | {values} |")
        if entry["passk"]:
            lines += [
                "",
                "### Unbiased pass@k and variance audit",
                "",
                "| k | Unclipped estimate | Full-trace value | MC MSE | Mean % with m2_hat_i < 1 |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
            for k, audit in entry["passk"].items():
                lines.append(f"| {k} | {_fmt(audit['mean_estimate'], precision=6)} | "
                             f"{_fmt(audit['true_mean'], precision=6)} | {_fmt(audit['mc_mse'], precision=6)} | "
                             f"{_fmt(audit['mean_safe_fraction'], 100, 2)} |")
            lines += ["", "The JSON lists each prompt’s first-draw m2_hat_i and its Monte Carlo safe fraction."]
        lines.append("")

    md = Path(output_md_path)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if output_json_path is not None:
        path = Path(output_json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return payload
