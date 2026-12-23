"""Booktabs exports for evaluation, runtime and training diagnostics."""

from pathlib import Path
from statistics import fmean

from . import ARM_LABELS, METHOD_LABELS, panel_rows, vllm_label, vllm_modes

_ESCAPES = str.maketrans({
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
})


def _escape(text):
    return str(text).translate(_ESCAPES)


def _number(value, scale=1):
    return "--" if value is None else f"{value * scale:.2f}"


def _write(path, caption, headers, rows, synthetic):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["% SYNTHETIC DRY-RUN DATA — DO NOT SUBMIT" if synthetic else "% Generated from input metrics.",
             r"\begin{table*}[t]", r"\centering", r"\small", r"\caption{" + (
                 r"\textbf{Synthetic dry-run data.} " if synthetic else "") + _escape(caption) + "}",
             r"\begin{tabular}{@{}l" + "r" * (len(headers) - 1) + "@{}}", r"\toprule",
             " & ".join(map(_escape, headers)) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(_escape, row)) + r" \\" for row in rows)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_stage_a_table(stage_a_metrics, out_tex):
    panel = panel_rows(stage_a_metrics)
    rows = []
    for result in panel:
        for method, name in METHOD_LABELS.items():
            m = result["methods"][method]
            rows.append((name, _number(result["target_budget_frac"], 100),
                         _number(m["expected_budget_frac"], 100), _number(m["token_savings_pct"]),
                         _number(m["rmse"], 100), _number(m["ci_full_width"], 100),
                         _number(m["ci_half_width"], 100), _number(m["ci_coverage"], 100)))
    _write(out_tex, f"{panel[0]['benchmark']} / {panel[0]['model']}. "
           "Finite-benchmark intervals and censoring replay coverage.",
           ("Method", "Target (%)", "Expected (%)", "Saved (%)", "RMSE (pp)", "Full (pp)",
            "Half (pp)", "Cover (%)"), rows, stage_a_metrics["synthetic"])


def export_vllm_audit_table(vllm_metrics, out_tex):
    rows = []
    for mode, status, results in vllm_modes(vllm_metrics):
        if not results:
            rows.append((vllm_label(mode, results), "--", "--", "--", "--", status))
        for row in sorted(results, key=lambda x: x["concurrency"]):
            p = row["parity"]
            rows.append((vllm_label(mode, [row]), row["concurrency"], _number(row["runtime"]["speedup_vs_full"]),
                         _number(p["eps_fp"], 100), p["matched_surviving_count"],
                         "Yes" if p["certified_exact"] else "No"))
    _write(out_tex, "Speedup relative to full live generation and exact token parity among matched survivors.",
           ("Mode", "Concurrency", "Speedup", "Mismatch (%)", "Matched", "Certified / status"), rows,
           vllm_metrics["synthetic"])


def export_rlvr_summary_table(rlvr_summary, out_tex):
    """Summarize observed steps. Expect a provenance flag and per-arm step logs."""
    arms = rlvr_summary["arms"]
    have_lengths = all("rollouts" in row for logs in arms.values() for row in logs)
    rows = []
    for arm, name in ARM_LABELS.items():
        logs = arms.get(arm, [])
        if not logs:
            rows.append((name, "--", "--", "--", "--", "--"))
            continue
        last = max(logs, key=lambda row: row["step"])
        tokens = (sum(row["observed_tokens"] for row in logs) / sum(row["rollouts"] for row in logs)
                  if have_lengths else fmean(row["observed_tokens"] for row in logs))
        rows.append((name, len(logs), _number(last["reward_estimate"]),
                     _number(fmean(row["reward_estimate"] for row in logs)), _number(tokens),
                     _number(fmean(row["ess"] for row in logs))))
    _write(out_tex, "Training diagnostics over available optimizer steps. Dashes indicate missing arms.",
           ("Arm", "Steps", "Last reward", "Mean reward",
            "Tokens / rollout" if have_lengths else "Tokens / step", "Mean ESS"),
           rows, rlvr_summary["synthetic"])