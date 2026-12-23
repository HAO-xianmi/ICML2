"""Publication figures from the pilot, Stage A, vLLM and RLVR reports."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from . import ARM_LABELS, METHOD_LABELS, panel_rows, vllm_label, vllm_modes

COLORS = ("#0072B2", "#D55E00", "#009E73", "#6A3D9A", "#A66A00", "#2E8599", "#21242B")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "x", "o")
LINES = ("-", "--", "-.", ":")
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#63717D", "axes.axisbelow": True, "axes.grid": True,
    "grid.color": "#DDE3E8", "grid.linewidth": 0.6, "axes.grid.axis": "y",
    "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 42,
}
SYNTHETIC = "SYNTHETIC DRY-RUN DATA — DO NOT SUBMIT"


def _save(fig, out_prefix, synthetic, context=""):
    if synthetic or context:
        title = "\n".join(part for part in (SYNTHETIC if synthetic else "", context) if part)
        fig.suptitle(title, fontsize=9, color="#8B2D28" if synthetic else "#374151")
    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    try:
        for suffix in (".pdf", ".png"):
            fig.savefig(f"{prefix}{suffix}", dpi=300, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)


def _context(row):
    return f"{row['benchmark']} · {row['model']}"


def _percent(ax, axis="y"):
    getattr(ax, f"{axis}axis").set_major_formatter(PercentFormatter(xmax=100))


@plt.rc_context(STYLE)
def plot_belief_volatility_deciles(pilot_metrics, out_prefix):
    row = min(panel_rows(pilot_metrics), key=lambda x: abs(x["target_budget_frac"] - 0.60))
    deciles = row["belief_volatility"]
    mid = [(d["lo"] + d["hi"]) / 2 for d in deciles]
    fig, ax = plt.subplots(figsize=(7.0, 3.5), layout="constrained")
    for k, checkpoint in enumerate(row["checkpoints"]):
        values = [np.nan if d["nu"][k] is None else d["nu"][k] for d in deciles]
        ax.plot(mid, values, label=f"{checkpoint:,}", marker=MARKERS[k % len(MARKERS)],
                color=COLORS[k % len(COLORS)], ls=LINES[k % len(LINES)], ms=3, lw=1.25)
    calibration = np.linspace(0, 1, 101)
    ax.plot(calibration, calibration * (1 - calibration), ":", color="#63717D",
            lw=1.1, label="Calibrated envelope")
    ax.axhline(0, color="#63717D", lw=0.7)
    ax.set(xlabel="Belief-bin midpoint", ylabel=r"Mean Brier gain $\nu_k$", xticks=mid, xlim=(0, 1))
    ax.legend(title="Checkpoints (tokens)", loc="center left", bbox_to_anchor=(1.02, 0.5))
    _save(fig, out_prefix, pilot_metrics["synthetic"], _context(row))


@plt.rc_context(STYLE)
def plot_pareto_and_ci(stage_a_metrics, out_prefix):
    rows = panel_rows(stage_a_metrics)
    fig = plt.figure(figsize=(9.4, 5.2), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.25, 1))
    pareto = fig.add_subplot(grid[:, 0])
    width = fig.add_subplot(grid[0, 1])
    coverage = fig.add_subplot(grid[1, 1], sharex=width)
    all_points = []
    for i, (method, label) in enumerate(METHOD_LABELS.items()):
        metrics = [row["methods"][method] for row in rows]
        points = [(m["token_savings_pct"], 100 * m["rmse"]) for m in metrics]
        all_points.extend(points)
        pareto.scatter(*zip(*points), color=COLORS[i % len(COLORS)], marker=MARKERS[i], label=label,
                       s=55 if i == 8 else 29, facecolors="none" if i == 8 else COLORS[i % len(COLORS)],
                       linewidths=1.15, zorder=4 if i >= 7 else 3)
    best = float("inf")
    frontier = []
    for x, y in sorted(set(all_points), key=lambda point: (-point[0], point[1])):
        if y < best:
            frontier.append((x, y))
            best = y
    pareto.plot(*zip(*frontier), color="#89939C", lw=1, ls=":", zorder=2)
    pareto.set(xlabel="Token savings", ylabel="RMSE (pp)", title="(a) Spend–error frontier")
    _percent(pareto, "x")
    pareto.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    targets = [100 * row["target_budget_frac"] for row in rows]
    coverage_values = []
    for i, method in enumerate(tuple(METHOD_LABELS)[-2:]):
        metrics = [row["methods"][method] for row in rows]
        name = r"GPT $\psi_{\mathrm{AIPCW}}$" if i == 0 else "SmartMix"
        fmt = {"color": COLORS[i], "marker": MARKERS[i], "ms": 4, "lw": 1.3}
        for key, label, style in (("ci_full_width", "full", "-"), ("ci_half_width", "half", "--")):
            width.plot(targets, [100 * m[key] if m[key] is not None else np.nan for m in metrics],
                       label=f"{name}, {label}", ls=style, **fmt)
        values = [100 * m["ci_coverage"] if m["ci_coverage"] is not None else np.nan for m in metrics]
        coverage_values.extend(value for value in values if np.isfinite(value))
        coverage.plot(targets, values, color=COLORS[i], marker=MARKERS[i], lw=1.3,
                      ms=6.5 if i == 0 else 3.5, mfc="none" if i == 0 else COLORS[i])
    width.set(ylabel="CI width (pp)", title="(b) Finite-benchmark intervals")
    handles, labels = width.get_legend_handles_labels()
    coverage.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.53))
    width.tick_params(labelbottom=False)
    coverage.axhline(95, ls=":", color="#63717D", lw=1)
    lower = max(0, min([93, *coverage_values]) - 2)
    coverage.set(xlabel="Target spend", ylabel="Replay coverage", xticks=targets, ylim=(lower, 101))
    _percent(coverage)
    _percent(coverage, "x")
    _save(fig, out_prefix, stage_a_metrics["synthetic"], _context(rows[0]))


@plt.rc_context(STYLE)
def plot_passk_audit(metrics, out_prefix):
    rows = panel_rows(metrics)
    fig, (ax, safe) = plt.subplots(1, 2, figsize=(7.8, 3.3), layout="constrained")
    orders = sorted({int(k) for row in rows for k in row["passk"]})
    if not orders:
        for axis in (ax, safe):
            axis.set_axis_off()
        ax.text(0.5, 0.5, "Pass@k audit unavailable (R < 4)", ha="center", va="center",
                transform=ax.transAxes)
    else:
        truth = {int(k): audit["true_mean"] for row in rows for k, audit in row["passk"].items()}
        ax.plot(orders, [truth[k] for k in orders], "-k", lw=1.5, marker="o", ms=7, mfc="none", label="Full trace")
        targets, fractions = [], []
        for i, row in enumerate(rows):
            audit = row["passk"]
            if not audit:
                continue
            target = 100 * row["target_budget_frac"]
            ax.plot(orders, [audit[str(k)]["mean_estimate"] if str(k) in audit else np.nan for k in orders],
                    color=COLORS[i % len(COLORS)], marker=MARKERS[i % len(MARKERS)],
                    ls=LINES[(i + 1) % len(LINES)], ms=4, label=f"{target:g}% spend")
            # The runner repeats the same per-prompt audit for every eligible k.
            prompts = next(iter(audit.values()))["per_prompt_audit"]
            targets.append(target)
            fractions.append(100 * float(np.mean([p["mc_safe_fraction"] for p in prompts])))
        ax.set(xlabel=r"Order $k$", ylabel="Pass@k", title="(a) Unclipped estimate", xticks=orders)
        ax.legend()
        safe.plot(targets, fractions, "-o", color=COLORS[2], ms=4)
        safe.set(xlabel="Target spend", ylabel="Safe prompt fraction", xticks=targets, ylim=(0, 105),
                 title=r"(b) Replay audit: $\widehat m_{2,i}<1$")
        _percent(safe)
        _percent(safe, "x")
    _save(fig, out_prefix, metrics["synthetic"], _context(rows[0]))


@plt.rc_context(STYLE)
def plot_vllm_dual_mode(vllm_metrics, out_prefix):
    fig, (runtime, parity) = plt.subplots(1, 2, figsize=(7.9, 3.1), layout="constrained")
    modes = list(vllm_modes(vllm_metrics))
    concurrency = sorted({row["concurrency"] for _, _, rows in modes for row in rows})
    positions = {c: i for i, c in enumerate(concurrency)}
    missing = []
    for i, (mode, status, rows) in enumerate(modes):
        if not rows:
            missing.append(f"{vllm_label(mode, rows)}: {status}")
            continue
        rows = sorted(rows, key=lambda row: row["concurrency"])
        x = [positions[row["concurrency"]] for row in rows]
        fmt = {"color": COLORS[i], "marker": MARKERS[i], "ls": LINES[i],
               "ms": 7 if i == 0 else 4, "mfc": "none" if i == 0 else COLORS[i]}
        runtime.plot(x, [row["runtime"]["speedup_vs_full"] for row in rows],
                     label=vllm_label(mode, rows), **fmt)
        drift = [row["parity"]["eps_fp"] for row in rows]
        parity.plot(x, [100 * eps if eps is not None else np.nan for eps in drift], **fmt)
        if any(eps is None for eps in drift):
            missing.append(f"{vllm_label(mode, rows)}: parity missing at "
                           + ", ".join(str(row["concurrency"]) for row, eps in zip(rows, drift) if eps is None))
    runtime.axhline(1, color="#63717D", lw=0.8, ls=":")
    if concurrency:
        runtime.legend()
    runtime.set(ylabel="Speedup vs. full (×)", title="(a) Matched workload")
    parity.set(ylabel=r"Token mismatch $\varepsilon_{\rm fp}$", title="(b) Matched survivors", ylim=(0, None))
    _percent(parity)
    for ax in (runtime, parity):
        ax.set(xlabel="Concurrency", xticks=list(positions.values()), xticklabels=concurrency)
    _save(fig, out_prefix, vllm_metrics["synthetic"], "\n".join(missing))


@plt.rc_context(STYLE)
def plot_rlvr_diagnostics(rlvr_logs_by_arm, out_prefix, *, synthetic=False):
    if not rlvr_logs_by_arm or any(not rows for rows in rlvr_logs_by_arm.values()):
        raise ValueError("Each supplied RLVR arm must have step diagnostics")
    mean_length = all("rollouts" in row for rows in rlvr_logs_by_arm.values() for row in rows)
    synthetic |= any(row.get("resume_verified") is True or "gradient_equivalence_error" in row
                     for rows in rlvr_logs_by_arm.values() for row in rows)
    fig, axes = plt.subplots(1, 3, figsize=(10.1, 3.2), layout="constrained")
    for i, arm in enumerate(ARM_LABELS):
        if arm not in rlvr_logs_by_arm:
            continue
        rows = sorted(rlvr_logs_by_arm[arm], key=lambda row: row["step"])
        x = [row["step"] for row in rows]
        series = (
            [row["reward_estimate"] for row in rows],
            [row["observed_tokens"] / row["rollouts"] if mean_length else row["observed_tokens"]
             for row in rows],
            [row["ess"] for row in rows],
        )
        for ax, values in zip(axes, series):
            ax.plot(x, values, label=ARM_LABELS[arm], color=COLORS[i], ls=LINES[i % len(LINES)],
                    marker=MARKERS[i], ms=3, markevery=max(1, len(x) // 7), lw=1.2)
    for ax, title in zip(axes, ("(a) Reward", "(b) Length", "(c) Importance weights")):
        ax.set(xlabel="Optimizer step", title=title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    axes[0].set_ylabel("Mean reward estimate")
    axes[1].set_ylabel("Tokens / rollout" if mean_length else "Observed tokens / step")
    axes[2].set(ylabel="Normalized sequence ESS", ylim=(0, 1.05))
    axes[2].axhline(0.80, color="#63717D", ls=":", lw=0.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="outside lower center")
    _save(fig, out_prefix, synthetic)