"""Report views shared by the Matplotlib and LaTeX exporters."""

from uac.eval.offline_replay import METHOD_NAMES
from uac.rlvr.trainer import ARM_NAMES

METHOD_LABELS = dict(zip(METHOD_NAMES, (
    "Full-horizon oracle", "Uniform", "Hard truncation", "BELT", "IPCW", "K=1 ASI",
    "Static PAVA", "Bellman + GPT", "Bellman + SmartMix",
), strict=True))
ARM_LABELS = dict(zip(ARM_NAMES, (
    "Full 8k + same lagged critic", "Full 8k plain RLOO", "Hard 2k", "T-PPO / Bootstrap",
    "DPPO", "APRIL", "Censored sibling RLOO",
), strict=True))
VLLM_MODES = ("certified_exact", "fast_stock")


def panel_rows(metrics):
    """Pick one named panel and order its rows by target spend."""
    rows = metrics["results"]
    if not rows:
        raise ValueError("Expected at least one evaluation result")
    first = min(rows, key=lambda row: (
        row["benchmark"] != "AIME24", row["model"] != "Qwen/Qwen3-1.7B",
        row["benchmark"], row["model"],
    ))
    panel = (first["benchmark"], first["model"])
    return sorted(
        (row for row in rows if (row["benchmark"], row["model"]) == panel),
        key=lambda row: row["target_budget_frac"],
    )


def vllm_modes(metrics):
    """Read runner JSON or the Phase 4 notebook's combined JSON."""
    for mode in VLLM_MODES:
        if "modes" in metrics:
            run = metrics["modes"].get(mode, {})
            yield mode, run.get("status", "NOT RUN"), run.get(mode, [])
        else:
            rows = metrics.get(mode, [])
            yield mode, "COMPLETED" if rows else "NOT RUN", rows


def vllm_label(mode, rows):
    if mode == "fast_stock":
        return "Stock Fast"
    if rows and all(row["parity"]["certified_exact"] for row in rows):
        return "Certified Exact"
    return "Batch-invariant (uncertified)"