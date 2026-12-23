"""Export plots and booktabs tables from saved reports, with an offline smoke run."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uac.plotting import ARM_LABELS, panel_rows
from uac.plotting.figures import (
    plot_belief_volatility_deciles, plot_pareto_and_ci, plot_passk_audit,
    plot_rlvr_diagnostics, plot_vllm_dual_mode,
)
from uac.plotting.latex_tables import (
    export_rlvr_summary_table, export_stage_a_table, export_vllm_audit_table,
)


def _read_json(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or type(report.get("synthetic")) is not bool:
        raise ValueError(f"{path} must contain a report with a boolean synthetic flag")
    return report


def _load_rlvr(directory):
    logs = sorted(directory.rglob("rlvr_steps.jsonl"))
    if not logs:
        tiny = directory / "rlvr_dry_run_metrics.jsonl"
        if not tiny.is_file():
            raise ValueError(f"No rlvr_steps.jsonl logs under {directory}")
        logs = [tiny]
    arms = defaultdict(list)
    sources = {}
    provenance = set()
    for path in logs:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            arm = row["arm"]
            if arm not in ARM_LABELS or sources.setdefault(arm, path) != path:
                raise ValueError(f"Expected one recognized diagnostic log per arm: {arm}")
            if (type(row["step"]) is not int or row["step"] != len(arms[arm]) + 1
                    or ("rollouts" in row and row["rollouts"] <= 0)):
                raise ValueError(f"Invalid RLVR step or rollout count in {path}")
            arms[arm].append(row)
            provenance.add(row.get("resume_verified") is True or "gradient_equivalence_error" in row)
    if not arms or len(provenance) != 1:
        raise ValueError("Supply either measured or tiny RLVR step logs with consistent provenance")
    return {"synthetic": provenance.pop(), "arms": dict(arms)}


def _synthetic():
    from colab_collect_traces import synthetic_traces
    from colab_vllm_benchmark import _synthetic as synthetic_vllm
    from uac.eval.offline_replay import run_offline_replay
    from uac.rlvr.trainer import TinyAutoregressiveRLVRRunner

    traces = list(synthetic_traces("Qwen/Qwen3-1.7B", "AIME24", 8, 32, seed=42))
    rows = [run_offline_replay(traces, budget, n_resamples=6) for budget in (0.50, 0.60, 0.70)]
    for row in rows:
        row["model"] = "synthetic_Qwen3"
    arms = {}
    for arm in ARM_LABELS:
        runner = TinyAutoregressiveRLVRRunner(arm, warmup_steps=2)
        arms[arm] = []
        for _ in range(8):
            batch = runner.collect_batch()
            arms[arm].append({**runner.train_step(batch), "rollouts": sum(map(len, batch.groups))})
    return (
        {"synthetic": True, "results": rows[1:2]},
        {"synthetic": True, "results": rows},
        {"synthetic": True, **synthetic_vllm([1, 8, 32, 64])},
        {"synthetic": True, "arms": arms},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-json", type=Path)
    parser.add_argument("--stage-a-json", type=Path)
    parser.add_argument("--vllm-json", type=Path)
    parser.add_argument("--rlvr-dir", type=Path)
    parser.add_argument("--figures-dir", type=Path, default=Path("artifacts/figures"))
    parser.add_argument("--tables-dir", type=Path, default=Path("paper/tables"))
    parser.add_argument("--stage-benchmark", help="Select a Stage A benchmark")
    parser.add_argument("--stage-model", help="Select a Stage A model ID")
    parser.add_argument("--dry-run-synthetic", action="store_true")
    args = parser.parse_args(argv)
    paths = (args.pilot_json, args.stage_a_json, args.vllm_json, args.rlvr_dir)
    if args.dry_run_synthetic == any(paths):
        parser.error("Use --dry-run-synthetic or supply one or more report paths")
    if (args.stage_benchmark or args.stage_model) and not args.stage_a_json:
        parser.error("Stage A selectors require --stage-a-json")

    try:
        if args.dry_run_synthetic:
            pilot, stage, vllm, rlvr = _synthetic()
        else:
            pilot, stage, vllm = (_read_json(path) if path else None for path in paths[:3])
            rlvr = _load_rlvr(args.rlvr_dir) if args.rlvr_dir else None
        if stage is not None:
            stage["results"] = [row for row in stage["results"]
                                if args.stage_benchmark in (None, row["benchmark"])
                                and args.stage_model in (None, row["model"])]
            selected = panel_rows(stage)[0]
            print(f"Stage A panel: {selected['benchmark']} / {selected['model']}")
        if pilot is not None:
            plot_belief_volatility_deciles(pilot, args.figures_dir / "belief_volatility_deciles")
        if stage is not None:
            plot_pareto_and_ci(stage, args.figures_dir / "pareto_and_ci")
            plot_passk_audit(stage, args.figures_dir / "passk_audit")
            export_stage_a_table(stage, args.tables_dir / "stage_a_table.tex")
        if vllm is not None:
            plot_vllm_dual_mode(vllm, args.figures_dir / "vllm_dual_mode")
            export_vllm_audit_table(vllm, args.tables_dir / "vllm_audit_table.tex")
        if rlvr is not None:
            plot_rlvr_diagnostics(rlvr["arms"], args.figures_dir / "rlvr_diagnostics",
                                  synthetic=rlvr["synthetic"])
            export_rlvr_summary_table(rlvr, args.tables_dir / "rlvr_summary_table.tex")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(f"Could not export paper artifacts: {exc}")


if __name__ == "__main__":
    main()