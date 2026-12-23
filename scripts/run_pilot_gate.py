"""Evaluate Phase 2 pilot panels or Stage A trace shards on a local CPU."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from colab_collect_traces import synthetic_traces
from uac.data.trace_io import load_traces
from uac.eval.offline_replay import run_offline_replay
from uac.eval.pilot_report import PILOT_MODELS, PILOT_PANELS, generate_pilot_gate_report


def _load_panels(directories, requested_horizon):
    panels = defaultdict(dict)
    horizons, modes = {}, set()
    for directory in directories:
        traces = load_traces(directory)
        if not traces:
            raise ValueError(f"No committed rollout shards found in {directory}")
        path = directory / "collection_manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        horizon = manifest.get("l_max", requested_horizon or 16384)
        if requested_horizon is not None and horizon != requested_horizon:
            raise ValueError(f"--l-max differs from the collection manifest at {directory}")
        modes.add(bool(manifest.get("dry_run_synthetic")))
        for trace in traces:
            panel = (trace.benchmark, trace.model)
            if horizons.setdefault(panel, horizon) != horizon:
                raise ValueError(f"Conflicting horizons for {panel!r}")
            if panels[panel].setdefault(trace.key, trace) != trace:
                raise ValueError(f"Conflicting copies of {trace.key!r} in {panel!r}")
    if len(modes) != 1:
        raise ValueError("Evaluate synthetic and real trace directories in separate runs")
    return ({panel: (traces.values(), horizons[panel]) for panel, traces in panels.items()}, modes.pop())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dirs", nargs="+", type=Path)
    parser.add_argument("--dry-run-synthetic", action="store_true")
    parser.add_argument("--num-prompts", type=int, help="Limit synthetic prompts per panel for smoke tests")
    parser.add_argument("--output", type=Path, default=Path("artifacts/pilot/PILOT_GATE_REPORT.md"))
    parser.add_argument("--metrics-json", type=Path, default=Path("artifacts/pilot/pilot_metrics.json"))
    parser.add_argument("--target-budget-frac", type=float, default=0.60)
    parser.add_argument("--q-min", type=float, default=0.20)
    parser.add_argument("--n-resamples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-active-states", type=int, default=4)
    parser.add_argument("--classifier", choices=("logistic", "hgb"), default="logistic")
    parser.add_argument("--l-max", type=int, help="Horizon for unmanifested traces, default 16384")
    parser.add_argument("--stage-a", action="store_true", help="Produce a Phase 3 Stage A report")
    parser.add_argument("--gate-metrics", type=Path, help="Real Gate 2 GO JSON to authorize Stage A expansion")
    args = parser.parse_args(argv)
    if args.dry_run_synthetic == bool(args.trace_dirs):
        parser.error("Provide either --trace-dirs or --dry-run-synthetic")
    if args.num_prompts is not None and (not args.dry_run_synthetic or args.num_prompts < 2):
        parser.error("--num-prompts requires synthetic mode and at least two prompts")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.output.resolve() == args.metrics_json.resolve():
        parser.error("Report and metrics paths must differ")
    if args.dry_run_synthetic:
        horizon = args.l_max or 16384
        panels = {
            (benchmark, model): (
                synthetic_traces(model, benchmark, min(n, args.num_prompts or n), r,
                                 l_max=horizon, seed=args.seed),
                horizon,
            )
            for benchmark, (n, r, _) in PILOT_PANELS.items() for model in PILOT_MODELS
        }
        synthetic = True
    else:
        panels, synthetic = _load_panels(args.trace_dirs, args.l_max)
    if args.stage_a and not synthetic:
        if args.gate_metrics is None:
            parser.error("Real Stage A expansion requires --gate-metrics from the pilot")
        gate = json.loads(args.gate_metrics.read_text(encoding="utf-8"))
        if gate.get("gate2") != "GO" or gate.get("synthetic") is not False:
            parser.error("Phase 3 is locked until a real Gate 2 GO")
        if args.gate_metrics.resolve() in {args.metrics_json.resolve(), args.output.resolve()}:
            parser.error("Stage A outputs must preserve the pilot Gate 2 metrics")
    elif not args.stage_a and not synthetic:
        planned = {(benchmark, model) for benchmark in PILOT_PANELS for model in PILOT_MODELS}
        if set(panels) - planned:
            parser.error("Non-pilot benchmark/model panels require --stage-a and real Gate 2 GO metrics")

    results = []
    for (benchmark, model), (traces, horizon) in sorted(panels.items()):
        print(f"Replaying {benchmark} / {model}", flush=True)
        results.append(run_offline_replay(
            traces, target_budget_frac=args.target_budget_frac, q_min=args.q_min,
            n_resamples=args.n_resamples, seed=args.seed, n_active_states=args.n_active_states,
            classifier=args.classifier, l_max=horizon,
        ))
    payload = generate_pilot_gate_report(
        {"results": results, "synthetic": synthetic, "stage": "stage_a" if args.stage_a else "pilot",
         "trace_dirs": [str(p.resolve()) for p in args.trace_dirs or []],
         "gate_metrics": str(args.gate_metrics.resolve()) if args.gate_metrics else None},
        args.output, args.metrics_json,
    )
    print(f"Gate 2 {payload['gate2']} / Phase 5 {payload['phase5']}")
    print(f"Report {args.output.resolve()}")
    print(f"Metrics {args.metrics_json.resolve()}")


if __name__ == "__main__":
    main()
