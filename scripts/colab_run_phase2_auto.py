"""Run the Phase 2 smoke test, four pilot panels and gate evaluation."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from colab_collect_traces import _verify_gpu
from uac.eval.pilot_report import PILOT_MODELS, PILOT_PANELS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, help="Default: 64 at 40 GiB VRAM or more, otherwise 16")
    parser.add_argument("--dry-run-synthetic", action="store_true")
    parser.add_argument("--n-resamples", type=int, default=500)
    args = parser.parse_args(argv)
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.n_resamples < 1:
        parser.error("--n-resamples must be positive")

    synthetic = args.dry_run_synthetic
    vram_bytes = 0 if synthetic else _verify_gpu(False)
    batch_size = args.batch_size or (64 if vram_bytes >= 40 * 2**30 else 16)
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.pop("VLLM_ATTENTION_BACKEND", None)
    mode = "--dry-run-synthetic" if synthetic else "--verify-gpu"
    collector = [sys.executable, str(SCRIPTS / "colab_collect_traces.py"), mode]
    print("Running the two-prompt smoke test", flush=True)
    backend_flags = []
    # Each invocation starts with a fresh smoke test. Separate attempt directories
    # let the collector enforce manifest consistency even after a partial failure.
    with TemporaryDirectory(prefix="icml2_phase2_smoke_") as smoke_dir:
        smoke = collector + [
            "--model", PILOT_MODELS[0], "--benchmark", "AIME24", "--num-prompts", "2",
            "--rollouts-per-prompt", "2", "--l-max", "2048", "--batch-size", "4", "--shard-size", "2",
        ]
        result = subprocess.run(smoke + ["--output-dir", str(Path(smoke_dir) / "default")], env=env)
        if result.returncode and not synthetic:
            print(f"Default smoke test exited {result.returncode}. Retrying with TRITON_ATTN and eager mode.",
                  flush=True)
            backend_flags = ["--attention-backend", "TRITON_ATTN", "--enforce-eager"]
            subprocess.run(smoke + backend_flags + ["--output-dir", str(Path(smoke_dir) / "triton")],
                           env=env, check=True)
        else:
            result.check_returncode()

    trace_dirs = []
    for benchmark, alias in (("AIME24", "aime24"), ("MATH-500", "math500")):
        n_prompts, rollouts, _ = PILOT_PANELS[benchmark]
        for model, model_alias in zip(PILOT_MODELS, ("qwen3_1.7b", "r1_1.5b"), strict=True):
            panel = output / f"{alias}_{model_alias}"
            print(f"Collecting {panel.name} with batch size {batch_size}", flush=True)
            subprocess.run(collector + backend_flags + [
                "--model", model, "--benchmark", benchmark, "--num-prompts", str(4 if synthetic else n_prompts),
                "--rollouts-per-prompt", str(rollouts), "--l-max", "16384", "--batch-size", str(batch_size),
                "--shard-size", "50", "--output-dir", str(panel),
            ], env=env, check=True)
            trace_dirs.append(str(panel))

    subprocess.run([
        sys.executable, str(SCRIPTS / "run_pilot_gate.py"), "--trace-dirs", *trace_dirs,
        "--n-resamples", str(20 if synthetic else args.n_resamples),
        "--output", str(output / "PILOT_GATE_REPORT.md"),
        "--metrics-json", str(output / "pilot_metrics.json"),
    ], env=env, check=True)


if __name__ == "__main__":
    main()
