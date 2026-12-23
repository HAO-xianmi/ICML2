# Unbiased Adaptive Censoring for Long-Horizon Reasoning

ICML 2027 research repository for state-conditional checkpoint allocation, unbiased adaptive censoring, and single-pass policy gradients. The Phase 1 CPU package uses NumPy and SciPy.

Phase 1 Gate 1 passed **8/8** theorem tests. The Phase 2–3 trace and replay pipeline is ready with **15/15** cumulative checks through Phase 3. The Stage A sweep, vLLM audit and one-step RLVR entry points have local acceptance checks. The Phase 3?5 Colab notebooks prepare the measured runs.

| Path | Purpose |
| --- | --- |
| `src/uac/math_core/` | Belief and volatility estimation, Bellman allocation, confidence intervals, pass@k, policy gradients, and importance-sampling scores |
| `tests/test_math_theorems.py` | Eight deterministic Phase 1 mathematical checks |
| `configs/` | Locked evaluation and RLVR configurations |
| `docs/EXPERIMENT_ROADMAP.md` | Phase milestones, decision gates, and paper schedule |
| `scripts/`, `notebooks/` | Local entry points and Colab workspaces |
| `artifacts/` | Pilot, evaluation, vLLM, RLVR, and figure outputs |
| `paper/` | ICML-style article, formal appendix, bibliography, and generated LaTeX tables |

## Local verification

Run from `E:\ICML2` in PowerShell 5.1. Use the isolated Python 3.12 environment for the NumPy, SciPy and scikit-learn stack.

```powershell
$env:Path = 'C:\Users\user\AppData\Local\codex-icml2-py312\Scripts;' + $env:Path
pytest -v tests/
python scripts/run_stage_a_eval.py --dry-run-synthetic --n-resamples 5
python scripts/colab_vllm_benchmark.py --dry-run-synthetic
python scripts/colab_rlvr_train.py --dry-run-tiny
```

Use `requirements-local.txt` when rebuilding the venv. The Anaconda environment has a NumPy ABI mismatch with its scikit-learn, pandas and pyarrow builds. The local Phase 4–5 cores use NumPy/SciPy and import PyTorch only for optional wrappers and GPU execution.

## Measured workflow

- **Stage A.** Run `notebooks/phase3_colab_stage_a.ipynb` on L4, A100 or H100. Set the measured pilot JSON path, authorized Git remote and Stage A Drive directory. The launcher requires Gate 2 GO before collection, pins the checkout on Drive, and resumes 50-rollout shards across four models and six benchmarks. Its default MATH-500 transfer uses Qwen3-1.7B as M1 and R1-Distill-Qwen-1.5B as M2. For local replay, use `scripts/run_stage_a_eval.py --trace-dirs <dir> --gate-metrics <pilot_metrics.json>` after a measured Gate 2 GO. Add `--source-dir <M1-traces> --target-dir <M2-traces>` for frozen cross-model transfer. The default spend targets are 50%, 60% and 70%. Outputs are `artifacts/eval/stage_a_summary.md` and `artifacts/eval/stage_a_metrics.json`. Each transfer row includes its frozen `policy` object.
- **vLLM audit.** Use `notebooks/phase4_colab_vllm_audit.ipynb` on L4, A100 or H100. Point it at a measured full-horizon trace directory and a JSON file containing the selected transfer row's `policy` object. Match the target model, horizon and checkpoints. Both modes write Drive reports with survivor parity, throughput, latency and measured cancellation overrun. Certified Exact requires measured zero drift on a nonempty matched set with batch invariance enabled. Kernel support depends on hardware and vLLM version.
- **RLVR.** Use `notebooks/phase5_colab_rlvr.ipynb` on A100 or H100 after measured Gate 2 GO and `p_tail <= 0.03` across pilot panels. Provide a disjoint training split as JSONL rows with `prompt_id`, `prompt_text`, `gold_answer` and optional frozen `difficulty` in [0, 1]. Prepare a frozen transfer policy at horizon 8192 with checkpoints 2048, 3072, 4096 and 6144 for the lagged arms. The notebook records the Git revision and resumes each arm from its Drive checkpoint.

The **2.5 pp SmartMix full-width target** applies to MATH-500 × 4 and larger effective panels. The locked SmartMix grid at `q_min=0.20` has a theoretical minimum full width of about **5.12 pp** for an AIME 2024 panel with 960 rollouts (30 prompts × 32), before adding censoring penalties. The existing Phase 2 gate script still applies the same threshold to both pilot panels. See the roadmap for its effect on the measured Gate 2 decision.


## Paper and figures

The paper source is `paper/main.tex`. Build it from `paper/` with `latexmk -pdf main.tex`. The draft uses a self-contained ICML-style article layout. Apply the official ICML 2027 style for submission. All unmeasured GPU outcomes use visibly marked TBD fields.

Use Matplotlib 3.7 or newer in the isolated venv. The CPU dry run writes five figures as PDF and 300 dpi PNG, plus three booktabs tables. Synthetic artifacts carry a visible warning. LaTeX tables also carry the warning as a source comment.

```powershell
python scripts/generate_paper_figures.py --dry-run-synthetic --figures-dir artifacts/figures --tables-dir paper/tables
```

For measured exports, supply any of the report paths. The vLLM option accepts the combined notebook JSON or one runner JSON. The RLVR directory contains one `rlvr_steps.jsonl` per available arm. Use a distinct output directory for each measured panel when retaining multiple exports.

```powershell
python scripts/generate_paper_figures.py --pilot-json artifacts/pilot/pilot_metrics.json --stage-a-json artifacts/eval/stage_a_metrics.json --vllm-json artifacts/vllm/vllm_audit_metrics.json --rlvr-dir artifacts/rlvr
```

The exporter uses one model/benchmark panel at a time, preferring AIME24 and Qwen3-1.7B when present. Stage A accepts `--stage-benchmark` and `--stage-model` to select another panel. The Stage A figure and table retain all nine methods and available spend targets for that panel. Pass@k is unavailable for panels with fewer than four rollouts per prompt. The paper source leaves the generated synthetic tables outside the default build.
