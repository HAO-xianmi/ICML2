# ICML 2027 experiment roadmap

| Phase | Planning window | Local work | Colab work | Go / No-Go evidence |
| --- | --- | --- | --- | --- |
| 1. Mathematical core | Dec 22–23, 2026 | Gate 1 passed 8/8 theorem tests | — | Real inference entry points run Gate 1 first |
| 2. 48h pilot | Dec 24–26 | Phase 2–3 trace and replay pipeline ready. 15/15 cumulative local checks include 8 theorem and 7 pipeline cases. | MATH-500 × 4 and AIME 2024 × 32 with Qwen3-1.7B and R1-Distill-1.5B | Gate 2 savings targets are ≥30% MATH and ≥40% AIME. MSE ratios are ≥2.0× vs Uniform and ≥1.5× vs IPCW and ASI. Record SmartMix full and half widths and the tail gate. |
| 3. Main evaluation | Dec 27–Jan 6, 2027 | Stage A sweeps 50%, 60% and 70% spend with nine methods and source-frozen transfer | Locked matrix in `notebooks/phase3_colab_stage_a.ipynb` after measured Gate 2 GO | Record realized budgets, unclipped pass@k and per-prompt variance audit, finite-benchmark SmartMix and population WSR |
| 4. vLLM audit | Jan 7–11 | Parity and runtime auditors and synthetic CLI ready | Both modes in `phase4_colab_vllm_audit.ipynb` | Require measured zero drift on a nonempty survivor match in batch-invariant mode for Certified Exact. Record stock drift and full-live comparisons. |
| 5. RLVR and paper | Jan 12–22 | Seven locked arms have a NumPy test runner and a lazy PyTorch training path | Resumable one-step on-policy RLOO in `phase5_colab_rlvr.ipynb` after Gate 2 and all `p_tail <= 0.03` | Require Full-8k + Same Lagged m_k and retain ESS, critic and one-update diagnostics |

**Paper planning targets** are Jan 14, 2027 for the abstract and Jan 22, 2027 for the full paper.

The **2.5 pp SmartMix 95% full-width target** applies to the 2,000-rollout MATH-500 panel and larger panels. For AIME 2024 with 960 rollouts (30 prompts × 32) and `q_min=0.20`, the locked equal-weight six-lambda mixture has a **5.12 pp** minimum full width when the cumulant penalties are zero. Positive penalties can increase that width. Report both widths at the achieved budget. The existing Phase 2 gate implementation currently checks 2.5 pp on AIME as well. At the locked default floor this discrepancy can block a measured Gate 2 GO and consequently Stage A expansion and Phase 5 real training.

Run local tests in PowerShell with `C:\Users\user\AppData\Local\codex-icml2-py312\Scripts` first on `PATH`. Colab runs pull a recorded Git revision. Use L4, A100, or H100 for trace collection and vLLM audit, and A100 or H100 for the RLVR notebook. Keep the pilot collector's incremental rollout shards and checkpoint RLVR every 10–20 optimizer steps.

### Controlled RLVR protocol

The real trainer samples from the current full categorical policy, freezes the previous critic for the batch, computes detached sibling-centered token advantages, and makes one optimizer update. It then fits the prefix critic with terminal survival weights. The proposed arm uses a source-frozen Bellman allocation and `q_min=1` during its 25-step default warm-up. The matched full arm uses the same lagged critic design, state blend and full observations. Use an 8k source/target calibration panel and export the transfer row's `policy` object for the lagged arms.

The locked YAML supplies comparator names. The current one-step protocol implements operational controls for the named methods. `t_ppo_bootstrap` uses the lagged prefix value at the first cutoff. `dppo` uses a next-token confidence threshold of 0.85 at the first two checkpoints. `april` assigns checkpoint caps from recorded prompt difficulty and sibling index. These operational definitions need a source-method review before presenting results as reproductions of the published baselines.

The audits and trainer have local protocol tests. Live runtime, Colab execution, real parity and real training outcomes require separate measured artifacts.


### Stage A collection and publication outputs

The Stage A notebook verifies the GPU and measured Gate 2 GO before collecting. It pins its own approved commit in Drive and records collection manifests and 50-rollout shards separately for each model/benchmark pair. It runs MATH-500 ? 4, AIME24 ? 64, AIME25 ? 64, OlympiadBench ? 2, GPQA-Diamond ? 8 and GSM8K ? 1. Replay writes the Stage A Markdown and JSON summaries to Drive, including 50%, 60%, and 70% target spend and source-frozen MATH-500 transfer.

Run `scripts/generate_paper_figures.py --dry-run-synthetic` for the local publication artifact check. Real inputs are the Phase 2 pilot JSON, Stage A JSON, Phase 4 audit JSON and per-arm Phase 5 step logs. Defaults write figures to `artifacts/figures` and tables to `paper/tables`. The ICML-style working draft in `paper/main.tex` contains the protocol, separate uncertainty targets, formal proofs, and bibliography. Keep the empirical TBD fields until measured artifacts support the corresponding claim. Use the official ICML 2027 style before submission.
