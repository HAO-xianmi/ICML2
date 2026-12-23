# ICML 2027 project instructions (v3)

Keep modules focused and reuse existing or standard-library logic. Validate at input boundaries. Phase 1 uses Python stdlib, NumPy and SciPy, with pytest for tests. Exclude pandas and pyarrow imports from Phase 1.

## Mathematical and experimental invariants

1. Use only the native >=32k reasoning models `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, and `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`. Never use `Qwen2.5-Math-1.5B` (4096 context).
2. Use nested state-conditional blending `m_{i,k+1} = (1-gamma_k(s_{i,k})) m_{i,k} + gamma_k(s_{i,k}) eta_tilde_{k+1}`. Fit `gamma_k(s) in [0,1]` against the per-state out-of-fold Brier score. Include absorbing `s_done` with `nu=0`, `d=0`, and `P(s_done | s_done)=1`.
3. Solve the convex Bellman DP backward from `k=K` to 1 on `[Q_min,1]`, with `Q_min >= 0.20`. Use the O(1) lookup `Q_{i,k} = min(Q_{i,k-1}, q_k^*(s_{i,k}))`. Keep weighted antitonic L2-PAVA on `u=Q^2` for a deterministic state path and ASI for `K=1` as exact special cases and ablations.
4. Use the exact zero-slack unit-mean martingale cumulant `c_i^exact(lam) = -ln((1 - sum_{r=1}^K p_{i,r} exp(lam d_{i,r})) / (Q_{i,K} exp(lam d_{i,K+1}))) * 1{S_{i,K}=1}` on `|lam| < Lambda_safe = -ln(1-Q_min)`. Deploy SmartMix with `{0.05, 0.15, 0.30, 0.50, 0.75, 0.92} * Lambda_safe` and exact mixture bisection. Never deploy single-lambda FixedExact. Report finite-benchmark censoring uncertainty for `Y_bar_N` with SmartMix and population uncertainty for `mu` with the WSR betting confidence sequence.
5. Use independent `U_{i,r}` per rollout. Compute unbiased pass@k by the O(Rk) elementary symmetric DP `1 - e_k(1-Y_tilde_{i,1:R})/C(R,k)`. Use `Q_min >= 0.20`, `k <= R/4`, unclipped cross-prompt averaging, and the per-prompt `m2_hat_i < 1` audit.
6. Use detached single-pass token advantages `A_t = W_K(R-m_K) + sum_{k=r}^K W_{k-1}(m_k-m_{k-1})` for `t in (c_{r-1},c_r]` and `t <= T_obs`. Use one on-policy RLOO / Dr. GRPO step per batch with no standard-deviation division, sequence-length division, or PPO clip. Use censored sibling baselines `m_0^(j) = sum_{l!=j} R_tilde^(l)/(G-1)`. Freeze the step `t-1` critic during step `t`, and fit after the step with `W_{i,K}=S_{i,K}/Q_{i,K}` and a 20–30 step warm-up. Use Sequence-IS martingale scores when `ESS(rho_{1:T}) >= 0.80` and Token-IS otherwise. Include Full-8k + Same Lagged m_k alongside Full-8k Plain RLOO, Hard-2k, T-PPO/Bootstrap, DPPO, and APRIL.
7. Audit live vLLM in Certified Exact mode (`VLLM_BATCH_INVARIANT=1`, verify `eps_fp=0`) and stock Fast Mode (measure and log `eps_fp`).

## Five phase decisions

1. **Phase 1 / Gate 1.** Require all eight tests in `tests/test_math_theorems.py` to pass before any LLM inference.
2. **Phase 2 / Gate 2.** Run a 48h pilot on MATH-500 × 4 and AIME 24 × 32 with Qwen3-1.7B and R1-Distill-1.5B. Record `PILOT_GATE_REPORT.md`. Require >=30% MATH and >=40% AIME token savings, MSE improvement >=2.0× vs Uniform and >=1.5× vs IPCW/ASI, and SmartMix 95% CI full width <=2.5 percentage points. Record the half-width too. Unlock Phase 5 only if the low-volatility tail flip rate `p_tail <= 0.03`.
3. **Phase 3.** Expand evaluation only after Gate 2. Require reproducible comparisons, both uncertainty targets, and the pass@k variance audit before locking results.
4. **Phase 4.** Require both vLLM modes and measured parity before making runtime claims. Reserve the Certified Exact label for measured zero drift.
5. **Phase 5.** Run RLVR only after the pilot tail gate. Require the matched lagged-critic baseline and complete on-policy diagnostics before retaining RLVR results.

Develop, test, and analyze offline locally in `E:\ICML2`. Use Colab L4/A100/H100 (never T4) for heavy vLLM rollouts, batching benchmarks, and RLVR. Pull the authorized Git revision and checkpoint incrementally to Drive every 50–100 rollouts or 10–20 RLVR steps.
