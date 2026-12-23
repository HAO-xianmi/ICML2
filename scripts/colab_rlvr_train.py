"""Run one controlled on-policy update per rollout batch, with Drive resume."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from colab_collect_traces import ROOT, _verify_gpu
from colab_vllm_benchmark import _load_policy
from uac.data.math_verifier import extract_boxed_answer, is_answer_correct
from uac.data.trace_io import validate_checkpoints, validate_model
from uac.math_core.bellman_optimizer import apply_reservation_policy
from uac.rlvr.trainer import (
    ARM_NAMES, LAGGED_ARMS, PROPOSED, TinyAutoregressiveRLVRRunner, Trajectory, batch_advantages,
    check_rlvr_unlock, comparator_stop, critic_prediction, fit_lagged_critic, load_rlvr_checkpoint,
    load_rlvr_config, route_tim_scores, save_rlvr_checkpoint, torch_single_pass_rlvr_loss,
)

PROPOSED_ALIAS = "ours_belief_volatility_censored_rloo"


def _tiny(args, arm):
    steps = args.num_steps
    rows = []
    for name in (arm,) if arm else (PROPOSED, ARM_NAMES[0]):
        settings = dict(warmup_steps=args.warmup_steps, max_grad_norm=args.max_grad_norm,
                        ess_threshold=args.ess_threshold, seed=args.seed, q_min=args.q_min)
        normal = TinyAutoregressiveRLVRRunner(name, **settings)
        path = args.output_dir / name
        for _ in range(max(1, steps // 2)):
            normal.train_step()
        save_rlvr_checkpoint(path, normal.state_dict(), normal.diagnostics)
        restored = TinyAutoregressiveRLVRRunner(name, **settings)
        restored.load_state_dict(load_rlvr_checkpoint(path))
        for _ in range(normal.step, steps):
            if restored.train_step() != normal.train_step():
                raise RuntimeError("Tiny checkpoint changed step diagnostics after resume")
        if normal.state_dict() != restored.state_dict():
            raise RuntimeError("Tiny checkpoint failed exact policy, critic, optimizer or RNG continuity")
        save_rlvr_checkpoint(path, restored.state_dict(), restored.diagnostics)
        rows.extend({**row, "resume_verified": True} for row in restored.diagnostics)
    output = args.output_dir / "rlvr_dry_run_metrics.jsonl"
    output.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")


def _training_prompts(path, tokenizer, horizon):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("Training JSONL must contain a nonempty prompt set")
    prompts, keys = [], set()
    for row in rows:
        pid, text, gold = (row.get(k) for k in ("prompt_id", "prompt_text", "gold_answer"))
        if any(not isinstance(value, str) or not value.strip() for value in (pid, text, gold)) or pid in keys:
            raise ValueError("Require unique prompt_id and nonempty prompt_text and gold_answer strings")
        difficulty = row.get("difficulty", 0.5)
        if type(difficulty) not in (int, float) or not 0 <= difficulty <= 1:
            raise ValueError("Optional frozen difficulty must be numeric in [0, 1]")
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": text + "\n\nGive the final answer in \\boxed{}."}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tokenizer.encode(formatted, add_special_tokens=False)
        if not ids or len(ids) + horizon > 32768:
            raise ValueError(f"Prompt {pid} plus RLVR horizon exceeds 32k context")
        keys.add(pid)
        prompts.append((ids, gold, difficulty))
    return prompts


def _prefix_stats(tokenizer, tokens, logits_history, checkpoint, horizon, memory, k):
    # Match the collector's trailing top-20 statistics used by frozen state edges.
    probabilities = np.stack(logits_history[-256:])
    normalized = np.exp(probabilities - probabilities[:, :1])
    normalized /= normalized.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = float(-np.where(normalized > 0, normalized * np.log(normalized), 0).sum(axis=1).mean())
    margin = float(np.mean(probabilities[:, 0] - probabilities[:, 1]))
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    answer = extract_boxed_answer(text)
    tail = tokenizer.decode(tokens[-256:], skip_special_tokens=True)
    from uac.features.prefix_features import compute_ngram_loop_rate, compute_verification_density

    loop4, loop8 = (compute_ngram_loop_rate(tokens, n) for n in (4, 8))
    old_answer, change, stable, prev_entropy, prev_pos = memory
    if answer != old_answer:
        change, stable = checkpoint, int(answer is not None)
    elif answer is not None:
        stable += 1
    slope = (entropy - prev_entropy) / (checkpoint - prev_pos) if k else 0.0
    vector = np.array([loop4, loop8, entropy, slope, margin, float(answer is not None), stable,
                       checkpoint - change if answer else 0, compute_verification_density(tail),
                       checkpoint / horizon, 0.0])
    critic_x = np.array([1, loop4, loop8, entropy, margin, float(answer is not None), checkpoint / horizon])
    return vector, critic_x, (answer, change, stable, entropy, checkpoint)


def _sample_group(torch, model, tokenizer, prompt, args, config, policy, critic, rng, floor):
    ids, gold, difficulty = prompt
    g, horizon, grid = config["group_size"], config["l_max"], config["checkpoints"]
    eos_ids = model.generation_config.eos_token_id
    eos = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
    active = list(range(g))
    completions, behavior, tops = ([[] for _ in active] for _ in range(3))
    beliefs, reservations, checkpoints, features = ([[] for _ in active] for _ in range(4))
    memory = [(None, 0, 0, 0.0, 0)] * g
    previous_states = np.zeros(g, dtype=int)
    if policy is not None:
        edges, table, done, blend = policy
        from uac.features.belief_pipeline import PrefixStateDiscretizer
    outcomes, uniforms = {}, rng.random(g)
    q, m = np.ones(g), np.full(g, 0.5)
    device = model.device
    model_inputs = torch.tensor([ids] * g, device=device)
    cache = None
    with torch.no_grad():
        for pos in range(1, horizon + 1):
            output = model(input_ids=model_inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = output.past_key_values
            logp = output.logits[:, -1].float().log_softmax(dim=-1)
            sampled = torch.multinomial(logp.exp(), 1)
            values = logp.gather(1, sampled).flatten()
            token_ids = sampled.flatten().tolist()
            log_probabilities = values.tolist()
            # GPU sampling and scoring use the same untruncated categorical distribution.
            top = logp.topk(20, dim=-1).values.cpu().numpy() if args.arm in LAGGED_ARMS or args.arm == "dppo" else None
            keep = []
            k = grid.index(pos) if pos in grid else None
            for row, j in enumerate(active):
                token = token_ids[row]
                completions[j].append(token)
                behavior[j].append(log_probabilities[row])
                if top is not None:
                    tops[j].append(top[row])
                natural = token in eos or pos == horizon
                censored = proxy = False
                if not natural and k is not None:
                    confidence = float(np.exp(top[row, 0])) if top is not None else 0.0
                    if args.arm in LAGGED_ARMS:
                        obs, x, memory[j] = _prefix_stats(
                            tokenizer, completions[j], tops[j], pos, horizon, memory[j], k,
                        )
                        features[j].append(x)
                        eta = critic_prediction(x, critic)
                        if k and policy is not None:
                            old_state = previous_states[j]
                            gamma = blend[k - 1, old_state]
                            m[j] = (1 - gamma) * m[j] + gamma * eta
                        elif k:
                            m[j] = (m[j] + eta) / 2
                        else:
                            m[j] = eta
                        if policy is not None:
                            state = int(np.searchsorted(edges[k], PrefixStateDiscretizer._score(obs), side="right"))
                            previous_states[j] = state
                            if args.arm == PROPOSED:
                                target = apply_reservation_policy(table[k:k + 1], [state], floor, done)[0]
                                q[j] = min(q[j], float(target))
                        if args.arm in (PROPOSED, ARM_NAMES[0]):
                            beliefs[j].append(float(m[j]))
                            reservations[j].append(float(q[j]))
                            checkpoints[j].append(pos)
                            censored = uniforms[j] > q[j]
                    proxy = comparator_stop(args.arm, k, j, confidence, difficulty)
                if natural or censored or proxy:
                    if censored:
                        reward = np.nan
                    elif proxy and args.arm == "t_ppo_bootstrap":
                        reward = float(m[j])
                    else:
                        text = tokenizer.decode(completions[j], skip_special_tokens=True)
                        reward = float(is_answer_correct(extract_boxed_answer(text), gold))
                    outcomes[j] = Trajectory(
                        np.array(completions[j]), reward, tuple(beliefs[j]), tuple(reservations[j]),
                        tuple(checkpoints[j]), tuple(features[j]), float(uniforms[j]), horizon,
                        censored, not proxy,
                    )
                else:
                    keep.append(row)
            if not keep:
                break
            if len(keep) < len(active):
                selected = torch.tensor(keep, device=device)
                cache.batch_select_indices(selected)
                sampled = sampled.index_select(0, selected)
                active = [active[row] for row in keep]
            model_inputs = sampled
    return [outcomes[j] for j in range(g)], behavior


def _token_logprobs(torch, base, prompt_ids, observed, *, grad):
    """Teacher-force only sampled tokens and rematerialize the large vocab projection."""
    from torch.utils.checkpoint import checkpoint

    ids = torch.tensor([*prompt_ids, *observed.tolist()], device=base.device)
    hidden = base.model(input_ids=ids[None, :-1], use_cache=False).last_hidden_state[0, len(prompt_ids) - 1:]
    targets = ids[len(prompt_ids):]
    head = base.get_output_embeddings()

    def chosen_logp(x, y):
        logits = head(x).float()
        return logits.gather(1, y[:, None]).flatten() - logits.logsumexp(dim=1)

    values = []
    for x, y in zip(hidden.split(128), targets.split(128)):
        values.append(checkpoint(chosen_logp, x, y, use_reentrant=False) if grad else chosen_logp(x, y))
    return torch.cat(values)


def _tim_advantages(advantages, ratios, paths, threshold):
    complete = np.array([not p.censored for p in paths], dtype=bool)
    if not complete.any():
        # No complete weight exists. Token IS can still use the observed scores.
        return [a * np.exp(r) for a, r in zip(advantages, ratios)], "token_is", 0.0
    ones = [np.ones(len(r)) for r in ratios]
    prefixes, mode, ess = route_tim_scores(ones, ratios, threshold, complete=complete)
    if mode == "sequence_is":
        coefficients = [np.cumsum(((a - np.r_[a[1:], 0]) * (
            p / np.arange(1, len(p) + 1)))[::-1])[::-1] for a, p in zip(advantages, prefixes)]
    else:
        coefficients = [a * np.exp(r) for a, r in zip(advantages, ratios)]
    if any(not np.isfinite(c).all() for c in coefficients):
        raise RuntimeError("Non-finite detached importance weights")
    return coefficients, mode, ess


def _real(args, config):
    import torch
    from huggingface_hub import HfApi
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "checkpoint.pt"
    saved = load_rlvr_checkpoint(
        args.output_dir, deserializer=lambda f: torch.load(f, map_location="cpu", weights_only=True),
    ) if path.exists() else None
    revision = saved["settings"]["model_revision"] if saved else HfApi().model_info(args.model).sha
    inputs = {key: sha256(path.read_bytes()).hexdigest() for key, path in (
        ("config_sha256", args.config), ("pilot_sha256", args.pilot_gate_json),
        ("training_sha256", args.train_jsonl), ("policy_sha256", args.policy_json),
    ) if path is not None}
    settings = {
        "model": args.model, "model_revision": revision, "arm": args.arm, "seed": args.seed,
        "q_min": args.q_min, "warmup_steps": args.warmup_steps, "max_grad_norm": args.max_grad_norm,
        "ess_threshold": args.ess_threshold, "gpu": torch.cuda.get_device_name(0),
        "repo_revision": os.environ.get("ICML2_REPO_REVISION"),
        "torch_version": str(torch.__version__), "transformers_version": version("transformers"),
        "peft_version": version("peft"), **inputs,
    }
    if saved and saved["settings"] != settings:
        raise ValueError("Resume requires identical training inputs, configuration, GPU and software revision")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    prompts = _training_prompts(args.train_jsonl, tokenizer, config["l_max"])
    if len(prompts) < config["prompts_per_batch"]:
        raise ValueError("Training set must supply at least prompts_per_batch distinct prompts")
    policy = None
    if args.policy_json:
        grid, horizon, table, edges, done = _load_policy(args.policy_json, args.q_min, args.model)
        if grid != config["checkpoints"] or horizon != config["l_max"]:
            raise ValueError("Frozen RLVR policy must use the locked RLVR checkpoint grid and 8k horizon")
        gamma = np.asarray(json.loads(args.policy_json.read_text(encoding="utf-8"))["gamma_seq"], dtype=float)
        if gamma.shape != (len(grid) - 1, done + 1) or not np.all((gamma >= 0) & (gamma <= 1)):
            raise ValueError("Frozen policy needs a valid per-state gamma_seq")
        policy = (edges, table, done, gamma)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = get_peft_model(AutoModelForCausalLM.from_pretrained(
        args.model, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda"), LoraConfig(r=8, lora_alpha=16, lora_dropout=0, task_type="CAUSAL_LM",
                            target_modules=["q_proj", "v_proj"]))
    model.eval()
    base = model.get_base_model()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.0)
    critic = np.zeros(7)
    rows = []
    if saved:
        set_peft_model_state_dict(model, saved["policy_params"])
        optimizer.load_state_dict(saved["optimizer_state"])
        rng.bit_generator.state = saved["rng_state"]
        torch.set_rng_state(saved["torch_rng_state"])
        torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
        critic = np.asarray(saved["critic_params"], dtype=float)
        rows = saved["diagnostics"]
    start = saved["step"] if saved else 0
    if start > args.num_steps:
        raise ValueError("Requested step target is earlier than the committed checkpoint")
    # Checkpointed decoder layers run in training mode only on gradient replay.
    # Qwen has zero attention dropout and these adapters have zero LoRA dropout.
    if float(getattr(base.config, "attention_dropout", 0)) != 0:
        raise ValueError("On-policy replay requires zero attention dropout")
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for previous_step in range(start, args.num_steps):
        started = perf_counter()
        floor = 1.0 if args.arm != PROPOSED or previous_step < args.warmup_steps else args.q_min
        frozen = critic.copy()
        indices = rng.choice(len(prompts), size=config["prompts_per_batch"], replace=False)
        groups, behavior, prompt_ids = [], [], []
        model.eval()
        for i in indices:
            prompt = prompts[i]
            group, old_logp = _sample_group(torch, model, tokenizer, prompt, args, config,
                                            policy, frozen, rng, floor)
            groups.append(group)
            behavior.extend(old_logp)
            prompt_ids.extend([prompt[0]] * len(group))
        advantages, baselines, estimates = batch_advantages(groups)
        paths = [item for group in groups for item in group]
        with torch.no_grad():
            replay = [_token_logprobs(torch, base, ids, item.tokens, grad=False).cpu().numpy()
                      for ids, item in zip(prompt_ids, paths)]
        ratios = [np.asarray(now, dtype=float) - old for now, old in zip(replay, behavior)]
        coefficients, mode, ess = _tim_advantages(advantages, ratios, paths, args.ess_threshold)
        optimizer.zero_grad(set_to_none=True)
        model.train()
        total_loss, max_replay_drift = 0.0, 0.0
        for ids, item, weights, target in zip(prompt_ids, paths, coefficients, replay):
            logp = _token_logprobs(torch, base, ids, item.tokens, grad=True)
            drift = float(np.max(np.abs(logp.detach().cpu().numpy() - target)))
            if not np.isfinite(drift):
                raise RuntimeError("Non-finite on-policy replay log probabilities")
            max_replay_drift = max(max_replay_drift, drift)
            loss = torch_single_pass_rlvr_loss(logp, weights, rollout_count=len(paths))
            loss.backward()
            total_loss += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        model.eval()
        critic, ipw_mse = fit_lagged_critic(frozen, groups, lr=0.25, n_checkpoints=len(config["checkpoints"]))
        step = previous_step + 1
        censored = sum(p.censored for p in paths)
        rows.append({
            "step": step, "arm": args.arm, "policy_snapshot_step": previous_step,
            "critic_snapshot_step": previous_step, "policy_updates": 1, "rollouts": len(paths),
            "ess": ess, "tim_mode": mode, "q_min_effective": floor, "censored_rollouts": censored,
            "complete_ess_paths": len(paths) - censored, "observed_tokens": sum(len(p.tokens) for p in paths),
            "reward_estimate": float(estimates.mean()), "loo_baseline_mean": float(baselines.mean()),
            "grad_norm_before_clip": float(norm), "critic_ipw_mse": ipw_mse, "policy_loss": total_loss,
            "max_abs_behavior_log_ratio": max(float(np.max(np.abs(r))) for r in ratios),
            "max_abs_replay_logprob_drift": max_replay_drift, "elapsed_sec": perf_counter() - started,
        })
        print(json.dumps(rows[-1], allow_nan=False), flush=True)
        if step % args.save_every == 0 or step == args.num_steps:
            state = {
                "step": step, "settings": settings, "policy_params": get_peft_model_state_dict(model),
                "critic_params": critic.tolist(), "critic_step": step, "optimizer_state": optimizer.state_dict(),
                "rng_state": rng.bit_generator.state, "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all(),
            }
            save_rlvr_checkpoint(args.output_dir, state, rows, serializer=torch.save)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=(*ARM_NAMES, PROPOSED_ALIAS))
    parser.add_argument("--model")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "rlvr_rloo.yaml")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/rlvr"))
    parser.add_argument("--pilot-gate-json", type=Path)
    parser.add_argument("--train-jsonl", type=Path)
    parser.add_argument("--policy-json", type=Path)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--max-grad-norm", type=float)
    parser.add_argument("--ess-threshold", type=float)
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-gpu", action="store_true", help="Verify CUDA (automatic in real mode)")
    parser.add_argument("--dry-run-tiny", action="store_true")
    args = parser.parse_args(argv)
    config = load_rlvr_config(args.config)
    validate_model(config["model"])
    args.model = args.model or config["model"]
    validate_model(args.model)
    args.arm = PROPOSED if args.arm == PROPOSED_ALIAS else args.arm
    args.q_min = config["q_min"]
    for name in ("warmup_steps", "max_grad_norm", "ess_threshold"):
        if getattr(args, name) is None:
            setattr(args, name, config[name])
    if args.num_steps is None:
        args.num_steps = 6 if args.dry_run_tiny else None
    if (args.num_steps is None or args.num_steps < (2 if args.dry_run_tiny else 1)
            or not 10 <= args.save_every <= 20 or not 0.20 <= args.q_min <= 1
            or not 0 <= args.warmup_steps or not 0 < args.max_grad_norm < np.inf
            or args.ess_threshold != 0.80 or args.seed < 0):
        parser.error("Invalid step count, warm-up, checkpoint cadence, q_min, clipping norm, ESS or seed")
    if args.dry_run_tiny:
        _tiny(args, args.arm)
        return
    check_rlvr_unlock(args.pilot_gate_json)
    if not args.arm or not args.train_jsonl or (args.arm in LAGGED_ARMS and not args.policy_json):
        parser.error("Real runs need --arm and --train-jsonl; lagged arms also need --policy-json")
    if not 20 <= args.warmup_steps <= 30:
        parser.error("Real RLVR requires 20–30 warm-up steps")
    validate_checkpoints(config["checkpoints"], config["l_max"])
    if config["l_max"] != 8192 or config["checkpoints"][0] != 2048:
        parser.error("The locked comparison requires an 8k horizon and first checkpoint at 2k")
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_math_theorems.py"], cwd=ROOT, check=True)
    _verify_gpu(False)
    _real(args, config)


if __name__ == "__main__":
    main()
