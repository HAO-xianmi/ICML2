"""Detached one-update RLVR scoring, a NumPy runner and resumable state."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.special import expit, softmax

from uac.math_core.censored_policy_gradient import (
    censored_sibling_rloo_baselines, compute_per_token_advantages, compute_prefix_sum_pg,
    ipw_critic_mse_loss,
)
from uac.math_core.exact_martingale_ci import telescoping_aipcw_estimate
from uac.math_core.tim_is import (
    compute_ess, select_tim_mode, sequence_is_martingale_scores, token_is_martingale_scores,
)

ARM_NAMES = (
    "full_8k_same_lagged_mk", "full_8k_plain_rloo", "hard_2k", "t_ppo_bootstrap",
    "dppo", "april", "ours_censored_sibling_rloo",
)
PROPOSED = ARM_NAMES[-1]
LAGGED_ARMS = {ARM_NAMES[0], ARM_NAMES[3], PROPOSED}


def load_rlvr_config(path):
    """Read the locked YAML's flat scalars, inline integer grid and arm list."""
    config = {}
    # ponytail: the locked file uses plain scalars and one block list. Use a
    # general YAML reader at the CLI boundary if the schema gains nested fields.
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.partition("#")[0].strip()
        if not line:
            continue
        if line.startswith("- ") and "baselines" in config:
            config["baselines"].append(line[2:])
            continue
        key, sep, value = line.partition(":")
        if not sep or key in config:
            raise ValueError(f"Invalid locked RLVR configuration line: {raw}")
        value = value.strip()
        if key == "baselines" and not value:
            config[key] = []
        elif value:
            try:
                config[key] = json.loads(value)
            except json.JSONDecodeError:
                config[key] = value
        else:
            raise ValueError(f"Missing configuration value for {key}")
    if tuple(config.get("baselines", ())) != ARM_NAMES:
        raise ValueError("The RLVR configuration must name all seven locked arms in order")
    if (config.get("algorithm") != "on_policy_rloo" or config.get("policy_updates_per_rollout") != 1
            or any(config.get(key) is not False for key in (
                "advantage_std_division", "sequence_length_division", "ppo_clipping"))
            or type(config.get("group_size")) is not int or config["group_size"] < 2
            or type(config.get("prompts_per_batch")) is not int or config["prompts_per_batch"] < 1):
        raise ValueError("The locked configuration requires one on-policy, unnormalized RLOO update")
    return config


def check_rlvr_unlock(pilot_metrics_path):
    """Require measured Gate 2 GO and a bounded observed tail on every panel."""
    if pilot_metrics_path is None:
        raise ValueError("Gate 2 requires measured --pilot-gate-json before real RLVR")
    try:
        payload = json.loads(Path(pilot_metrics_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Gate 2 metrics could not be read: {pilot_metrics_path}") from exc
    if (not isinstance(payload, dict) or payload.get("gate2") != "GO"
            or payload.get("synthetic") is not False):
        raise ValueError("Real RLVR is locked until measured Gate 2 is GO")
    results = payload.get("results", [{"p_tail": payload.get("p_tail")}])
    if not isinstance(results, list) or any(not isinstance(row, dict) for row in results):
        raise ValueError("Gate 2 tail metrics must contain valid per-panel results")
    tails = [row.get("p_tail") for row in results]
    if (payload.get("phase5", "UNLOCKED") != "UNLOCKED" or not tails
            or any(type(p) not in (float, int) or not 0 <= p <= 0.03 for p in tails)):
        raise ValueError("Phase 5 tail gate requires a measured p_tail <= 0.03 on every pilot panel")
    return payload


def route_tim_scores(token_scores, token_log_ratios, threshold=0.80, complete=None):
    """Compute score prefixes using sequence IS at inclusive ESS threshold."""
    ratios = [np.asarray(x, dtype=float) for x in token_log_ratios]
    if len(token_scores) != len(ratios) or not ratios:
        raise ValueError("Supply one score trajectory and log-ratio path per rollout")
    totals = np.array([r.sum() for r in ratios])
    if complete is not None:
        complete = np.asarray(complete, dtype=bool)
        if complete.shape != totals.shape or not complete.any():
            raise ValueError("Sequence ESS requires at least one complete trajectory")
        totals = totals[complete]
    ess = compute_ess(totals)
    mode = select_tim_mode(ess, threshold)
    score = sequence_is_martingale_scores if mode == "sequence_is" else token_is_martingale_scores
    return [score(s, r) for s, r in zip(token_scores, ratios)], mode, ess


def critic_prediction(features, critic):
    return float(expit(np.asarray(features) @ critic))


@dataclass
class Trajectory:
    tokens: np.ndarray
    reward: float
    beliefs: tuple
    reservations: tuple
    checkpoints: tuple
    features: tuple
    u: float
    horizon: int
    censored: bool = False
    critic_observed: bool = True

    def estimate(self):
        if not self.checkpoints:
            return self.reward, True
        value, survived, _ = telescoping_aipcw_estimate(
            self.beliefs, self.reservations, self.reward, self.u,
        )
        return float(value), bool(survived)

    def advantages(self, baseline):
        advantages, observed, abort = compute_per_token_advantages(
            self.reward, self.beliefs, self.reservations, self.u, self.checkpoints,
            self.horizon if self.censored else len(self.tokens), baseline,
        )
        if observed != len(self.tokens) or (abort is not None) != self.censored:
            raise ValueError("Observed tokens and checkpoint censoring decision disagree")
        return advantages


def batch_advantages(groups):
    """Build detached estimates and censored sibling baselines per prompt."""
    estimates = np.array([[rollout.estimate()[0] for rollout in group] for group in groups])
    baselines = censored_sibling_rloo_baselines(estimates)
    advantages = [item.advantages(m0) for group, base in zip(groups, baselines)
                  for item, m0 in zip(group, base)]
    return advantages, baselines, estimates


def fit_lagged_critic(critic, groups, lr, n_checkpoints):
    """Use terminal HT weights for every observed prefix of each trajectory."""
    paths = [item for group in groups for item in group]
    reward = np.array([item.reward for item in paths])
    observed = np.array([not item.censored and item.critic_observed for item in paths])
    q = np.array([item.reservations[-1] if item.reservations else 1.0 for item in paths])
    grad = np.zeros_like(critic)
    loss = 0.0
    # A fixed checkpoint denominator avoids coupling the loss scale to censoring.
    for k in range(n_checkpoints):
        has_prefix = np.array([k < len(item.features) for item in paths])
        use = observed & has_prefix
        if not use.any():
            continue
        x = np.array([item.features[k] for item, include in zip(paths, use) if include])
        prediction = np.full(len(paths), np.nan)
        prediction[use] = expit(x @ critic)
        loss += ipw_critic_mse_loss(prediction, reward, use, q) / n_checkpoints
        residual = prediction[use] - reward[use]
        derivatives = 2 * residual * prediction[use] * (1 - prediction[use]) / q[use]
        grad += derivatives @ x / (len(paths) * n_checkpoints)
    return critic - lr * grad, float(loss)


def comparator_stop(arm, k, sibling, confidence, difficulty=0.0):
    """Checkpoint rules for the controlled one-step comparator adapters."""
    if arm in ("hard_2k", "t_ppo_bootstrap"):
        return k == 0
    if arm == "dppo":
        return k <= 1 and confidence >= 0.85
    if arm == "april":
        return k >= (1 + int(difficulty >= 0.5) + sibling % 2)
    return False


def _atomic_write(path, write):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _sync_diagnostics(directory, rows):
    path = directory / "rlvr_steps.jsonl"
    lines = [json.dumps(row, allow_nan=False, sort_keys=True).encode("utf-8") + b"\n" for row in rows]
    if [row["step"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Checkpoint diagnostics must be contiguous from step one")
    committed = path.read_bytes().splitlines(keepends=True) if path.exists() else []
    if len(committed) <= len(lines) and lines[:len(committed)] == committed:
        with path.open("ab") as stream:
            stream.writelines(lines[len(committed):])
            stream.flush()
            os.fsync(stream.fileno())
    else:
        # Recover a torn JSONL append from the authoritative atomic checkpoint.
        _atomic_write(path, lambda stream: stream.writelines(lines))


def save_rlvr_checkpoint(output_dir, state, diagnostics, *, serializer=None):
    """Commit policy/critic/optimizer/RNG and diagnostics before appending the log."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("checkpoint.pt" if serializer else "checkpoint.json")
    rows = list(diagnostics)
    if len(rows) != state["step"] or any(row["step"] != i for i, row in enumerate(rows, start=1)):
        raise ValueError("Save one diagnostic row per committed policy step")
    envelope = {"schema_version": 1, "state": state, "diagnostics": rows}
    if serializer:
        _atomic_write(path, lambda stream: serializer(envelope, stream))
    else:
        data = json.dumps(envelope, allow_nan=False).encode("utf-8")
        _atomic_write(path, lambda stream: stream.write(data))
    _sync_diagnostics(directory, rows)
    return path


def load_rlvr_checkpoint(output_dir, *, deserializer=None):
    """Load the last complete commit and repair a partially appended diagnostic log."""
    directory = Path(output_dir)
    path = directory / ("checkpoint.pt" if deserializer else "checkpoint.json")
    with path.open("rb") as stream:
        envelope = deserializer(stream) if deserializer else json.load(stream)
    state, rows = envelope["state"], envelope["diagnostics"]
    if envelope["schema_version"] != 1 or len(rows) != state["step"]:
        raise ValueError("Invalid RLVR checkpoint schema or step history")
    _sync_diagnostics(directory, rows)
    return {**state, "diagnostics": rows}


def torch_single_pass_rlvr_loss(log_probs, advantages, token_mask=None, *, rollout_count=None):
    """Negative token-summed detached advantage objective averaged over rollouts."""
    import torch

    if isinstance(advantages, np.ndarray):
        advantages = np.ascontiguousarray(advantages)
    weights = torch.as_tensor(advantages, device=log_probs.device, dtype=log_probs.dtype).detach()
    if weights.shape != log_probs.shape or log_probs.ndim not in (1, 2) or not log_probs.numel():
        raise ValueError("Require nonempty aligned token log probabilities and advantages")
    default_count = log_probs.shape[0] if log_probs.ndim == 2 else 1
    if token_mask is not None:
        if isinstance(token_mask, np.ndarray):
            token_mask = np.ascontiguousarray(token_mask)
        include = torch.as_tensor(token_mask, dtype=torch.bool, device=log_probs.device)
        if include.shape != weights.shape:
            raise ValueError("Token mask must align with the loss tensors")
        weights, log_probs = weights[include], log_probs[include]
    count = default_count if rollout_count is None else rollout_count
    if type(count) is not int or count < 1:
        raise ValueError("rollout_count must be positive")
    return -(log_probs * weights).sum() / count


@dataclass
class TinyBatch:
    groups: list
    token_scores: list
    critic_snapshot_step: int
    critic_snapshot: np.ndarray
    policy_step: int
    q_min_effective: float


class TinyAutoregressiveRLVRRunner:
    """Sample a tabular autoregressive policy and update it once per fresh batch."""

    horizon = 9
    grid = (3, 5, 7)

    def __init__(self, arm, *, seed=42, q_min=0.20, warmup_steps=25, max_grad_norm=10.0,
                 ess_threshold=0.80, lr=0.1, critic_lr=0.25):
        if (arm not in ARM_NAMES or not 0.20 <= q_min <= 1 or warmup_steps < 0
                or not 0 < max_grad_norm < np.inf or ess_threshold != 0.80
                or not 0 < lr < np.inf or not 0 < critic_lr < np.inf):
            raise ValueError("Invalid locked arm or RLVR optimizer settings")
        self.arm, self.q_min, self.warmup_steps = arm, q_min, warmup_steps
        self.max_grad_norm, self.ess_threshold, self.lr, self.critic_lr = (
            max_grad_norm, ess_threshold, lr, critic_lr,
        )
        self.rng = np.random.default_rng(seed)
        self.policy = self.rng.normal(0, 0.15, size=(2, 5, 4))
        self.critic = np.zeros(3)
        self.step = self.critic_step = 0
        self.diagnostics = []

    def _settings(self):
        return {name: getattr(self, name) for name in (
            "arm", "q_min", "warmup_steps", "max_grad_norm", "ess_threshold", "lr", "critic_lr",
        )}

    def state_dict(self):
        return {"step": self.step, "critic_step": self.critic_step, "settings": self._settings(),
                "policy_params": self.policy.tolist(), "critic_params": self.critic.tolist(),
                "optimizer_state": {"algorithm": "sgd", "updates": self.step},
                "rng_state": self.rng.bit_generator.state}

    def load_state_dict(self, state):
        if state["settings"] != self._settings() or state["optimizer_state"]["updates"] != state["step"]:
            raise ValueError("Checkpoint RLVR settings or optimizer step differ")
        self.policy = np.asarray(state["policy_params"], dtype=float)
        self.critic = np.asarray(state["critic_params"], dtype=float)
        self.step, self.critic_step = state["step"], state["critic_step"]
        self.rng.bit_generator.state = state["rng_state"]
        self.diagnostics = list(state["diagnostics"])

    def collect_batch(self):
        groups, token_scores = [], []
        critic = self.critic.copy()
        floor = max(0.50, self.q_min) if self.step < self.warmup_steps else self.q_min
        if self.arm != PROPOSED:
            floor = 1.0
        horizon, grid = self.horizon, self.grid
        for prompt, goal in enumerate(self.rng.integers(0, 2, size=6)):
            group = []
            for sibling in range(4):
                tokens, score, beliefs, replay_grid, reservations, features = [], [], [], [], [], []
                u = float(self.rng.random())
                q, belief, last = 1.0, 0.5, 4
                censored, proxy = False, False
                for pos in range(1, horizon + 1):
                    p = softmax(self.policy[goal, last])
                    token = int(self.rng.choice(len(p), p=p))
                    grad = np.zeros_like(self.policy)
                    grad[goal, last] = -p
                    grad[goal, last, token] += 1
                    score.append(grad)
                    tokens.append(token)
                    last = token
                    if (token == 3 and pos >= 2) or pos == horizon:
                        break
                    if pos not in grid:
                        continue
                    k = grid.index(pos)
                    if self.arm in LAGGED_ARMS:
                        x = np.array([1.0, pos / horizon, np.mean(np.array(tokens) == goal)])
                        features.append(x)
                        eta = critic_prediction(x, critic)
                        belief = eta if k == 0 else (eta + belief) / 2
                    confidence = float(p.max())
                    if comparator_stop(self.arm, k, sibling, confidence, prompt % 2):
                        proxy = True
                        break
                    if self.arm in (ARM_NAMES[0], PROPOSED):
                        if self.arm == PROPOSED:
                            q = min(q, max(floor, 0.40 + 0.50 * abs(2 * belief - 1) - 0.08 * k))
                        replay_grid.append(pos)
                        beliefs.append(belief)
                        reservations.append(q)
                        if u > q:
                            censored = True
                            break
                reward = (np.nan if censored else belief if proxy and self.arm == "t_ppo_bootstrap"
                          else float(sum(tokens) % 2 == goal))
                group.append(Trajectory(np.asarray(tokens), reward, tuple(beliefs), tuple(reservations),
                                        tuple(replay_grid), tuple(features), u, horizon, censored, not proxy))
                token_scores.append(np.asarray(score))
            groups.append(group)
        return TinyBatch(groups, token_scores, self.critic_step, critic, self.step, floor)

    def batch_gradient(self, batch):
        advantages, baselines, estimates = batch_advantages(batch.groups)
        paths = [item for group in batch.groups for item in group]
        scores = batch.token_scores
        prefixes, mode, ess = route_tim_scores(scores, [np.zeros(len(score)) for score in scores],
                                               self.ess_threshold)
        direct, explicit = np.zeros_like(self.policy), np.zeros_like(self.policy)
        for item, score, prefix, adv, m0 in zip(paths, scores, prefixes, advantages, baselines.ravel()):
            direct += np.tensordot(adv, score, axes=1)
            marks = prefix[np.r_[np.array(item.checkpoints, dtype=int) - 1, len(score) - 1]]
            explicit += compute_prefix_sum_pg(item.reward, item.beliefs, item.reservations, item.u, marks, m0)
        return direct / len(paths), {
            "ess": ess, "tim_mode": mode, "critic_snapshot_step": batch.critic_snapshot_step,
            "q_min_effective": batch.q_min_effective, "censored_rollouts": sum(p.censored for p in paths),
            "observed_tokens": sum(len(p.tokens) for p in paths), "reward_estimate": float(estimates.mean()),
            "gradient_equivalence_error": float(np.max(np.abs(direct - explicit)) / len(paths)),
        }

    def train_step(self, batch=None):
        batch = self.collect_batch() if batch is None else batch
        if (batch.policy_step != self.step or batch.critic_snapshot_step != self.critic_step
                or not np.array_equal(batch.critic_snapshot, self.critic)):
            raise ValueError("One fresh on-policy batch is required per optimizer step")
        grad, report = self.batch_gradient(batch)
        norm = float(np.linalg.norm(grad))
        self.policy += self.lr * grad * min(1.0, self.max_grad_norm / max(norm, np.finfo(float).tiny))
        self.critic, loss = fit_lagged_critic(
            batch.critic_snapshot, batch.groups, self.critic_lr, len(self.grid),
        )
        self.step += 1
        self.critic_step = self.step
        report.update(step=self.step, arm=self.arm, policy_updates=1, grad_norm=norm, critic_ipw_mse=loss)
        self.diagnostics.append(report)
        return report
