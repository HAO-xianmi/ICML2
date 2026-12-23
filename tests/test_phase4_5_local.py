"""Local acceptance checks for Stage A, vLLM parity and controlled RLVR."""
import importlib.util
import asyncio
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def cli(script, *args, check=True):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, check=check)


def test_stage_a_sweep(tmp_path):
    from uac.eval.offline_replay import METHOD_NAMES

    md, metrics = tmp_path / "stage.md", tmp_path / "stage.json"
    cli("run_stage_a_eval.py", "--dry-run-synthetic", "--n-resamples", 3,
        "--output-md", md, "--output-json", metrics)
    report = json.loads(metrics.read_text(encoding="utf-8"))
    assert report["synthetic"] and report["budgets"] == [0.5, 0.6, 0.7]
    assert all(tuple(row["methods"]) == METHOD_NAMES and row["passk"] for row in report["results"])
    assert len(report["transfer"]) == 3
    for row in report["transfer"]:
        assert row["source_model"] != row["target_model"]
        assert row["smartmix"]["full_width"] > 0 and row["wsr"]["full_width"] > 0
        assert row["passk"]["1"]["per_prompt_audit"]
    assert all(label in md.read_text(encoding="utf-8") for label in ("SmartMix", "WSR", "M1 -> M2"))


@pytest.mark.parametrize("invariant,mismatch,survived,certified", [
    (True, False, True, True), (False, False, True, False),
    (True, True, True, False), (True, False, False, False),
])
def test_parity_certification(invariant, mismatch, survived, certified):
    from uac.vllm_audit.parity import audit_live_vs_offline_parity

    record = {"prompt_id": "p", "rollout_idx": 0, "token_ids": [1], "correct": 1}
    live = {**record, "token_ids": [2 if mismatch else 1], "survived": survived}
    report = audit_live_vs_offline_parity([live], [record], invariant)
    assert report["certified_exact"] is certified
    assert report["matched_surviving_count"] == int(survived)
    assert report["eps_fp"] == (float(mismatch) if survived else None)
    assert audit_live_vs_offline_parity([live], [], invariant)["certified_exact"] is False


def test_vllm_dry_run(tmp_path):
    cli("colab_vllm_benchmark.py", "--dry-run-synthetic", "--output-dir", tmp_path)
    report = json.loads((tmp_path / "vllm_audit_metrics.json").read_text())
    assert all(row["parity"]["certified_exact"] and row["parity"]["eps_fp"] == 0
               for row in report["certified_exact"])
    assert all(not row["parity"]["certified_exact"] and row["parity"]["eps_fp"] > 0
               for row in report["fast_stock"])
    assert (tmp_path / "vllm_audit_report.md").is_file()


def test_stream_aborts_at_reserved_checkpoint(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from colab_vllm_benchmark import _generate
    from uac.data.trace_io import RolloutTrace

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def encode(self, text, **kwargs):
            return [0]

        def decode(self, ids, **kwargs):
            return r"\boxed{42}"

    class Engine:
        natural = False
        aborts = []

        async def generate(self, inputs, sampling, request_id):
            yield SimpleNamespace(outputs=[SimpleNamespace(
                token_ids=[1, 2] if self.natural else [1, 2, 3], logprobs=[],
                text=r"\boxed{42}", finish_reason="stop" if self.natural else None,
            )], finished=self.natural)

        async def abort(self, request_id):
            self.aborts.append(json.loads(request_id))

    model = "Qwen/Qwen3-1.7B"
    trace = RolloutTrace("p", 0, "MATH-500", model, None, "question", "42", "answer",
                         8, True, 1, [2, 4])
    args = SimpleNamespace(model=model, benchmark="MATH-500", q_min=0.2, checkpoints=[2, 4])
    manifest = {"seed": 42, "temperature": 0.6, "top_p": 0.95}
    policy = ([2, 4], 10, np.array([[0.2, 1], [0.2, 1]]), [[], []], 1)
    engine = Engine()
    row = asyncio.run(_generate(engine, Tokenizer(), dict, None, args, trace, manifest, policy, True))
    assert engine.aborts == [["p", 0]]
    assert row["abort_checkpoint"] == 2 and row["observed_overrun_tokens"] == 1
    assert not row["survived"] and row["token_ids"] == [1, 2] and row["correct"] is None
    engine.natural = True
    row = asyncio.run(_generate(engine, Tokenizer(), dict, None, args, trace, manifest, policy, True))
    assert engine.aborts == [["p", 0]] and row["survived"] and row["correct"] == 1


def test_locked_arms_and_single_pass():
    from uac.rlvr.trainer import ARM_NAMES, TinyAutoregressiveRLVRRunner, load_rlvr_config

    config = load_rlvr_config(ROOT / "configs" / "rlvr_rloo.yaml")
    assert tuple(config["baselines"]) == ARM_NAMES and len(ARM_NAMES) == 7
    for arm in ARM_NAMES:
        runner = TinyAutoregressiveRLVRRunner(arm, warmup_steps=0)
        for step in range(1, 4):
            report = runner.train_step()
            assert report["gradient_equivalence_error"] < 1e-10
            assert report["policy_updates"] == 1 and report["ess"] == pytest.approx(1)
            assert report["arm"] == arm and report["step"] == step


def test_lagged_critic_isolation():
    from uac.rlvr.trainer import TinyAutoregressiveRLVRRunner

    runner = TinyAutoregressiveRLVRRunner("ours_censored_sibling_rloo")
    batch = runner.collect_batch()
    grad, stats = runner.batch_gradient(batch)
    assert stats["critic_snapshot_step"] == 0
    runner.train_step(batch)
    assert runner.step == 1 and runner.critic_step == 1
    runner.critic += 4
    later_grad, later_stats = runner.batch_gradient(batch)
    np.testing.assert_array_equal(grad, later_grad)
    assert stats == later_stats
    assert runner.collect_batch().critic_snapshot_step == 1


def test_ess_routing():
    from uac.math_core.tim_is import select_tim_mode
    from uac.rlvr.trainer import route_tim_scores

    assert select_tim_mode(0.8) == "sequence_is"
    assert select_tim_mode(np.nextafter(0.8, 0)) == "token_is"
    _, mode, ess = route_tim_scores([np.ones((2, 1))] * 2, [np.zeros(2), np.zeros(2)])
    assert mode == "sequence_is" and ess == pytest.approx(1)
    prefixes, mode, ess = route_tim_scores([np.ones((2, 1))] * 2, [np.zeros(2), [-10, -10]])
    assert mode == "token_is" and ess < 0.8
    np.testing.assert_allclose(prefixes[1][-1], 2 * np.exp(-10))


def test_checkpoint_exact_continuation(tmp_path):
    from uac.rlvr.trainer import (
        TinyAutoregressiveRLVRRunner, load_rlvr_checkpoint, save_rlvr_checkpoint,
    )

    runner = TinyAutoregressiveRLVRRunner("ours_censored_sibling_rloo", warmup_steps=2)
    for _ in range(2):
        runner.train_step()
    save_rlvr_checkpoint(tmp_path, runner.state_dict(), runner.diagnostics)
    with (tmp_path / "rlvr_steps.jsonl").open("ab") as stream:
        stream.write(b'{"step":')
    restored = TinyAutoregressiveRLVRRunner(runner.arm, warmup_steps=2)
    restored.load_state_dict(load_rlvr_checkpoint(tmp_path))
    assert restored.train_step() == runner.train_step()
    np.testing.assert_array_equal(restored.policy, runner.policy)
    np.testing.assert_array_equal(restored.critic, runner.critic)
    save_rlvr_checkpoint(tmp_path, restored.state_dict(), restored.diagnostics)
    assert [json.loads(line)["step"] for line in
            (tmp_path / "rlvr_steps.jsonl").read_text().splitlines()] == [1, 2, 3]


@pytest.mark.parametrize("gate,phase,tail,synthetic,allowed", [
    ("NO_GO", "UNLOCKED", 0.01, False, False),
    ("GO", "LOCKED", 0.01, False, False),
    ("GO", "UNLOCKED", 0.031, False, False),
    ("GO", "UNLOCKED", None, False, False),
    ("GO", "UNLOCKED", 0.01, True, False),
    ("GO", "UNLOCKED", 0.03, False, True),
])
def test_unlock(tmp_path, gate, phase, tail, synthetic, allowed):
    from uac.rlvr.trainer import check_rlvr_unlock

    path = tmp_path / "pilot.json"
    path.write_text(json.dumps({"gate2": gate, "phase5": phase, "synthetic": synthetic,
                                "results": [{"p_tail": tail}]}))
    if allowed:
        assert check_rlvr_unlock(path)["gate2"] == "GO"
    else:
        with pytest.raises(ValueError, match="Gate 2|tail"):
            check_rlvr_unlock(path)


def test_rlvr_dry_run(tmp_path):
    cli("colab_rlvr_train.py", "--dry-run-tiny", "--output-dir", tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "rlvr_dry_run_metrics.jsonl").read_text().splitlines()]
    assert {row["arm"] for row in rows} == {"ours_censored_sibling_rloo", "full_8k_same_lagged_mk"}
    assert len(rows) == 12 and all(row["resume_verified"] for row in rows)


@pytest.mark.parametrize("script,mode", [
    ("colab_rlvr_train.py", "--dry-run-tiny"), ("colab_vllm_benchmark.py", "--dry-run-synthetic"),
])
def test_forbidden_model(script, mode, tmp_path):
    run = cli(script, mode, "--model", "Qwen2.5-Math-1.5B", "--output-dir", tmp_path, check=False)
    assert run.returncode and "ValueError" in run.stderr and "Qwen2.5-Math-1.5B" in run.stderr


@pytest.mark.parametrize("name", ["phase2_colab_pilot", "phase4_colab_vllm_audit", "phase5_colab_rlvr"])
def test_notebook_code_compiles(name):
    with (ROOT / "notebooks" / f"{name}.ipynb").open(encoding="utf-8") as stream:
        book = json.load(stream)
    assert book["nbformat"] == 4
    for i, cell in enumerate(book["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{name}:{i}", "exec")


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="optional PyTorch unavailable")
def test_torch_detached_token_sum():
    # The existing pipeline tests assert that torch never enters their process.
    result = subprocess.run([sys.executable, "-c", """
import sys
sys.path.insert(0, "src")
import numpy as np
import torch
from uac.rlvr.trainer import torch_single_pass_rlvr_loss

logp = torch.tensor([[-1.0, -2.0, -3.0], [-1.0, -2.0, -3.0]], requires_grad=True)
advantages = torch.tensor([[2.0, 3.0, 4.0], [1.0, 2.0, 3.0]], requires_grad=True)
loss = torch_single_pass_rlvr_loss(logp, advantages, [[True, True, False], [True, False, False]])
loss.backward()
assert loss.item() == 4.5 and advantages.grad is None
torch.testing.assert_close(logp.grad, torch.tensor([[-1.0, -1.5, 0.0], [-0.5, 0.0, 0.0]]))
logp = torch.tensor([-1.0, -2.0, -3.0], requires_grad=True)
reverse_view = np.array([1.0, 2.0, 3.0])[::-1]
torch_single_pass_rlvr_loss(logp, reverse_view).backward()
torch.testing.assert_close(logp.grad, torch.tensor([-3.0, -2.0, -1.0]))
"""], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

