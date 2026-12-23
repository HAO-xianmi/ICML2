"""CPU-only acceptance checks for trace collection, transfer and replay."""
import gzip
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from uac.data.math_verifier import extract_boxed_answer, is_answer_correct
from uac.data.trace_io import RolloutTrace, TraceShardWriter, load_completed_keys, load_traces
from uac.features.prefix_features import extract_checkpoint_features
from uac.features.belief_pipeline import PrefixBeliefPipeline, PrefixStateDiscretizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-1.7B"
TARGET_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
CHECKPOINTS = [10, 20, 30]
METHODS = {
    "full_horizon_oracle", "uniform_prompt_subsampling", "hard_truncation",
    "belt_deterministic_stopping", "pure_ipcw", "k1_asi", "static_l2_pava",
    "ours_bellman_gpt_ci", "ours_bellman_smartmix",
}


def make_trace(i, j=0):
    length = [8, 24, 31, 40][(i + j) % 4]
    y = (i + j) % 2
    return RolloutTrace(
        str(i), j, "AIME24", MODEL, None, "What is 42?", "42", r"\boxed{42}",
        length, length < 40, y, CHECKPOINTS,
        checkpoint_answers=["42", "42", "42"],
        checkpoint_entropies=[0.4, 0.3, 0.2],
        checkpoint_loop_rates=[0.1, 0.2, 0.15],
    )


def test_answer_verifier():
    assert extract_boxed_answer(r"x \boxed{0} then \boxed{\frac{2}{4}}") == r"\frac{2}{4}"
    assert is_answer_correct(r"$\left(\dfrac{2}{4}\right)$", " 1/2 ")
    assert is_answer_correct(r"\boxed{\text{yes}}", " yes ")
    assert is_answer_correct("042", "42", "AIME24")
    assert not is_answer_correct("1042", "42", "AIME24")
    assert is_answer_correct("(B)", "B", "GPQA-Diamond")
    assert extract_boxed_answer("The final answer is 042.") == "042"
    assert not is_answer_correct("answer B because C is wrong", "C", "GPQA-Diamond")


def test_shard_flush_resume_and_deduplication(tmp_path):
    with TraceShardWriter(tmp_path, shard_size=2) as writer:
        for i in range(3):
            writer.write(make_trace(i))
        assert load_completed_keys(tmp_path) == {("0", 0), ("1", 0)}
    original = {p.name: p.read_bytes() for p in tmp_path.glob("shard_*.jsonl.gz")}
    with TraceShardWriter(tmp_path, shard_size=2) as writer:
        writer.write(make_trace(2))
        writer.write(make_trace(3))
    assert len(load_traces(tmp_path)) == 4
    assert all((tmp_path / name).read_bytes() == data for name, data in original.items())
    with gzip.open(tmp_path / "shard_00010.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps(make_trace(3).to_dict()) + "\n")
    assert len(load_completed_keys(tmp_path)) == 4
    with pytest.raises(ValueError, match="correct"):
        RolloutTrace.from_dict(dict(make_trace(0).to_dict(), correct=2))


@pytest.mark.parametrize("classifier", ["logistic", "hgb"])
def test_grouped_beliefs_and_frozen_transfer(classifier):
    traces = [make_trace(i, j) for i in range(15) for j in range(2)]
    x, done = map(np.stack, zip(*(extract_checkpoint_features(t, CHECKPOINTS, 40) for t in traces)))
    assert x.shape == (30, 3, 11)
    assert np.array_equal(done, np.array([t.total_tokens for t in traces])[:, None] <= CHECKPOINTS)
    capped = replace(traces[0], total_tokens=20, finished_naturally=False)
    assert not extract_checkpoint_features(capped, CHECKPOINTS, 40)[1].any()
    assert PrefixStateDiscretizer().fit(x, done).transform(x, done)[done].min() == 4
    y = np.array([t.correct for t in traces])
    ids = np.array([t.prompt_id for t in traces])
    bounds = np.array([*CHECKPOINTS, 40])
    costs = np.diff(np.minimum(bounds, np.array([t.total_tokens for t in traces])[:, None]), axis=1)
    pipeline = PrefixBeliefPipeline(classifier=classifier)
    result = pipeline.fit_predict_oof(x, done, y, ids, costs, CHECKPOINTS)
    assert len(np.unique(result.fold_ids)) == 5
    assert all(len(set(result.fold_ids[ids == group])) == 1 for group in np.unique(ids))
    assert np.all(result.m_seq[done] == np.broadcast_to(y[:, None], done.shape)[done])
    assert np.array_equal(result.states_seq == result.done_state_id, done)
    p, nu, d = result.markov_params
    assert np.all(p[:, -1, -1] == 1) and np.all(nu[:, -1] == 0) and np.all(d[:, -1] == 0)
    # Every output for the selected fold is invariant to changing its own labels.
    test_rows = result.fold_ids == 0
    changed = y.copy()
    changed[test_rows] = 1 - changed[test_rows]
    refit = PrefixBeliefPipeline(classifier=classifier).fit_predict_oof(
        x, done, changed, ids, costs, CHECKPOINTS,
    )
    active = test_rows[:, None] & ~done
    assert np.array_equal(refit.m_seq[active], result.m_seq[active])
    target = [replace(t, model=TARGET_MODEL) for t in traces]
    tx, td = map(np.stack, zip(*(extract_checkpoint_features(t, CHECKPOINTS, 40) for t in target)))
    unseen = pipeline.predict_frozen(tx, td, y)
    assert unseen.m_seq.shape == done.shape and np.array_equal(unseen.done_mask, td)
    assert np.array_equal(unseen.m_seq[td], np.broadcast_to(y[:, None], td.shape)[td])
    for mod in ("pandas", "pyarrow", "torch", "vllm", "datasets"):
        assert mod not in sys.modules


def run_cli(script, *args, timeout=45):
    # runpy verifies optional binary/GPU modules stay absent in the actual CLI process.
    code = (
        "import runpy,sys; p=sys.argv.pop(1); sys.argv[0]=p; "
        "runpy.run_path(p,run_name='__main__'); "
        "assert not {'pandas','pyarrow','torch','vllm','datasets'}.intersection(sys.modules)"
    )
    return subprocess.run(
        [sys.executable, "-c", code, str(ROOT / "scripts" / script), *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1"}, timeout=timeout,
    )


def test_synthetic_cli_resume_and_model_allowlist(tmp_path):
    args = [
        "--benchmark", "AIME24", "--dry-run-synthetic", "--num-prompts", 8,
        "--rollouts-per-prompt", 4, "--shard-size", 9, "--output-dir", tmp_path,
    ]
    result = run_cli("colab_collect_traces.py", "--model", MODEL, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    paths = {p.name: p.read_bytes() for p in tmp_path.glob("*.jsonl.gz")}
    assert len(paths) == 4 and len(load_completed_keys(tmp_path)) == 32
    result = run_cli("colab_collect_traces.py", "--model", MODEL, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert {p.name: p.read_bytes() for p in tmp_path.glob("*.jsonl.gz")} == paths
    bad = run_cli("colab_collect_traces.py", "--model", "Qwen2.5-Math-1.5B", *args)
    assert bad.returncode != 0 and "ValueError" in bad.stderr and "Qwen2.5-Math-1.5B" in bad.stderr

    report, metrics = tmp_path / "stage_a.md", tmp_path / "stage_a.json"
    stage = run_cli(
        "run_pilot_gate.py", "--trace-dirs", tmp_path, "--stage-a",
        "--target-budget-frac", 0.50, "--n-resamples", 5, "--output", report, "--metrics-json", metrics,
    )
    assert stage.returncode == 0, stage.stdout + stage.stderr
    replay = json.loads(metrics.read_text(encoding="utf-8"))
    assert replay["stage"] == "stage_a" and replay["gate2"] == "NOT_EVALUATED"
    assert len(replay["results"]) == 1 and replay["results"][0]["n_rollouts"] == 32
    assert replay["results"][0]["methods"].keys() == METHODS
    assert "Stage A" in report.read_text(encoding="utf-8")


def test_short_horizon_checkpoint_defaults(tmp_path):
    args = [
        "--model", MODEL, "--benchmark", "AIME24", "--dry-run-synthetic",
        "--num-prompts", 2, "--rollouts-per-prompt", 1, "--l-max", 2048,
        "--output-dir", tmp_path,
    ]
    result = run_cli("colab_collect_traces.py", *args)
    assert result.returncode == 0, result.stdout + result.stderr
    traces = load_traces(tmp_path)
    assert len(traces) == 2
    assert all(trace.checkpoints == [1024] for trace in traces)
    for extra in (["--checkpoints", "1024,4096"], ["--l-max", 1024]):
        invalid = run_cli("colab_collect_traces.py", *args, *extra)
        assert invalid.returncode != 0
        assert "ValueError: checkpoints must be positive increasing integers below l_max" in invalid.stderr


def test_phase2_auto_synthetic_cli(tmp_path):
    result = run_cli(
        "colab_run_phase2_auto.py", "--dry-run-synthetic", "--output-root", tmp_path,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = tmp_path / "PILOT_GATE_REPORT.md"
    payload = json.loads((tmp_path / "pilot_metrics.json").read_text(encoding="utf-8"))
    assert payload["synthetic"] is True and payload["gate2"] == "NOT_EVALUATED"
    assert "NOT_EVALUATED" in report.read_text(encoding="utf-8")
    assert {Path(p).name for p in payload["trace_dirs"]} == {
        "aime24_qwen3_1.7b", "aime24_r1_1.5b", "math500_qwen3_1.7b", "math500_r1_1.5b",
    }
    assert len(payload["results"]) == 4
    assert all(entry["n_prompts"] == 4 for entry in payload["results"])


def test_synthetic_pilot_cli(tmp_path):
    report, metrics = tmp_path / "PILOT_GATE_REPORT.md", tmp_path / "pilot_metrics.json"
    result = run_cli(
        "run_pilot_gate.py", "--dry-run-synthetic", "--num-prompts", 20, "--n-resamples", 50,
        "--output", report, "--metrics-json", metrics,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert payload["synthetic"] is True and payload["gate2"] == "NOT_EVALUATED"
    assert len(payload["results"]) == 4
    for entry in payload["results"]:
        methods = entry["methods"]
        assert methods.keys() == METHODS
        ours = methods["ours_bellman_smartmix"]
        assert ours["ci_full_width"] == pytest.approx(2 * ours["ci_half_width"])
        assert ours["mean_estimate"] == methods["ours_bellman_gpt_ci"]["mean_estimate"]
        assert ours["mean_estimate"] == pytest.approx(ours["true_mean"], abs=0.06)
        assert ours["matched_budget"] is True
        assert entry["passk"]["1"]["per_prompt_audit"]
    body = report.read_text(encoding="utf-8")
    assert "Gate 2" in body and "full width" in body and "half-width" in body
    assert "NOT_EVALUATED" in body and all(method in body for method in METHODS)


def test_pinned_aime_adapter_uses_answer_field():
    spec = importlib.util.spec_from_file_location("collector", ROOT / "scripts/colab_collect_traces.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)

    def load_dataset(repo, config, *, split, revision):
        assert (repo, config, split) == ("HuggingFaceH4/aime_2024", None, "train")
        assert revision == "2fe88a2f1091d5048c0f36abc874fb997b3dd99a"
        return [{"problem": "What is 42?", "solution": "Full solution", "answer": "042"}]

    args = SimpleNamespace(benchmark="AIME24", seed=42, num_prompts=None)
    assert collector._load_benchmark(args, load_dataset) == [
        ("AIME24:00000", None, "What is 42?", "042", None),
    ]
