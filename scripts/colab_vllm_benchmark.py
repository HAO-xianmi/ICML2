"""Measure checkpoint cancellation, runtime and live/offline token parity."""
import argparse
import asyncio
from hashlib import sha256
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from colab_collect_traces import ROOT, _record_manifest, _rollout_seed, _trace_from_completion, _verify_gpu
from uac.data.trace_io import load_traces, validate_checkpoints, validate_model
from uac.features.belief_pipeline import PrefixStateDiscretizer
from uac.features.prefix_features import extract_checkpoint_features
from uac.math_core.bellman_optimizer import apply_reservation_policy
from uac.vllm_audit.parity import (
    audit_live_vs_offline_parity, render_vllm_audit_markdown, summarize_runtime_benchmark,
)

MODES = ("certified_exact", "fast_stock")


def _row(live, offline, full, concurrency, invariant):
    return {"concurrency": concurrency, "parity": audit_live_vs_offline_parity(live, offline, invariant),
            "runtime": summarize_runtime_benchmark(live, full)}


def _synthetic(concurrency):
    full = [{"prompt_id": f"p{i // 2}", "rollout_idx": i % 2, "token_ids": [1, 2, i],
             "correct": i % 2, "total_tokens": 3, "latency_sec": 2 + i / 10,
             "peak_kv_cache": 0.8} for i in range(6)]
    payload = {}
    for mode in MODES:
        live = [{**r, "survived": i != 0, "total_tokens": 2 if i == 0 else 3,
                 "latency_sec": r["latency_sec"] * 0.85, "peak_kv_cache": 0.6}
                for i, r in enumerate(full)]
        if mode == "fast_stock":
            live[1]["token_ids"] = [1, 3, 1]
            live[1]["correct"] = 0
        payload[mode] = [_row(live, full, full, c, mode == "certified_exact") for c in concurrency]
    return payload


def _load_policy(path, q_min, model):
    policy = json.loads(path.read_text(encoding="utf-8"))
    grid, horizon = policy["checkpoints"], policy["l_max"]
    validate_checkpoints(grid, horizon)
    table = np.asarray(policy["q_star"], dtype=float)
    edges = [np.asarray(e, dtype=float) for e in policy["state_edges"]]
    done = policy["done_state_id"]
    if (policy.get("q_min") != q_min or policy.get("target_model", model) != model
            or type(done) is not int or done < 1 or table.shape != (len(grid), done + 1)
            or len(edges) != len(grid) or not np.all((q_min <= table) & (table <= 1))
            or np.any(table[:, done] != 1)
            or any(e.ndim != 1 or len(e) >= done or not np.isfinite(e).all()
                   or np.any(np.diff(e) <= 0) for e in edges)):
        raise ValueError("Invalid policy table, frozen state edges, absorbing state, q_min or target model")
    return grid, horizon, table, edges, done


def _prefix_state(args, trace, completion, tokenizer, grid, horizon, edges, k):
    cutoff = grid[k]
    token_ids = completion.token_ids[:cutoff]
    text = tokenizer.decode(token_ids, skip_special_tokens=True)
    prefix = SimpleNamespace(token_ids=token_ids, text=text,
                             logprobs=(completion.logprobs or [])[:cutoff], finish_reason="length")
    item = (trace.prompt_id, trace.difficulty_level, trace.prompt_text, trace.gold_answer, None)
    partial = _trace_from_completion(args, (item, trace.rollout_idx), prefix, tokenizer)
    features, _ = extract_checkpoint_features(partial, grid[:k + 1], horizon)
    score = PrefixStateDiscretizer._score(features[-1])
    return int(np.searchsorted(edges[k], score, side="right"))


async def _abort(engine, request_id):
    fallback = getattr(engine, "abort_request", None)
    result = fallback(request_id) if fallback else engine.abort(request_id)
    if inspect.isawaitable(result):
        await result


async def _generate(engine, tokenizer, params_type, output_kind, args, trace, manifest, policy, adaptive):
    grid, horizon, table, edges, done = policy
    rid = json.dumps(trace.key, separators=(",", ":"))
    seed = _rollout_seed(manifest["seed"], args.model, *trace.key)
    u = np.random.default_rng(_rollout_seed(manifest["seed"], "audit-censor", *trace.key)).random()
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": trace.prompt_text + "\n\nGive the final answer in \\boxed{}."}],
        tokenize=False, add_generation_prompt=True,
    )
    input_ids = tokenizer.encode(formatted, add_special_tokens=False)
    if len(input_ids) + horizon > max(32768, horizon + 2048):
        raise ValueError(f"Prompt {trace.prompt_id} plus policy horizon exceeds model context")
    sampling = params_type(n=1, max_tokens=horizon, temperature=manifest["temperature"],
                           top_p=manifest["top_p"], logprobs=20, seed=seed, output_kind=output_kind)
    started = perf_counter()
    q, k, stopped, completion = 1.0, 0, None, None
    stream = engine.generate({"prompt_token_ids": input_ids}, sampling, request_id=rid)
    try:
        async for update in stream:
            completion = update.outputs[0]
            size = len(completion.token_ids)
            natural = completion.finish_reason == "stop"
            while adaptive and k < len(grid) and (grid[k] < size or (grid[k] == size and not natural)):
                state = _prefix_state(args, trace, completion, tokenizer, grid, horizon, edges, k)
                cap = apply_reservation_policy(table[k:k + 1], [state], args.q_min, done)[0]
                q = min(q, float(cap))
                if u > q:
                    stopped = grid[k]
                    await _abort(engine, rid)
                    break
                k += 1
            if stopped is not None or update.finished:
                break
    finally:
        await stream.aclose()
    if completion is None:
        raise RuntimeError(f"vLLM returned no completion for {trace.key!r}")
    if stopped is None and completion.finish_reason not in {"stop", "length"}:
        raise RuntimeError(f"Unexpected vLLM termination for {trace.key!r}: {completion.finish_reason}")
    ids = list(completion.token_ids)
    text = completion.text
    correct = None
    if stopped is None:
        from uac.data.math_verifier import extract_boxed_answer, is_answer_correct
        correct = int(is_answer_correct(extract_boxed_answer(text), trace.gold_answer, args.benchmark))
    return {"prompt_id": trace.prompt_id, "rollout_idx": trace.rollout_idx, "survived": stopped is None,
            "generated_text": text if stopped is None else tokenizer.decode(ids[:stopped], skip_special_tokens=True),
            "token_ids": ids if stopped is None else ids[:stopped], "correct": correct,
            "total_tokens": len(ids), "abort_checkpoint": stopped,
            "observed_overrun_tokens": len(ids) - stopped if stopped is not None else 0,
            "final_reservation": q, "latency_sec": perf_counter() - started}


def _kv_cache_usage():
    from prometheus_client import REGISTRY
    names = {"vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"}
    return max((sample.value for metric in REGISTRY.collect() for sample in metric.samples
                if sample.name in names), default=None)


def _commit_batch(path, rows):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(rows, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


async def _workload(engine, tokenizer, sampling, output_kind, args, traces, manifest, policy,
                    concurrency, directory, adaptive):
    directory.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)

    results = []
    # ponytail: bounded timing waves. Use a continuous queue if cross-wave
    # occupancy becomes an experiment target.
    wave = max(64, concurrency)
    for start in range(0, len(traces), wave):
        path = directory / f"batch-{start:07d}.json"
        partial = path.with_suffix(".partial.json")
        chunk = traces[start:start + wave]
        if path.exists():
            rows = json.loads(path.read_text(encoding="utf-8"))
            if [(r["prompt_id"], r["rollout_idx"]) for r in rows] != [t.key for t in chunk]:
                raise ValueError(f"Runtime checkpoint keys differ in {path}")
        else:
            finished = []

            async def request(trace):
                async with sem:
                    record = await _generate(
                        engine, tokenizer, sampling, output_kind, args, trace, manifest, policy, adaptive,
                    )
                    finished.append((perf_counter(), record))
                    return record

            started = perf_counter()
            pending = asyncio.gather(*(request(trace) for trace in chunk))
            peak = None
            saved_count = 0
            while not pending.done():
                await asyncio.wait({pending}, timeout=0.1)
                sample = _kv_cache_usage()
                if sample is not None:
                    peak = max(sample, peak if peak is not None else 0)
                if not pending.done() and len(finished) - saved_count >= 64:
                    # Preserve incremental records on Drive. An interrupted
                    # wave is replayed to get a comparable elapsed time.
                    saved_count = len(finished)
                    snapshot = [record.copy() for _, record in finished]
                    await asyncio.to_thread(_commit_batch, partial, snapshot)
            rows = await pending
            timing = finished[-1][0] - started
            for row in rows:
                row.update(timing_batch=start, batch_wall_sec=timing, peak_kv_cache=peak)
            _commit_batch(path, rows)
        partial.unlink(missing_ok=True)
        results.extend(rows)
    return results


async def _real(args, invariant):
    # VLLM_BATCH_INVARIANT must be set by main before the first vLLM import.
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams, envs
    from vllm.sampling_params import RequestOutputKind

    if invariant and getattr(envs, "VLLM_BATCH_INVARIANT", None) is not True:
        raise RuntimeError("This vLLM release does not expose active VLLM_BATCH_INVARIANT support")
    reference = args.offline_reference_dir
    if args.output_dir.resolve().is_relative_to(reference.resolve()):
        raise ValueError("Place the audit output outside the archived reference directory")
    manifest = json.loads((reference / "collection_manifest.json").read_text(encoding="utf-8"))
    traces = load_traces(reference)
    policy = _load_policy(args.policy_json, args.q_min, args.model)
    args.checkpoints = policy[0]
    grid, horizon = policy[:2]
    if (manifest.get("dry_run_synthetic") is not False or manifest.get("model") != args.model
            or manifest.get("benchmark") != args.benchmark or manifest.get("l_max") != horizon
            or manifest.get("checkpoints") != grid or manifest.get("expected_rollouts") != len(traces)
            or not traces or not manifest.get("model_revision")
            or any((t.model, t.benchmark, t.checkpoints) != (args.model, args.benchmark, grid) for t in traces)):
        raise ValueError("Supply a complete measured collector reference matching model, benchmark and policy grid")
    if args.benchmark == "LiveCodeBench":
        raise ValueError("LiveCodeBench requires a sandbox judge; use a math benchmark for the live audit")
    import torch
    digest = sha256(args.policy_json.read_bytes())
    digest.update((reference / "collection_manifest.json").read_bytes())
    for shard in sorted(reference.glob("shard_*.jsonl.gz")):
        with shard.open("rb") as stream:
            for data in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(data)
    settings = {"mode": args.mode, "model": args.model, "benchmark": args.benchmark,
                "concurrency": args.concurrency, "vllm_version": version("vllm"),
                "gpu": torch.cuda.get_device_name(0), "gpu_cc": list(torch.cuda.get_device_capability(0)),
                "repo_revision": os.environ.get("ICML2_REPO_REVISION"), "inputs_sha256": digest.hexdigest()}
    _record_manifest(args.output_dir, settings)
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=args.model, revision=manifest["model_revision"], tokenizer_revision=manifest["model_revision"],
        max_model_len=max(32768, horizon + 2048), max_num_seqs=max(args.concurrency),
        enable_prefix_caching=False, max_logprobs=20,
    ))
    tokenizer = engine.get_tokenizer()
    if inspect.isawaitable(tokenizer):
        tokenizer = await tokenizer
    result = []
    try:
        # Exclude lazy initialization/compilation from both timed workloads.
        await _generate(engine, tokenizer, SamplingParams, RequestOutputKind.CUMULATIVE,
                        args, traces[0], manifest, policy, False)
        for c in args.concurrency:
            paths = args.output_dir / f"concurrency-{c}"
            full, live = [await _workload(
                engine, tokenizer, SamplingParams, RequestOutputKind.CUMULATIVE,
                args, traces, manifest, policy, c, paths / name, adaptive,
            ) for name, adaptive in (("full", False), ("adaptive", True))]
            row = _row(live, traces, full, c, invariant)
            row["full_live_vs_offline"] = audit_live_vs_offline_parity(full, traces, invariant)
            row["adaptive_vs_full_live"] = audit_live_vs_offline_parity(live, full, invariant)
            row["observed_overrun_tokens"] = sum(record["observed_overrun_tokens"] for record in live)
            result.append(row)
    finally:
        shutdown = getattr(engine, "shutdown", None)
        if shutdown:
            shutdown()
    return {args.mode: result, "provenance": settings}


def _write(output, payload, synthetic):
    output.mkdir(parents=True, exist_ok=True)
    lines = ["# vLLM dual-mode audit", "",
             "Synthetic protocol check." if synthetic else "Measured runtime. Parity targets matched survivors.",
             "", "Runtime excludes warm-up and Drive writes. KV cache peaks use sampled engine telemetry.", ""]
    for mode in MODES:
        for row in payload.get(mode, []):
            lines += [f"## {mode} · concurrency {row['concurrency']}", "",
                      render_vllm_audit_markdown(row["parity"], row["runtime"]), ""]
            if "observed_overrun_tokens" in row:
                lines += [f"Observed streamed tokens beyond abort checkpoints: {row['observed_overrun_tokens']}.", ""]
    (output / "vllm_audit_report.md").write_text("\n".join(lines), encoding="utf-8")
    (output / "vllm_audit_metrics.json").write_text(
        json.dumps({"synthetic": synthetic, **payload}, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default=MODES[0])
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--benchmark", default="MATH-500")
    parser.add_argument("--concurrency", default="16,64,128")
    parser.add_argument("--q-min", type=float, default=0.20)
    parser.add_argument("--policy-json", type=Path)
    parser.add_argument("--offline-reference-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/vllm"))
    parser.add_argument("--verify-gpu", action="store_true", help="Verify CUDA (automatic in real mode)")
    parser.add_argument("--allow-legacy-gpu", action="store_true", help="Explicit hardware override, stock mode only")
    parser.add_argument("--dry-run-synthetic", action="store_true")
    args = parser.parse_args(argv)
    validate_model(args.model)
    args.concurrency = list(dict.fromkeys(int(v) for v in args.concurrency.split(",")))
    if min(args.concurrency) < 1 or not 0.20 <= args.q_min <= 1:
        parser.error("Concurrency must be positive and q_min must be in [0.20, 1]")
    invariant = args.mode == "certified_exact"
    os.environ["VLLM_BATCH_INVARIANT"] = "1" if invariant else "0"
    if args.dry_run_synthetic:
        payload = _synthetic(args.concurrency)
    else:
        if not args.policy_json or not args.offline_reference_dir:
            parser.error("Real mode requires --policy-json and --offline-reference-dir")
        if args.allow_legacy_gpu and (invariant or not args.verify_gpu):
            parser.error("The legacy override requires --verify-gpu and fast_stock")
        subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_math_theorems.py"], cwd=ROOT, check=True)
        _verify_gpu(args.allow_legacy_gpu)
        payload = asyncio.run(_real(args, invariant))
    _write(args.output_dir, payload, args.dry_run_synthetic)


if __name__ == "__main__":
    main()
