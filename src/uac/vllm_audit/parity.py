"""Audit matched surviving trajectories and summarize matched workloads."""
from collections.abc import Mapping
from math import isfinite

import numpy as np


def _get(record, name, default=None):
    return record.get(name, default) if isinstance(record, Mapping) else getattr(record, name, default)


def _index(records):
    entries = {}
    for row in records:
        key = (_get(row, "prompt_id"), _get(row, "rollout_idx"))
        if None in key or key in entries:
            raise ValueError(f"Missing or duplicate rollout key {key!r}")
        entries[key] = row
    return entries


def _accuracy(row):
    correct = _get(row, "correct")
    if correct not in (0, 1):
        raise ValueError("A matched surviving trace needs binary terminal correctness")
    return correct


def _tokens_match(live, offline):
    a, b = (_get(row, "token_ids") for row in (live, offline))
    if a is not None and b is not None:
        return tuple(a) == tuple(b)
    a, b = (_get(row, "generated_text", _get(row, "full_text")) for row in (live, offline))
    if not isinstance(a, str) or not isinstance(b, str):
        raise ValueError("Provide token IDs on both records or exact completion text on both")
    return a == b


def audit_live_vs_offline_parity(live_records, offline_records, vllm_batch_invariant):
    """Accuracy is conditional on the same matched surviving keys in both arms."""
    live, offline = _index(live_records), _index(offline_records)
    survivors = {key for key, row in live.items()
                 if _get(row, "survived", _get(row, "survived_all", True))}
    matched = sorted(key for key in survivors & offline.keys()
                     if _get(offline[key], "survived", _get(offline[key], "survived_all", True)))
    count = len(matched)
    mismatches = sum(not _tokens_match(live[key], offline[key]) for key in matched)
    eps = mismatches / count if count else None
    mu_live, mu_offline = (
        sum(_accuracy(rows[key]) for key in matched) / count if count else None
        for rows in (live, offline)
    )
    return {
        "vllm_batch_invariant": vllm_batch_invariant is True,
        "surviving_count": len(survivors), "matched_surviving_count": count,
        "unmatched_surviving_count": len(survivors) - count, "token_mismatch_count": mismatches,
        "token_match_rate": 1 - eps if count else None, "eps_fp": eps,
        "mu_live_surviving": mu_live, "mu_offline_surviving": mu_offline,
        "accuracy_delta": abs(mu_live - mu_offline) if count else None,
        "certified_exact": vllm_batch_invariant is True and eps == 0.0 and count > 0,
    }


def _runtime(records):
    rows = list(records)
    if not rows:
        raise ValueError("Runtime summary requires a nonempty workload")
    times = [_get(r, "latency_sec") for r in rows]
    tokens = [_get(r, "total_tokens") for r in rows]
    if any(x is None or not isfinite(x) or x < 0 for x in tokens + times):
        raise ValueError("Runtime records need finite nonnegative latency_sec and total_tokens")
    batches = {}
    for record in rows:
        batch = _get(record, "timing_batch")
        if batch is not None:
            elapsed = _get(record, "batch_wall_sec")
            if elapsed is None or not isfinite(elapsed) or elapsed <= 0:
                raise ValueError("Each timing batch needs a positive batch_wall_sec")
            if batches.setdefault(batch, elapsed) != elapsed:
                raise ValueError("Inconsistent elapsed time for a runtime batch")
    if batches and any(_get(row, "timing_batch") is None for row in rows):
        raise ValueError("Use batch timing for all records in a workload")
    wall = sum(batches.values()) if batches else sum(times)
    if wall <= 0:
        raise ValueError("Runtime workload has zero duration")
    peaks = [_get(r, "peak_kv_cache") for r in rows]
    peaks = [v for v in peaks if v is not None]
    if any(not isfinite(v) or v < 0 for v in peaks):
        raise ValueError("KV cache measurements must be finite and nonnegative")
    return {
        "tokens_per_sec": sum(tokens) / wall, "prompts_per_min": 60 * len(rows) / wall,
        "p50_sec": float(np.percentile(times, 50)), "p95_sec": float(np.percentile(times, 95)),
        "total_gpu_sec": wall, "peak_kv_cache": max(peaks, default=None),
        "rollout_count": len(rows),
    }


def summarize_runtime_benchmark(live_records, baseline_records):
    """Use elapsed batch wall time for concurrent runs on one allocated GPU."""
    live, baseline = _runtime(live_records), _runtime(baseline_records)
    if live["rollout_count"] != baseline["rollout_count"]:
        raise ValueError("The full and adaptive runtime workloads must have equal request counts")
    lp, bp = live["peak_kv_cache"], baseline["peak_kv_cache"]
    return {**live, "baseline": baseline,
            "speedup_vs_full": baseline["total_gpu_sec"] / live["total_gpu_sec"],
            "peak_kv_cache_reduction_pct": 100 * (1 - lp / bp) if bp and lp is not None else None}


def render_vllm_audit_markdown(audit_results, runtime_results):
    """Render one mode/concurrency result with explicit measurement units."""
    def fmt(values, name):
        value = values[name]
        return "—" if value is None else f"{value:.6g}"

    return "\n".join([
        f"- Certified Exact: {audit_results['certified_exact']}",
        f"- Matched surviving trajectories: {audit_results['matched_surviving_count']} "
        f"({audit_results['unmatched_surviving_count']} unmatched)",
        f"- Token match rate: {fmt(audit_results, 'token_match_rate')}. "
        f"eps_fp: {fmt(audit_results, 'eps_fp')}. "
        f"Absolute accuracy delta: {fmt(audit_results, 'accuracy_delta')}.",
        f"- Tokens/s: {fmt(runtime_results, 'tokens_per_sec')}. "
        f"Requests/min: {fmt(runtime_results, 'prompts_per_min')}.",
        f"- P50 / P95 latency (s): {fmt(runtime_results, 'p50_sec')} / {fmt(runtime_results, 'p95_sec')}. "
        f"Allocated GPU time (s): {fmt(runtime_results, 'total_gpu_sec')}.",
        f"- Speedup vs full: {fmt(runtime_results, 'speedup_vs_full')}×. "
        f"Peak KV cache reduction (%): {fmt(runtime_results, 'peak_kv_cache_reduction_pct')}.",
    ])
