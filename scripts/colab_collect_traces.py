"""Collect resumable full-horizon vLLM traces or CPU-only synthetic traces."""

import argparse
from hashlib import blake2s
from importlib.metadata import PackageNotFoundError, version
from inspect import signature
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uac.data.math_verifier import extract_boxed_answer, is_answer_correct
from uac.data.trace_io import (
    TraceShardWriter,
    RolloutTrace,
    load_completed_keys,
    validate_checkpoints,
    validate_model,
)
from uac.features.prefix_features import compute_ngram_loop_rate, compute_verification_density

DEFAULT_CHECKPOINTS = (1024, 2048, 3072, 4096, 6144, 8192, 12288)
DATASETS = {
    # Pin the data used for prompt IDs, ordering and resume across notebook sessions.
    "MATH-500": ("HuggingFaceH4/MATH-500", None, "test", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
    "AIME24": ("HuggingFaceH4/aime_2024", None, "train", "2fe88a2f1091d5048c0f36abc874fb997b3dd99a"),
    "AIME25": ("math-ai/aime25", None, "test", "563bb8404243c5f09de6ec262f2db674fe5bce9b"),
    "OlympiadBench": ("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", "train",
                      "91184b52131e7fc9455fef848035173aea8cc01a"),
    "GPQA-Diamond": ("Idavidrein/gpqa", "gpqa_diamond", "train", "83022cefff930aea54f654c0b282e74b9eeda5c6"),
    "GSM8K": ("openai/gsm8k", "main", "test", "740312add88f781978c0658806c59bc2815b9866"),
    "LiveCodeBench": ("livecodebench/code_generation_lite", None, "test",
                      "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"),
}


def _rollout_seed(seed, *parts):
    payload = json.dumps((seed, *parts)).encode("utf-8")
    return int.from_bytes(blake2s(payload, digest_size=4).digest(), "big") % (2**31)


def synthetic_traces(
    model, benchmark, n_prompts, r, l_max=16384, checkpoints=DEFAULT_CHECKPOINTS,
    seed=42, completed=(),
):
    """Yield seeded short, dead-loop, overthinking and fluctuating trajectories."""
    validate_model(model)
    checkpoints = list(checkpoints)
    validate_checkpoints(checkpoints, l_max)
    for prompt in range(n_prompts):
        pid = f"{benchmark}:{prompt:05d}"
        gpqa = benchmark == "GPQA-Diamond"
        gold = "ABCD"[prompt % 4] if gpqa else str((42 + prompt) % 1000)
        wrong = "ABCD"[(prompt + 1) % 4] if gpqa else str((43 + prompt) % 1000)
        difficulty = (prompt * 31) % 5 + 1
        for rollout in range(r):
            if (pid, rollout) in completed:
                continue
            rng = random.Random(_rollout_seed(seed, model, benchmark, prompt, rollout))
            kind = rng.choices(range(4), weights=(16, 13 + 4 * difficulty, 25, 36))[0]
            length_bounds = ((0.01, 0.08), (0.68, 1.0), (0.42, 0.95), (0.15, 0.95))
            length = max(1, round(l_max * rng.uniform(*length_bounds[kind])))
            if kind == 1 and rng.random() < 0.45:
                length = l_max
            correct = int(rng.random() < (0.98, 0.025, 0.975, 0.65 - 0.05 * difficulty)[kind])
            final = gold if correct else wrong
            tentative = (gold, wrong, gold, gold if rng.random() < 0.5 else wrong)[kind]
            answers, entropies, margins, loops, densities, extra = [], [], [], [], [], []
            for c in checkpoints:
                if kind == 3 and rng.random() < 0.27:
                    tentative = wrong if tentative == gold else gold
                answers.append(final if length <= c else tentative)
                entropies.append(max(0.0, rng.gauss((0.14, 0.26, 0.42, 1.28)[kind], 0.15 + kind * 0.04)))
                margins.append(max(0.0, rng.gauss((2.1, 1.8, 1.7, 0.47)[kind], 0.22)))
                loop = min(1.0, max(0.0, rng.gauss((0.05, 0.82, 0.15, 0.31)[kind], 0.10)))
                loops.append(loop)
                extra.append({"loop_8gram": 0.86 * loop})
                if benchmark == "LiveCodeBench":
                    extra[-1]["code_correct"] = int(answers[-1] == gold)
                densities.append(max(0.0, rng.gauss((0.5, 1.1, 4.2, 2.2)[kind], 0.5)))
            reasoning = ("Resolved directly.", "Repeat the same step. " * 20,
                         "Wait, let me verify. " * 20, "Alternatively, try another case. " * 10)[kind]
            yield RolloutTrace(
                pid, rollout, benchmark, model, difficulty, f"Synthetic exercise {prompt}", gold,
                reasoning + rf" \boxed{{{final}}}", length, length < l_max, correct,
                checkpoints, extra, answers, entropies, margins, loops, densities,
            )


def _verify_gpu(allow_legacy):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install Colab requirements with a CUDA-enabled PyTorch build") from exc
    print(f"PyTorch {torch.__version__} (CUDA {torch.version.cuda})", flush=True)
    # Read metadata without loading vLLM's CUDA extensions during the preflight.
    try:
        vllm_version = version("vllm")
    except PackageNotFoundError:
        vllm_version = "not installed"
    print(f"vLLM {vllm_version}", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a Colab L4, A100 or H100 runtime.")
    device = torch.cuda.get_device_properties(0)
    name, capability = device.name, (device.major, device.minor)
    print(f"GPU {name} (compute capability {device.major}.{device.minor}, "
          f"{device.total_memory / 2**30:.1f} GiB VRAM)", flush=True)
    if not allow_legacy and (capability < (8, 0) or "T4" in name.upper()):
        raise RuntimeError("The pilot requires Ampere or newer CUDA hardware. T4 is unsupported.")
    return device.total_memory


def _load_benchmark(args, load_dataset):
    repo, config, split, revision = DATASETS[args.benchmark]
    try:
        if args.benchmark == "LiveCodeBench":
            # Load release-v1's JSON directly with modern datasets versions.
            source = f"hf://datasets/{repo}@{revision}/test.jsonl"
            rows = load_dataset("json", data_files={"test": source}, split=split)
        else:
            rows = load_dataset(repo, config, split=split, revision=revision)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {args.benchmark} from {repo} at {revision}. "
            "Check network, Hugging Face access and the installed datasets version."
        ) from exc
    prompts = []
    for index, row in enumerate(rows):
        bench = args.benchmark
        pid = f"{bench}:{index:05d}"
        level = row.get("level", row.get("difficulty"))
        if bench == "GPQA-Diamond":
            options = [row["Correct Answer"], *(row[f"Incorrect Answer {j}"] for j in range(1, 4))]
            order = list(range(4))
            random.Random(_rollout_seed(args.seed, pid)).shuffle(order)
            text = row["Question"] + "\n" + "\n".join(
                f"{letter}. {options[j]}" for letter, j in zip("ABCD", order)
            )
            gold = "ABCD"[order.index(0)]
        elif bench == "OlympiadBench":
            answers = row.get("final_answer")
            # This adapter uses text-only, single-answer English competition math.
            if not answers or len(answers) != 1 or row.get("is_multiple_answer"):
                continue
            text, gold = row["question"], answers[0]
        elif bench == "LiveCodeBench":
            text, gold = row["question_content"], f"LiveCodeBench:{row['question_id']}"
            if row.get("starter_code"):
                text += "\n\nStarter code:\n" + row["starter_code"]
        else:
            text, gold = row.get("problem") or row.get("question"), row.get("answer")
            if bench == "GSM8K":
                gold = gold.rsplit("####", 1)[-1].strip()
        if not text or gold is None or not str(gold).strip():
            raise ValueError(f"Missing question or answer for {pid}")
        prompts.append((pid, level, str(text), str(gold), row if bench == "LiveCodeBench" else None))
        if args.num_prompts is not None and len(prompts) >= args.num_prompts:
            break
    if not prompts:
        raise ValueError(f"{args.benchmark} has no compatible rows")
    return prompts


def _score_code(command, problem, completion):
    # The explicit external judge owns isolation and scoring of generated code.
    judged = subprocess.run(
        shlex.split(command), text=True, encoding="utf-8",
        input=json.dumps({"problem": problem, "completion": completion}),
        capture_output=True, timeout=180, check=True,
    )
    score = json.loads(judged.stdout)
    if type(score) is not int or score not in (0, 1):
        raise ValueError("The LiveCodeBench judge must return JSON 0 or 1")
    return score


def _trace_from_completion(args, item, completion, tokenizer):
    (pid, level, text, gold, code_problem), rollout = item
    tokens = completion.token_ids
    features, answers, entropies, margins, loops, density = [], [], [], [], [], []
    for c in args.checkpoints:
        end = min(c, len(tokens))
        trailing = tokens[max(0, end - 256):end]
        prefix = tokenizer.decode(tokens[:end], skip_special_tokens=True)
        window = tokenizer.decode(trailing, skip_special_tokens=True)
        answers.append(extract_boxed_answer(prefix))
        loops.append(compute_ngram_loop_rate(trailing))
        feature = {"loop_8gram": compute_ngram_loop_rate(trailing, n=8)}
        if code_problem is not None and end < len(tokens):
            feature["code_correct"] = _score_code(args.livecodebench_judge, code_problem, prefix)
        features.append(feature)
        density.append(compute_verification_density(window))
        h, gaps = [], []
        for logprobs in (completion.logprobs or [])[max(0, end - 256):end]:
            if not logprobs:
                continue
            top = sorted(
                (v.logprob for v in logprobs.values() if math.isfinite(v.logprob)), reverse=True,
            )[:20]
            if len(top) < 2:
                continue
            # Renormalized top-20 entropy proxy and top-1/top-2 log-prob gap.
            weights = [math.exp(p - top[0]) for p in top]
            normalizer = sum(weights)
            h.append(-sum(w / normalizer * math.log(w / normalizer) for w in weights if w))
            gaps.append(top[0] - top[1])
        entropies.append(sum(h) / len(h) if h else None)
        margins.append(sum(gaps) / len(gaps) if gaps else None)

    if completion.finish_reason not in {"stop", "length"}:
        raise RuntimeError(f"Unexpected generation finish reason for {pid}: {completion.finish_reason}")
    if code_problem is None:
        correct = int(is_answer_correct(extract_boxed_answer(completion.text), gold, args.benchmark))
    else:
        correct = _score_code(args.livecodebench_judge, code_problem, completion.text)
    return RolloutTrace(
        pid, rollout, args.benchmark, args.model, level, text, gold, completion.text,
        len(tokens), completion.finish_reason == "stop", correct, args.checkpoints,
        features, answers, entropies, margins, loops, density,
    )


def _record_manifest(directory, settings):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "collection_manifest.json"
    # Commit complete metadata before the first rollout. Run one collector
    # per panel directory to keep the experimental settings fixed.
    if path.exists():
        recorded = json.loads(path.read_text(encoding="utf-8"))
        if recorded != settings:
            differences = sorted(k for k in recorded.keys() | settings.keys()
                                 if recorded.get(k) != settings.get(k))
            raise ValueError(f"Resume configuration mismatch in {path}: {', '.join(differences)}")
        return
    if any(directory.glob("shard_*.jsonl.gz")):
        raise ValueError(f"Existing shards in {directory} have no collection manifest")
    with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
        stream.write((json.dumps(settings, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _collect_real(args, settings, completed):
    if args.attention_backend:
        os.environ["VLLM_ATTENTION_BACKEND"] = args.attention_backend
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError("Real collection requires the Colab datasets and vLLM dependencies") from exc

    prompts = _load_benchmark(args, load_dataset)
    valid_keys = {(prompt[0], j) for prompt in prompts for j in range(args.rollouts_per_prompt)}
    if completed.difference(valid_keys):
        raise ValueError("Existing rollout keys do not belong to the selected benchmark panel")
    path = args.output_dir / "collection_manifest.json"
    if path.exists():
        model_revision = json.loads(path.read_text(encoding="utf-8"))["model_revision"]
    else:
        model_revision = HfApi().model_info(args.model).sha
    settings.update(
        model_revision=model_revision, dataset=list(DATASETS[args.benchmark]), expected_rollouts=len(valid_keys),
        vllm_version=version("vllm"), datasets_version=version("datasets"),
    )
    backend = os.environ.get("VLLM_ATTENTION_BACKEND")
    # Keep default settings compatible with manifests written before these flags existed.
    if backend:
        settings["attention_backend"] = backend
    if args.enforce_eager:
        settings["enforce_eager"] = True
    if args.gpu_memory_utilization != 0.90:
        settings["gpu_memory_utilization"] = args.gpu_memory_utilization
    _record_manifest(args.output_dir, settings)
    pending = ((prompt, j) for prompt in prompts for j in range(args.rollouts_per_prompt)
               if (prompt[0], j) not in completed)
    if len(completed) == len(valid_keys):
        print(f"All {len(valid_keys)} rollouts already committed.", flush=True)
        return
    context_limit = max(32768, args.l_max + 2048)
    engine_kwargs = {}
    if args.enforce_eager:
        engine_kwargs["enforce_eager"] = True
    # Recent vLLM uses attention_config. Older releases read the environment variable.
    if args.attention_backend and "attention_config" in signature(LLM).parameters:
        engine_kwargs["attention_config"] = {"backend": args.attention_backend}
    llm = LLM(model=args.model, revision=model_revision, tokenizer_revision=model_revision,
              max_model_len=context_limit, max_logprobs=20,
              gpu_memory_utilization=args.gpu_memory_utilization, **engine_kwargs)
    tokenizer = llm.get_tokenizer()
    with TraceShardWriter(args.output_dir, args.shard_size) as writer:
        for batch in iter(lambda: list(islice(pending, args.batch_size)), []):
            inputs, parameters = [], []
            for (pid, _, text, _, code_problem), j in batch:
                instruction = ("\n\nGive the final answer in \\boxed{}."
                               if code_problem is None else "\n\nReturn a Python solution in a code block.")
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text + instruction}],
                    tokenize=False, add_generation_prompt=True,
                )
                token_ids = tokenizer.encode(formatted, add_special_tokens=False)
                if len(token_ids) + args.l_max > context_limit:
                    raise ValueError(f"Prompt {pid} plus l_max exceeds model context")
                inputs.append({"prompt_token_ids": token_ids})
                parameters.append(SamplingParams(
                    n=1, max_tokens=args.l_max, temperature=args.temperature, top_p=args.top_p,
                    logprobs=20, seed=_rollout_seed(args.seed, args.model, pid, j),
                ))
            outputs = llm.generate(inputs, parameters, use_tqdm=False)
            for item, output in zip(batch, outputs, strict=True):
                writer.write(_trace_from_completion(args, item, output.outputs[0], tokenizer))
            print(f"Processed {len(completed) + len(batch)} / {len(valid_keys)} rollouts in this panel "
                  f"({len(batch)} new in batch)", flush=True)
            completed.update((prompt[0], j) for prompt, j in batch)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--benchmark", choices=DATASETS, required=True)
    parser.add_argument("--rollouts-per-prompt", type=int, required=True)
    parser.add_argument("--l-max", type=int, default=16384)
    parser.add_argument("--checkpoints", help="Comma-separated checkpoints (default: grid below --l-max)")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--shard-size", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-gpu", action="store_true")
    parser.add_argument("--allow-legacy-gpu", action="store_true")
    parser.add_argument("--attention-backend", help="vLLM backend, e.g. TRITON_ATTN, FLASHINFER or FLASH_ATTN")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--dry-run-synthetic", action="store_true")
    parser.add_argument("--num-prompts", type=int)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--livecodebench-judge", help="External sandboxed judge command (JSON input, JSON 0/1 output)")
    args = parser.parse_args(argv)
    validate_model(args.model)
    if args.checkpoints is None:
        args.checkpoints = [c for c in DEFAULT_CHECKPOINTS if c < args.l_max]
    else:
        args.checkpoints = [int(c) for c in args.checkpoints.split(",")]
    validate_checkpoints(args.checkpoints, args.l_max)
    if (min(args.rollouts_per_prompt, args.shard_size, args.batch_size) < 1
            or args.num_prompts is not None and args.num_prompts < 1
            or not math.isfinite(args.temperature) or args.temperature < 0
            or not 0 < args.top_p <= 1 or args.seed < 0):
        raise ValueError("Invalid collection size, sampling parameters or seed")
    if args.benchmark == "LiveCodeBench" and not args.dry_run_synthetic and not args.livecodebench_judge:
        raise ValueError("LiveCodeBench requires --livecodebench-judge with the official tests in a sandbox")
    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError("--gpu-memory-utilization must be in (0, 1]")
    settings = {k: v for k, v in vars(args).items()
                if k not in {"output_dir", "shard_size", "verify_gpu", "allow_legacy_gpu",
                             "attention_backend", "enforce_eager", "gpu_memory_utilization"}}
    settings["schema_version"] = 1
    settings["repo_revision"] = os.environ.get("ICML2_REPO_REVISION")
    completed = load_completed_keys(args.output_dir)
    if args.dry_run_synthetic:
        n = args.num_prompts or {"MATH-500": 500, "AIME24": 30}.get(args.benchmark, 30)
        _record_manifest(args.output_dir, {**settings, "expected_rollouts": n * args.rollouts_per_prompt})
        with TraceShardWriter(args.output_dir, args.shard_size) as writer:
            for trace in synthetic_traces(
                args.model, args.benchmark, n, args.rollouts_per_prompt,
                args.l_max, args.checkpoints, args.seed, completed,
            ):
                writer.write(trace)
        print(f"Committed {n * args.rollouts_per_prompt} synthetic rollouts to {args.output_dir}")
    else:
        # Real inference is conditioned on the repository's complete Gate 1.
        subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_math_theorems.py"],
                       cwd=ROOT, check=True)
        _verify_gpu(args.allow_legacy_gpu if args.verify_gpu else False)
        _collect_real(args, settings, completed)


if __name__ == "__main__":
    main()
