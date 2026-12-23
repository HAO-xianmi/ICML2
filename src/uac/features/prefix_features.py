"""Checkpoint features computed from saved prefix observations."""

import re

import numpy as np

from uac.data.trace_io import validate_checkpoints

FEATURE_NAMES = (
    "loop_4gram", "loop_8gram", "sliding_entropy", "entropy_slope", "top1_top2_margin",
    "has_answer_draft", "answer_stable_count", "tokens_since_answer_change", "verify_density",
    "length_ratio", "is_done",
)
_MARKERS = re.compile(
    r"\b(?:wait|alternatively|double[- ]check|let me verify|hold on|check again|actually)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"\b[\w]+(?:['’-][\w]+)*\b")


def compute_ngram_loop_rate(token_ids_or_words, n=4, window=256):
    """Fraction of trailing n-gram occurrences seen earlier in the same window."""
    if n < 1 or window < 1:
        raise ValueError("n and window must be positive")
    tokens = tuple(token_ids_or_words[-window:])
    count = len(tokens) - n + 1
    if count <= 0:
        return 0.0
    distinct = {tokens[j:j + n] for j in range(count)}
    return (count - len(distinct)) / count


def compute_verification_density(text_window):
    """Count whole-word reflection phrases per 100 words in the supplied window."""
    words = len(_WORD.findall(text_window))
    return 100 * len(_MARKERS.findall(text_window)) / words if words else 0.0


def _at(values, index):
    return values[index] if values else None


def _observed(value, default=0.0):
    return default if value is None else value


def extract_checkpoint_features(trace, checkpoints, l_max=16384):
    """Return (K, 11) checkpoint features and natural termination flags.

    Active prefixes use saved statistics or saved prefix tokens/text. Missing
    statistics default to zero. Full text can be used once its end is observed.
    """
    validate_checkpoints(checkpoints, l_max)
    known = {c: k for k, c in enumerate(trace.checkpoints)}
    features = np.zeros((len(checkpoints), len(FEATURE_NAMES)))
    lengths = np.minimum(trace.total_tokens, checkpoints)
    done = np.asarray(trace.finished_naturally & (trace.total_tokens <= np.asarray(checkpoints)))
    last_answer = None
    last_change, stable_count, previous_entropy, previous_position = 0, 0, None, 0
    for k, (checkpoint, length) in enumerate(zip(checkpoints, lengths)):
        saved_index = known.get(checkpoint)
        if saved_index is None and not done[k]:
            raise ValueError(f"Active checkpoint {checkpoint} has no saved prefix for {trace.key!r}")
        saved = _at(trace.checkpoint_features, saved_index) if saved_index is not None else None
        meta = saved if isinstance(saved, dict) else {}
        if isinstance(saved, list):
            if len(saved) != len(FEATURE_NAMES):
                raise ValueError("List checkpoint_features must use the 11 canonical feature columns")
            meta = dict(zip(FEATURE_NAMES, saved))
        text = meta.get("text_window", "")
        tokens = meta.get("token_ids_window", text.split())
        answer = _at(trace.checkpoint_answers, saved_index) if saved_index is not None else None
        loop, entropy, margin, density = (
            _at(getattr(trace, name), saved_index) if saved_index is not None else None
            for name in ("checkpoint_loop_rates", "checkpoint_entropies", "checkpoint_margins",
                         "checkpoint_verify_densities")
        )
        if trace.total_tokens <= checkpoint and not text:
            text = " ".join(trace.full_text.split()[-256:])
            if "token_ids_window" not in meta:
                tokens = text.split()
        if answer is not None:
            answer = answer.strip() or None
        if answer != last_answer:
            last_answer, last_change, stable_count = answer, length, int(answer is not None)
        elif answer is not None:
            stable_count += 1
        entropy = _observed(entropy, meta.get("sliding_entropy"))
        slope = 0.0
        if entropy is not None and previous_entropy is not None and length > previous_position:
            slope = (entropy - previous_entropy) / (length - previous_position)
        previous_entropy, previous_position = entropy, length
        features[k] = (
            _observed(loop, _observed(meta.get("loop_4gram"), compute_ngram_loop_rate(tokens))),
            _observed(meta.get("loop_8gram"), compute_ngram_loop_rate(tokens, n=8)),
            _observed(entropy), slope,
            _observed(margin, _observed(meta.get("top1_top2_margin"))),
            float(answer is not None), stable_count, length - last_change if answer is not None else 0,
            _observed(density, _observed(meta.get("verify_density"), compute_verification_density(text))),
            length / l_max, done[k],
        )
    if not np.all(np.isfinite(features)):
        raise ValueError("Prefix features must be finite")
    return features, done
