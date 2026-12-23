"""Validated rollout traces and atomically committed gzip shards."""

from dataclasses import asdict, dataclass, field
import gzip
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

ALLOWED_MODELS = (
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
)
_SHARD_NAME = re.compile(r"shard_(\d{5,})\.jsonl\.gz")
_NUMERIC_CHECKPOINT_FIELDS = (
    "checkpoint_entropies", "checkpoint_margins", "checkpoint_loop_rates",
    "checkpoint_verify_densities",
)


def validate_model(model):
    if model not in ALLOWED_MODELS:
        raise ValueError(f"Unsupported model {model!r}. Allowed native 32k+ models: {', '.join(ALLOWED_MODELS)}")


def validate_checkpoints(checkpoints, l_max=None):
    if (not isinstance(checkpoints, (list, tuple)) or not checkpoints
            or any(type(c) is not int or c <= 0 for c in checkpoints)
            or any(a >= b for a, b in zip(checkpoints, checkpoints[1:]))
            or (l_max is not None and checkpoints[-1] >= l_max)):
        raise ValueError("checkpoints must be positive increasing integers below l_max")


@dataclass
class RolloutTrace:
    prompt_id: str
    rollout_idx: int
    benchmark: str
    model: str
    difficulty_level: str | int | float | None
    prompt_text: str
    gold_answer: str
    full_text: str
    total_tokens: int
    finished_naturally: bool
    correct: int
    checkpoints: list[int]
    checkpoint_features: list[dict | list | None] | None = None
    checkpoint_answers: list[str | None] = field(default_factory=list)
    checkpoint_entropies: list[float | None] = field(default_factory=list)
    checkpoint_margins: list[float | None] = field(default_factory=list)
    checkpoint_loop_rates: list[float | None] = field(default_factory=list)
    checkpoint_verify_densities: list[float | None] = field(default_factory=list)

    def __post_init__(self):
        validate_model(self.model)
        validate_checkpoints(self.checkpoints)
        for name in ("prompt_id", "benchmark", "prompt_text", "gold_answer", "full_text"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be a string")
        if not self.prompt_id.strip() or not self.benchmark.strip() or not self.gold_answer.strip():
            raise ValueError("prompt_id, benchmark and gold_answer cannot be empty")
        for name in ("rollout_idx", "total_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if type(self.finished_naturally) is not bool:
            raise ValueError("finished_naturally must be boolean")
        if type(self.correct) is not int or self.correct not in (0, 1):
            raise ValueError("correct must be 0 or 1")
        if self.difficulty_level is not None and (
            type(self.difficulty_level) not in (str, int, float)
            or isinstance(self.difficulty_level, float) and not math.isfinite(self.difficulty_level)
        ):
            raise ValueError("difficulty_level must be a string, finite number or null")
        for name in ("checkpoint_features", "checkpoint_answers", *_NUMERIC_CHECKPOINT_FIELDS):
            values = getattr(self, name)
            if name == "checkpoint_features" and values is None:
                continue
            if not isinstance(values, list) or len(values) not in (0, len(self.checkpoints)):
                raise ValueError(f"{name} must be empty or match the checkpoint count")
            for value in values:
                if value is None:
                    continue
                if name == "checkpoint_features":
                    if not isinstance(value, (dict, list)):
                        raise ValueError("checkpoint_features entries must be dictionaries or lists")
                    json.dumps(value, allow_nan=False)
                elif name == "checkpoint_answers":
                    if not isinstance(value, str):
                        raise ValueError("checkpoint_answers entries must be strings or null")
                elif (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                      or name == "checkpoint_loop_rates" and value > 1):
                    raise ValueError(f"Invalid {name} entry")

    @property
    def key(self):
        return self.prompt_id, self.rollout_idx

    def to_dict(self):
        self.__post_init__()
        return asdict(self)

    @classmethod
    def from_dict(cls, record):
        if not isinstance(record, dict):
            raise ValueError("Trace record must be an object")
        try:
            return cls(**record)
        except TypeError as exc:
            raise ValueError(f"Invalid trace fields: {exc}") from exc


def _shard_paths(directory):
    paths = [p for p in Path(directory).glob("shard_*.jsonl.gz") if _SHARD_NAME.fullmatch(p.name)]
    return sorted(paths, key=lambda p: int(_SHARD_NAME.fullmatch(p.name)[1]))


def _read_traces(directory):
    for path in _shard_paths(directory):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    yield RolloutTrace.from_dict(json.loads(line))
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc


def load_traces(directory):
    """Read committed shards, rejecting conflicting copies of a rollout key."""
    traces = {}
    for trace in _read_traces(directory):
        if traces.setdefault(trace.key, trace) != trace:
            raise ValueError(f"Conflicting traces for {trace.key!r} in {directory}")
    return list(traces.values())


def load_completed_keys(directory):
    """Read committed rollout identities without retaining trace contents."""
    return {trace.key for trace in _read_traces(directory)}


class TraceShardWriter:
    def __init__(self, output_dir, shard_size=50):
        if type(shard_size) is not int or shard_size < 1:
            raise ValueError("shard_size must be a positive integer")
        self.directory = Path(output_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        existing = _shard_paths(self.directory)
        self._index = int(_SHARD_NAME.fullmatch(existing[-1].name)[1]) + 1 if existing else 0
        self._keys = load_completed_keys(self.directory)
        self._buffer = []
        self._closed = False

    def write(self, trace):
        if self._closed:
            raise ValueError("Cannot write to a closed shard writer")
        if not isinstance(trace, RolloutTrace):
            raise ValueError("Expected a RolloutTrace")
        if trace.key in self._keys:
            return
        self._buffer.append(json.dumps(trace.to_dict(), ensure_ascii=False, allow_nan=False) + "\n")
        self._keys.add(trace.key)
        if len(self._buffer) >= self.shard_size:
            self.flush()

    def flush(self):
        if not self._buffer:
            return
        # A writer reserves an index before replacing its destination. An index
        # claimed by a crashed writer is skipped on resume.
        while True:
            path = self.directory / f"shard_{self._index:05d}.jsonl.gz"
            self._index += 1
            claim = path.with_suffix(".claim")
            try:
                with claim.open("xb"):
                    pass
            except FileExistsError:
                continue
            if not path.exists():
                break
            claim.unlink()
        temp = None
        try:
            with NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False) as raw:
                temp = Path(raw.name)
                with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as shard:
                    shard.write("".join(self._buffer).encode("utf-8"))
                raw.flush()
                os.fsync(raw.fileno())
            os.replace(temp, path)
            self._buffer.clear()
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
            claim.unlink(missing_ok=True)

    def close(self):
        if not self._closed:
            self.flush()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
