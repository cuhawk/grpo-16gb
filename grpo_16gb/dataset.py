"""Deterministic verifiable train/held-out dataset generator with strict zero-leakage checks.

Generates ``200`` training tasks and ``60`` held-out evaluation tasks (``260`` total)
across three Core AI verifiable families:
1. ``math_symbolic_exact`` — Multi-step arithmetic, exact rational fractions, linear
   equations, and symbolic algebraic simplification.
2. ``strict_json_schema``  — Structured inference-telemetry, model-config, and experiment
   metric extraction into Draft 2020-12 JSON schemas.
3. ``python_unit_eval``    — Concise algorithmic Python functions verified by hidden
   unit test cases in isolated subprocesses.

Split isolation:
* Train and eval pools use disjoint parameter spaces and non-overlapping instance
  fingerprints (SHA-256 over canonical prompt + verifier spec).
* ``verify_zero_leakage(train, eval)`` enforces zero ID overlap, zero prompt overlap,
  and zero exact fingerprint overlap between train and held-out splits.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class VerifiableTask:
    task_id: str
    split: str  # "train" | "eval"
    task_type: str  # "math_symbolic_exact" | "strict_json_schema" | "python_unit_eval"
    prompt: str
    verifier_spec: dict[str, Any]
    reference_completion: str
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fingerprint(task_type: str, prompt: str) -> str:
    canonical = json.dumps(
        {"task_type": task_type, "prompt": " ".join(prompt.split())}, sort_keys=True
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- 1. Math & symbolic tasks


def _make_math_tasks(
    count: int, split: str, rng: random.Random, offset: int
) -> list[VerifiableTask]:
    tasks: list[VerifiableTask] = []
    seen_prompts: set[str] = set()
    idx = 0
    while len(tasks) < count:
        kind = (idx + offset) % 4
        idx += 1

        if kind == 0:
            # Multi-step integer arithmetic with distinct split ranges to guarantee zero overlap
            a = rng.randint(12, 65) if split == "train" else rng.randint(66, 120)
            b = rng.randint(7, 35) if split == "train" else rng.randint(36, 70)
            c = rng.randint(5, 90)
            d = rng.randint(2, 12)
            ans = a * b - c + d * d
            prompt = (
                f"Compute the exact integer value of ({a} * {b}) - {c} + {d}^2. "
                "Show your reasoning inside <think>...</think> and put the final result inside \\boxed{...}."
            )
            expected = str(ans)
            ref = f"<think>{a}*{b}={a * b}; {a * b}-{c}={a * b - c}; {d}^2={d * d}; sum={ans}.</think>\n\\boxed{{{expected}}}"
        elif kind == 1:
            # Exact rational sum/difference
            n1 = rng.randint(1, 15) if split == "train" else rng.randint(16, 30)
            d1 = rng.choice([3, 4, 5, 6, 8, 9, 10])
            n2 = rng.randint(1, 14)
            d2 = rng.choice([2, 4, 5, 6, 7, 12])
            val = Fraction(n1, d1) + Fraction(n2, d2)
            prompt = (
                f"Compute the exact simplified fraction for {n1}/{d1} + {n2}/{d2}. "
                "Reason inside <think>...</think> and return the answer inside \\boxed{...}."
            )
            expected = (
                f"{val.numerator}/{val.denominator}" if val.denominator != 1 else str(val.numerator)
            )
            ref = f"<think>Common denominator gives {val.numerator}/{val.denominator}.</think>\n\\boxed{{{expected}}}"
        elif kind == 2:
            # Linear equation a*x + b = c -> exact rational x
            a = rng.randint(2, 14) if split == "train" else rng.randint(15, 29)
            x_true = rng.randint(-18, 25)
            if x_true == 0:
                x_true = 7
            b = rng.randint(-40, 40)
            rhs = a * x_true + b
            prompt = (
                f"Solve for x: {a}x + ({b}) = {rhs}. "
                "Show your work inside <think>...</think> and place only the value of x in \\boxed{...}."
            )
            expected = str(x_true)
            ref = f"<think>{a}x = {rhs - b}, so x = {x_true}.</think>\n\\boxed{{{expected}}}"
        else:
            # Symbolic algebraic simplification: p*(q*x + r) + s*x + t
            p = rng.randint(2, 7) if split == "train" else rng.randint(8, 13)
            q = rng.randint(2, 6)
            r = rng.randint(1, 9)
            s = rng.randint(1, 9)
            t = rng.randint(1, 15)
            coeff_x = p * q + s
            const_term = p * r + t
            prompt = (
                f"Expand and simplify the algebraic expression {p}*({q}*x + {r}) + {s}*x + {t} "
                "in terms of x. Use <think>...</think> and give the simplified expression inside \\boxed{...}."
            )
            expected = f"{coeff_x}*x + {const_term}"
            ref = (
                f"<think>{p}*{q}*x + {p}*{r} + {s}*x + {t} = {coeff_x}*x + {const_term}.</think>\n"
                f"\\boxed{{{expected}}}"
            )

        if prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)
        tid = f"{split}_math_{len(tasks):03d}"
        tasks.append(
            VerifiableTask(
                task_id=tid,
                split=split,
                task_type="math_symbolic_exact",
                prompt=prompt,
                verifier_spec={"expected_answer": expected},
                reference_completion=ref,
                fingerprint=_fingerprint("math_symbolic_exact", prompt),
            )
        )
    return tasks


# --------------------------------------------------------------------------- 2. Strict JSON schema tasks


_TRAIN_MODELS = [
    "qwen2.5-1.5b",
    "qwen2.5-3b",
    "llama3.2-3b",
    "gemma2-2b",
    "phi3-mini",
    "mistral-7b",
]
_EVAL_MODELS = ["qwen2.5-7b", "qwen3-4b", "llama3.1-8b", "smollm2-1.7b", "deepseek-r1-7b"]
_TRAIN_ENGINES = ["vllm", "sglang", "llama.cpp"]
_EVAL_ENGINES = ["trt-llm", "tgi", "mlx-lm"]
_TRAIN_GPUS = ["RTX-5080-16GB", "L4-24GB", "A100-40GB", "H100-80GB"]
_EVAL_GPUS = ["RTX-4090-24GB", "G4-96GB", "A10G-24GB"]


def _make_json_tasks(count: int, split: str, rng: random.Random) -> list[VerifiableTask]:
    tasks: list[VerifiableTask] = []
    seen_prompts: set[str] = set()
    models = _TRAIN_MODELS if split == "train" else _EVAL_MODELS
    engines = _TRAIN_ENGINES if split == "train" else _EVAL_ENGINES
    gpus = _TRAIN_GPUS if split == "train" else _EVAL_GPUS

    schema_telemetry: dict[str, Any] = {
        "type": "object",
        "properties": {
            "model": {"type": "string"},
            "engine": {"type": "string"},
            "batch_size": {"type": "integer", "minimum": 1},
            "ttft_ms": {"type": "number", "minimum": 0},
            "kv_cache_enabled": {"type": "boolean"},
        },
        "required": ["model", "engine", "batch_size", "ttft_ms", "kv_cache_enabled"],
        "additionalProperties": False,
    }
    schema_train_run: dict[str, Any] = {
        "type": "object",
        "properties": {
            "gpu": {"type": "string"},
            "quantization": {"type": "string", "enum": ["nf4", "bf16", "fp16"]},
            "lora_rank": {"type": "integer", "minimum": 4},
            "group_size": {"type": "integer", "minimum": 2},
            "peak_vram_gb": {"type": "number", "minimum": 0},
        },
        "required": ["gpu", "quantization", "lora_rank", "group_size", "peak_vram_gb"],
        "additionalProperties": False,
    }

    idx = 0
    while len(tasks) < count:
        idx += 1
        if idx % 2 == 0:
            model = rng.choice(models)
            engine = rng.choice(engines)
            bsz = rng.choice([1, 2, 4, 8, 16, 32])
            ttft = round(rng.uniform(12.5, 420.0), 1)
            kv = rng.choice([True, False])
            kv_phrase = "enabled" if kv else "disabled"
            expected = {
                "model": model,
                "engine": engine,
                "batch_size": bsz,
                "ttft_ms": ttft,
                "kv_cache_enabled": kv,
            }
            prompt = (
                f"Extract the serving benchmark record from this log line into strict JSON matching "
                f"schema {json.dumps(schema_telemetry, separators=(',', ':'))}.\n"
                f"Log: Run #{idx}: served {model} on {engine} with batch size {bsz}, "
                f"prefix KV caching {kv_phrase}, measuring p50 TTFT of {ttft} ms.\n"
                "Wrap brief reasoning in <think>...</think> followed ONLY by raw JSON (no markdown fences)."
            )
            schema = schema_telemetry
        else:
            gpu = rng.choice(gpus)
            quant = rng.choice(["nf4", "bf16", "fp16"])
            rank = rng.choice([8, 16, 32, 64])
            group_size = rng.choice([4, 8, 12])
            peak = round(rng.uniform(4.2, 15.6), 2)
            expected = {
                "gpu": gpu,
                "quantization": quant,
                "lora_rank": rank,
                "group_size": group_size,
                "peak_vram_gb": peak,
            }
            prompt = (
                f"Extract the GRPO training run specification into strict JSON matching "
                f"schema {json.dumps(schema_train_run, separators=(',', ':'))}.\n"
                f"Note: Experiment #{idx} ran on {gpu} using {quant} weights, LoRA rank r={rank}, "
                f"GRPO group size G={group_size}, peaking at {peak} GB VRAM.\n"
                "Wrap brief reasoning in <think>...</think> followed ONLY by raw JSON (no markdown fences)."
            )
            schema = schema_train_run

        if prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)
        tid = f"{split}_json_{len(tasks):03d}"
        ref = f"<think>Extract exact fields matching the schema.</think>\n{json.dumps(expected, separators=(',', ':'))}"
        tasks.append(
            VerifiableTask(
                task_id=tid,
                split=split,
                task_type="strict_json_schema",
                prompt=prompt,
                verifier_spec={"schema": schema, "expected_fields": expected},
                reference_completion=ref,
                fingerprint=_fingerprint("strict_json_schema", prompt),
            )
        )
    return tasks


# --------------------------------------------------------------------------- 3. Python unit-eval tasks


def _make_python_tasks(count: int, split: str, rng: random.Random) -> list[VerifiableTask]:
    """Generate parameterized pure-Python algorithmic tasks with disjoint split parameters."""
    tasks: list[VerifiableTask] = []
    seen_prompts: set[str] = set()
    idx = 0

    while len(tasks) < count:
        template = idx % 5
        idx += 1

        if template == 0:
            # Threshold filter + affine transform: [a*x + b for x in nums if x >= t]
            a = rng.randint(2, 6) if split == "train" else rng.randint(7, 11)
            b = rng.randint(-9, 9)
            thresh = rng.randint(-5, 10) if split == "train" else rng.randint(11, 25)
            fn_name = f"scale_above_{idx}"
            cases = []
            for _ in range(4):
                arr = [rng.randint(-10, 35) for _ in range(rng.randint(3, 8))]
                exp = [a * x + b for x in arr if x >= thresh]
                cases.append({"args": [arr], "expected": exp})
            cases.append({"args": [[]], "expected": []})
            prompt = (
                f"Write a pure Python function `{fn_name}(nums: list[int]) -> list[int]` that keeps "
                f"integers >= {thresh} in their original order and maps each kept value x to {a}*x + ({b}). "
                "Reason inside <think>...</think> then output only the Python function."
            )
            code = (
                f"def {fn_name}(nums):\n    return [{a} * x + ({b}) for x in nums if x >= {thresh}]"
            )

        elif template == 1:
            # Sliding window sum of exact width k
            k = rng.randint(2, 4) if split == "train" else rng.randint(5, 7)
            fn_name = f"window_sums_{idx}"
            cases = []
            for _ in range(4):
                arr = [rng.randint(-8, 15) for _ in range(rng.randint(k, k + 5))]
                exp = [sum(arr[i : i + k]) for i in range(len(arr) - k + 1)]
                cases.append({"args": [arr], "expected": exp})
            cases.append({"args": [[1] * (k - 1)], "expected": []})
            prompt = (
                f"Write a pure Python function `{fn_name}(nums: list[int]) -> list[int]` returning "
                f"the list of contiguous sliding-window sums of length {k} (or [] if len(nums) < {k}). "
                "Reason inside <think>...</think> then output only the Python function."
            )
            code = (
                f"def {fn_name}(nums):\n"
                f"    if len(nums) < {k}:\n"
                f"        return []\n"
                f"    return [sum(nums[i:i + {k}]) for i in range(len(nums) - {k} + 1)]"
            )

        elif template == 2:
            # Modular bucket count: count elements where x % m == r
            m = rng.randint(3, 7) if split == "train" else rng.randint(8, 13)
            rem = rng.randint(0, m - 1)
            fn_name = f"count_mod_{idx}"
            cases = []
            for _ in range(4):
                arr = [rng.randint(0, 80) for _ in range(rng.randint(4, 10))]
                exp = sum(1 for x in arr if x % m == rem)
                cases.append({"args": [arr], "expected": exp})
            cases.append({"args": [[]], "expected": 0})
            prompt = (
                f"Write a pure Python function `{fn_name}(nums: list[int]) -> int` that returns "
                f"the count of elements x in `nums` satisfying `x % {m} == {rem}`. "
                "Reason inside <think>...</think> then output only the Python function."
            )
            code = f"def {fn_name}(nums):\n    return sum(1 for x in nums if x % {m} == {rem})"

        elif template == 3:
            # Prefix-trimmed top-k sum (sum of top-k largest numbers)
            k = rng.randint(1, 3) if split == "train" else rng.randint(4, 6)
            fn_name = f"sum_top_{idx}"
            cases = []
            for _ in range(4):
                arr = [rng.randint(-20, 40) for _ in range(rng.randint(k, k + 6))]
                exp = sum(sorted(arr, reverse=True)[:k])
                cases.append({"args": [arr], "expected": exp})
            cases.append({"args": [[5]], "expected": 5})
            prompt = (
                f"Write a pure Python function `{fn_name}(nums: list[int]) -> int` returning "
                f"the sum of the {k} largest elements in `nums` (or all elements if len(nums) < {k}). "
                "Reason inside <think>...</think> then output only the Python function."
            )
            code = f"def {fn_name}(nums):\n    return sum(sorted(nums, reverse=True)[:{k}])"

        else:
            # Clamped dot product / clipped range
            lo = rng.randint(-15, -2) if split == "train" else rng.randint(-30, -16)
            hi = rng.randint(5, 20) if split == "train" else rng.randint(21, 45)
            fn_name = f"clamp_vals_{idx}"
            cases = []
            for _ in range(4):
                arr = [rng.randint(-40, 60) for _ in range(rng.randint(3, 8))]
                exp = [max(lo, min(hi, x)) for x in arr]
                cases.append({"args": [arr], "expected": exp})
            cases.append({"args": [[]], "expected": []})
            prompt = (
                f"Write a pure Python function `{fn_name}(nums: list[int]) -> list[int]` that clamps "
                f"each integer in `nums` into the inclusive range [{lo}, {hi}]. "
                "Reason inside <think>...</think> then output only the Python function."
            )
            code = f"def {fn_name}(nums):\n    return [max({lo}, min({hi}, x)) for x in nums]"

        if prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)
        tid = f"{split}_py_{len(tasks):03d}"
        ref = f"<think>Implement `{fn_name}` directly using pure Python.</think>\n```python\n{code}\n```"
        tasks.append(
            VerifiableTask(
                task_id=tid,
                split=split,
                task_type="python_unit_eval",
                prompt=prompt,
                verifier_spec={"function_name": fn_name, "test_cases": cases, "timeout_s": 2.5},
                reference_completion=ref,
                fingerprint=_fingerprint("python_unit_eval", prompt),
            )
        )
    return tasks


def verify_zero_leakage(train: list[VerifiableTask], eval_tasks: list[VerifiableTask]) -> None:
    """Assert strict zero-leakage between train and held-out evaluation splits."""
    train_ids = {t.task_id for t in train}
    eval_ids = {t.task_id for t in eval_tasks}
    if train_ids & eval_ids:
        raise AssertionError(f"task_id leakage detected: {sorted(train_ids & eval_ids)[:5]}")

    train_prompts = {" ".join(t.prompt.split()) for t in train}
    eval_prompts = {" ".join(t.prompt.split()) for t in eval_tasks}
    if train_prompts & eval_prompts:
        raise AssertionError("exact prompt leakage detected between train and eval splits")

    train_fps = {t.fingerprint for t in train}
    eval_fps = {t.fingerprint for t in eval_tasks}
    if train_fps & eval_fps:
        raise AssertionError(f"fingerprint leakage detected: {sorted(train_fps & eval_fps)[:5]}")


def generate_splits(
    *,
    train_size: int = 200,
    eval_size: int = 60,
    seed: int = 42,
) -> tuple[list[VerifiableTask], list[VerifiableTask]]:
    """Build deterministic, zero-leakage train and held-out eval task splits.

    Default sizes: ``200`` train (70 math + 65 JSON + 65 Python) and
    ``60`` held-out eval (20 math + 20 JSON + 20 Python).
    """
    if train_size < 3 or eval_size < 3:
        raise ValueError("train_size and eval_size must each be >= 3")

    rng_train = random.Random(seed)
    rng_eval = random.Random(seed + 10_007)

    def _partition(total: int) -> tuple[int, int, int]:
        base = total // 3
        rem = total % 3
        return base + (1 if rem > 0 else 0), base + (1 if rem > 1 else 0), base

    # Default 200 -> (67, 67, 66) or exact (70, 65, 65) when train_size == 200
    if train_size == 200:
        tr_math, tr_json, tr_py = 70, 65, 65
    else:
        tr_math, tr_json, tr_py = _partition(train_size)
    ev_math, ev_json, ev_py = _partition(eval_size)

    train = (
        _make_math_tasks(tr_math, "train", rng_train, offset=0)
        + _make_json_tasks(tr_json, "train", rng_train)
        + _make_python_tasks(tr_py, "train", rng_train)
    )
    eval_tasks = (
        _make_math_tasks(ev_math, "eval", rng_eval, offset=1)
        + _make_json_tasks(ev_json, "eval", rng_eval)
        + _make_python_tasks(ev_py, "eval", rng_eval)
    )

    rng_train.shuffle(train)
    rng_eval.shuffle(eval_tasks)
    verify_zero_leakage(train, eval_tasks)
    return train, eval_tasks


def save_splits(
    out_dir: Path,
    *,
    train_size: int = 200,
    eval_size: int = 60,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Generate and persist ``train.jsonl`` and ``eval.jsonl`` under ``out_dir``."""
    train, eval_tasks = generate_splits(train_size=train_size, eval_size=eval_size, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"
    train_path.write_text(
        "\n".join(json.dumps(t.to_dict()) for t in train) + "\n", encoding="utf-8"
    )
    eval_path.write_text(
        "\n".join(json.dumps(t.to_dict()) for t in eval_tasks) + "\n", encoding="utf-8"
    )
    return train_path, eval_path


def load_jsonl_tasks(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


__all__ = [
    "VerifiableTask",
    "generate_splits",
    "load_jsonl_tasks",
    "save_splits",
    "verify_zero_leakage",
]
