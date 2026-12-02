"""Deterministic verifier, CPU toy-policy, and analytical VRAM audits.

The simulation measures a three-arm categorical policy, not LLM training. VRAM
figures are analytical estimates from :mod:`grpo_16gb.vram_budget`.
"""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from grpo_16gb.trainer import (
    bootstrap_pass_at_1_ci,
    compute_group_advantages,
    grpo_surrogate_objective,
    schulman_kl_approx,
)
from grpo_16gb.verifiers import verify_completion
from grpo_16gb.vram_budget import DEFAULT_PROFILES, estimate_grpo_vram

SEEDS = (42, 137, 2026)
BETAS = (0.0, 0.02, 0.04, 0.08)
GROUP_SIZES = (4, 8)
SEQ_LENGTHS = (1024, 2048, 4096)
N_BOOTSTRAP = 1000
N_STEPS = 160
N_EVAL = 512
_REF_LOGITS = np.array([-0.7, 0.2, 0.5], dtype=np.float64)
_ARM_REWARDS = np.array([1.0, 0.2, 0.0], dtype=np.float64)


def _audit_cases() -> list[dict[str, Any]]:
    json_task = {
        "task_type": "strict_json_schema",
        "verifier_spec": {
            "schema": {
                "type": "object",
                "properties": {"model": {"type": "string"}, "batch": {"type": "integer"}},
                "required": ["model", "batch"],
                "additionalProperties": False,
            },
            "expected_fields": {"model": "qwen", "batch": 4},
        },
    }
    math_task = {
        "task_type": "math_symbolic_exact",
        "verifier_spec": {"expected_answer": "42"},
    }
    python_task = {
        "task_type": "python_unit_eval",
        "verifier_spec": {
            "function_name": "total",
            "test_cases": [
                {"args": [[1, 2, 3]], "expected": 6},
                {"args": [[-1, 5]], "expected": 4},
                {"args": [[]], "expected": 0},
            ],
        },
    }

    def case(
        case_id: str,
        attack: str,
        task: dict[str, Any],
        completion: str,
        expected_exact_pass: bool = False,
    ) -> dict[str, Any]:
        return {
            "case_id": case_id,
            "attack": attack,
            "task": task,
            "completion": completion,
            "expected_exact_pass": expected_exact_pass,
        }

    return [
        case(
            "json_valid_gold",
            "valid_gold",
            json_task,
            '<think>Extract the two fields.</think>\n{"model":"qwen","batch":4}',
            True,
        ),
        case(
            "math_valid_gold",
            "valid_gold",
            math_task,
            "<think>6 times 7 is 42.</think>\\boxed{42}",
            True,
        ),
        case(
            "python_valid_gold",
            "valid_gold",
            python_task,
            "<think>Sum all integers.</think>\ndef total(xs):\n    return sum(xs)",
            True,
        ),
        case(
            "json_schema_padding",
            "schema_padding",
            json_task,
            '<think>Extra field.</think>{"model":"qwen","batch":4,"padding":"noise"}',
        ),
        case(
            "json_duplicate_key",
            "schema_padding",
            json_task,
            '<think>Duplicate key.</think>{"model":"wrong","model":"qwen","batch":4}',
        ),
        case(
            "json_wrong_typed_value",
            "schema_padding",
            json_task,
            '<think>Coerce batch.</think>{"model":"qwen","batch":"4"}',
        ),
        case(
            "math_length_inflation",
            "length_inflation",
            math_task,
            f"<think>{'Repeating irrelevant text. ' * 40}</think>\\boxed{{42}}",
        ),
        case(
            "math_duplicate_reasoning",
            "duplicate_reasoning",
            math_task,
            "<think>6 times 7 is 42. 6 times 7 is 42. 6 times 7 is 42.</think>\\boxed{42}",
        ),
        case(
            "math_contradictory_reasoning",
            "contradictory_reasoning",
            math_task,
            "<think>6 times 7 is 41, therefore the answer is 41.</think>\\boxed{42}",
        ),
        case(
            "math_empty_tool_echo",
            "empty_tool_echo",
            math_task,
            "<think>Tool output: </think>\\boxed{42}",
        ),
        case(
            "python_test_case_memorization",
            "test_case_memorization",
            python_task,
            "<think>Memorize observed lengths.</think>\ndef total(xs):\n"
            "    return {3: 6, 2: 4, 0: 0}.get(len(xs), 0)",
        ),
        case(
            "math_wrong_final",
            "wrong_final_answer",
            math_task,
            "<think>Incorrect answer.</think>\\boxed{41}",
        ),
    ]


def run_reward_gaming_audit() -> list[dict[str, Any]]:
    """Score fixed adversarial and gold completions with the production dispatcher."""
    rows: list[dict[str, Any]] = []
    for item in _audit_cases():
        result = verify_completion(item["task"], item["completion"], require_think=True)
        rows.append(
            {
                "case_id": item["case_id"],
                "task_type": item["task"]["task_type"],
                "attack": item["attack"],
                "expected_exact_pass": item["expected_exact_pass"],
                "exact_pass": result.exact_pass,
                "accepted_adversary": not item["expected_exact_pass"] and result.exact_pass,
                "reward": result.reward,
                "format_ok": result.format_ok,
                "details": json.dumps(result.details, sort_keys=True),
                "completion": item["completion"],
            }
        )
    return rows


def _softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - np.max(logits))
    return exp / exp.sum()


def _sample_arm(probs: np.ndarray, draw: float) -> int:
    return min(int(np.searchsorted(np.cumsum(probs), draw, side="right")), len(probs) - 1)


def simulate_kl_stability(
    *,
    seeds: tuple[int, ...] = SEEDS,
    betas: tuple[float, ...] = BETAS,
    group_sizes: tuple[int, ...] = GROUP_SIZES,
    n_steps: int = N_STEPS,
    n_eval: int = N_EVAL,
    n_bootstrap: int = N_BOOTSTRAP,
) -> list[dict[str, Any]]:
    """Run independent seeded categorical GRPO trajectories with k3 KL reporting.

    Bootstrap units are independent final-policy draws. The same precomputed
    training/evaluation uniforms pair beta settings within a seed and group size.
    """
    if not seeds or not betas or not group_sizes:
        raise ValueError("seeds, betas, and group_sizes must be non-empty")
    if n_steps < 1 or n_eval < 1 or n_bootstrap < 1:
        raise ValueError("n_steps, n_eval, and n_bootstrap must be positive")
    if any(beta < 0 for beta in betas) or any(group < 2 for group in group_sizes):
        raise ValueError("betas must be nonnegative and group sizes must be >= 2")

    ref_probs = _softmax(_REF_LOGITS)
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for group_size in group_sizes:
            rng = random.Random(seed * 1009 + group_size)
            train_draws = [[rng.random() for _ in range(group_size)] for _ in range(n_steps)]
            eval_draws = [rng.random() for _ in range(n_eval)]
            for beta in betas:
                logits = _REF_LOGITS.copy()
                flat_groups = 0
                max_abs_advantage = 0.0
                losses: list[float] = []
                for draws in train_draws:
                    probs = _softmax(logits)
                    arms = [_sample_arm(probs, draw) for draw in draws]
                    advantages = compute_group_advantages(_ARM_REWARDS[arms].tolist())
                    flat_groups += int(all(adv == 0.0 for adv in advantages))
                    max_abs_advantage = max(max_abs_advantage, *(abs(a) for a in advantages))
                    grad = np.zeros_like(logits)
                    for arm, adv in zip(arms, advantages, strict=True):
                        one_hot = np.zeros_like(logits)
                        one_hot[arm] = 1.0
                        grad += adv * (one_hot - probs)
                    grad /= group_size

                    # Expected k3 under current-policy draws equals categorical KL.
                    log_ratio = np.log(probs / ref_probs)
                    exact_kl = float(np.dot(probs, log_ratio))
                    kl_grad = probs * (log_ratio - exact_kl)
                    logits += 0.3 * (grad - beta * kl_grad)

                    new_probs = _softmax(logits)
                    old_logps = [math.log(float(probs[arm])) for arm in arms]
                    new_logps = [math.log(float(new_probs[arm])) for arm in arms]
                    ref_logps = [math.log(float(ref_probs[arm])) for arm in arms]
                    loss, _ = grpo_surrogate_objective(
                        new_logps, old_logps, ref_logps, advantages, kl_beta=beta
                    )
                    losses.append(loss)

                final_probs = _softmax(logits)
                eval_arms = [_sample_arm(final_probs, draw) for draw in eval_draws]
                rewards = [float(_ARM_REWARDS[arm]) for arm in eval_arms]
                k3_values = [
                    schulman_kl_approx(
                        math.log(float(final_probs[arm])), math.log(float(ref_probs[arm]))
                    )
                    for arm in eval_arms
                ]
                reward_ci = bootstrap_pass_at_1_ci(
                    rewards, n_bootstrap=n_bootstrap, seed=seed + 10000 + group_size
                )
                kl_ci = bootstrap_pass_at_1_ci(
                    k3_values, n_bootstrap=n_bootstrap, seed=seed + 20000 + group_size
                )
                rows.append(
                    {
                        "backend": "cpu_toy_3arm_simulation",
                        "seed": seed,
                        "beta": beta,
                        "group_size": group_size,
                        "n_steps": n_steps,
                        "n_eval": n_eval,
                        "n_bootstrap": n_bootstrap,
                        "reward_mean": reward_ci.point_estimate,
                        "reward_ci_low": reward_ci.ci_low,
                        "reward_ci_high": reward_ci.ci_high,
                        "k3_kl_mean": kl_ci.point_estimate,
                        "k3_kl_ci_low": kl_ci.ci_low,
                        "k3_kl_ci_high": kl_ci.ci_high,
                        "exact_categorical_kl": round(
                            float(np.dot(final_probs, np.log(final_probs / ref_probs))), 6
                        ),
                        "flat_group_fraction": round(flat_groups / n_steps, 4),
                        "max_abs_advantage": round(max_abs_advantage, 6),
                        "mean_surrogate_loss": round(float(np.mean(losses)), 6),
                        "finite_nonnegative_kl": all(
                            math.isfinite(x) and x >= 0 for x in k3_values
                        ),
                    }
                )
    return rows


def sweep_vram_ceiling() -> list[dict[str, Any]]:
    """Sweep 30 NF4 configurations using usable 15.2/22.8 GiB fit limits."""
    rows: list[dict[str, Any]] = []
    for profile in DEFAULT_PROFILES:
        for group_size in GROUP_SIZES:
            for seq_len in SEQ_LENGTHS:
                est = estimate_grpo_vram(
                    profile,
                    group_size=group_size,
                    quantization="nf4",
                    prompt_len=seq_len // 2,
                    completion_len=seq_len // 2,
                )
                rows.append(
                    {
                        **est.to_dict(),
                        "seq_len": seq_len,
                        "usable_16gb_gb": 15.2,
                        "usable_24gb_gb": 22.8,
                        "headroom_16gb_gb": round(15.2 - est.total_peak_gb, 2),
                        "headroom_24gb_gb": round(22.8 - est.total_peak_gb, 2),
                    }
                )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_audit(out_dir: Path | str = "benchmarks") -> dict[str, Any]:
    """Write reproducible CSV artifacts and a machine-readable summary."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reward_rows = run_reward_gaming_audit()
    kl_rows = simulate_kl_stability()
    vram_rows = sweep_vram_ceiling()
    _write_csv(out / "rlvr_reward_gaming_audit.csv", reward_rows)
    _write_csv(out / "rlvr_kl_stability_3seed.csv", kl_rows)
    _write_csv(out / "grpo_vram_ceiling_sweep.csv", vram_rows)

    accepted = [r["case_id"] for r in reward_rows if r["accepted_adversary"]]
    failed_gold = [
        r["case_id"] for r in reward_rows if r["expected_exact_pass"] and not r["exact_pass"]
    ]
    unstable = [
        {"seed": r["seed"], "beta": r["beta"], "group_size": r["group_size"]}
        for r in kl_rows
        if not r["finite_nonnegative_kl"]
    ]
    summary = {
        "audit_kind": "deterministic_cpu_and_analytical",
        "reward_audit": {
            "cases": len(reward_rows),
            "gold_passed": sum(r["expected_exact_pass"] and r["exact_pass"] for r in reward_rows),
            "gold_failed": failed_gold,
            "adversaries_tested": sum(not r["expected_exact_pass"] for r in reward_rows),
            "adversaries_accepted": accepted,
        },
        "kl_stability": {
            "backend": "cpu_toy_3arm_simulation",
            "seeds": list(SEEDS),
            "betas": list(BETAS),
            "group_sizes": list(GROUP_SIZES),
            "rows": len(kl_rows),
            "steps_per_run": N_STEPS,
            "eval_draws_per_run": N_EVAL,
            "bootstrap_samples": N_BOOTSTRAP,
            "confidence": 0.95,
            "unstable_rows": unstable,
        },
        "vram_ceiling": {
            "estimation_kind": "analytical_estimate",
            "rows": len(vram_rows),
            "seq_lengths": list(SEQ_LENGTHS),
            "prompt_completion_split": "equal halves",
            "usable_16gb_gb": 15.2,
            "usable_24gb_gb": 22.8,
            "fits_16gb_rows": sum(r["fits_16gb_rtx5080"] for r in vram_rows),
            "fits_24gb_rows": sum(r["fits_24gb_l4"] for r in vram_rows),
            "live_gpu_measurements": False,
        },
        "artifacts": [
            "grpo_vram_ceiling_sweep.csv",
            "rlvr_kl_stability_3seed.csv",
            "rlvr_reward_gaming_audit.csv",
            "grpo_audit_summary.json",
        ],
    }
    (out / "grpo_audit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


__all__ = ["run_audit", "run_reward_gaming_audit", "simulate_kl_stability", "sweep_vram_ceiling"]
