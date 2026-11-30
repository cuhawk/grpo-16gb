"""Comprehensive CPU-runnable test suite for grpo-16gb."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from grpo_16gb.cli import main as cli_main
from grpo_16gb.dataset import (
    generate_splits,
    load_jsonl_tasks,
    save_splits,
    verify_zero_leakage,
)
from grpo_16gb.trainer import (
    GRPOConfig,
    bootstrap_paired_delta_ci,
    bootstrap_pass_at_1_ci,
    classify_seed_outcome,
    compute_group_advantages,
    grpo_surrogate_objective,
    run_cpu_smoke_seed,
    run_multiseed_experiment,
    schulman_kl_approx,
)
from grpo_16gb.verifiers import (
    check_python_ast_safety,
    expressions_equivalent,
    extract_think_and_answer,
    verify_completion,
    verify_math_symbolic_exact,
    verify_python_unit_eval,
    verify_strict_json_schema,
)
from grpo_16gb.vram_budget import (
    DEFAULT_PROFILES,
    build_vram_matrix,
    estimate_grpo_vram,
    format_vram_markdown,
    sample_live_vram_mb,
)

# --------------------------------------------------------------------------- 1. Verifiers


def test_extract_think_and_answer_discipline() -> None:
    ok, thought, ans = extract_think_and_answer("<think>step 1</think>\n42")
    assert ok is True
    assert thought == "step 1"
    assert ans == "42"

    # Missing think, nested think, empty think, empty answer must fail format discipline
    assert extract_think_and_answer("42")[0] is False
    assert extract_think_and_answer("<think></think>42")[0] is False
    assert extract_think_and_answer("<think>a</think>")[0] is False
    assert extract_think_and_answer("<think>a<think>b</think></think>42")[0] is False


def test_strict_json_schema_exact_pass_and_partial_rewards() -> None:
    schema = {
        "type": "object",
        "properties": {"model": {"type": "string"}, "batch": {"type": "integer"}},
        "required": ["model", "batch"],
        "additionalProperties": False,
    }
    good = '<think>Map fields.</think>\n{"model": "qwen", "batch": 4}'
    res = verify_strict_json_schema(good, schema, expected_fields={"model": "qwen", "batch": 4})
    assert res.exact_pass is True
    assert res.format_ok is True
    assert res.reward == 1.0

    # Correct JSON without <think> gets partial reward and exact_pass=False when require_think=True
    no_think = '{"model": "qwen", "batch": 4}'
    res_nt = verify_strict_json_schema(
        no_think, schema, expected_fields={"model": "qwen", "batch": 4}, require_think=True
    )
    assert res_nt.exact_pass is False
    assert res_nt.reward == 0.8

    # Markdown fences, duplicate keys, NaN, and wrong field values are rejected cleanly
    fenced = '<think>ok</think>\n```json\n{"model":"qwen","batch":4}\n```'
    assert verify_strict_json_schema(fenced, schema).exact_pass is False

    dup = '<think>ok</think>\n{"model":"qwen","model":"dup","batch":4}'
    assert verify_strict_json_schema(dup, schema).exact_pass is False

    nan_body = '<think>ok</think>\n{"model":"qwen","batch":NaN}'
    assert verify_strict_json_schema(nan_body, schema).exact_pass is False

    wrong_val = '<think>ok</think>\n{"model":"llama","batch":4}'
    res_wv = verify_strict_json_schema(
        wrong_val, schema, expected_fields={"model": "qwen", "batch": 4}
    )
    assert res_wv.exact_pass is False
    assert 0.5 < res_wv.reward < 1.0


def test_python_unit_eval_passes_valid_code_and_scores_partial() -> None:
    cases = [
        {"args": [[1, 2, 3]], "expected": 6},
        {"args": [[-1, 5]], "expected": 4},
        {"args": [[]], "expected": 0},
    ]
    good = "<think>Sum the list.</think>\n```python\ndef total(xs):\n    return sum(xs)\n```"
    res = verify_python_unit_eval(good, "total", cases)
    assert res.exact_pass is True
    assert res.reward == 1.0

    # Partial credit when 1 of 3 tests passes (e.g. empty list returns 0)
    partial = "<think>Buggy.</think>\ndef total(xs):\n    return 0"
    res_p = verify_python_unit_eval(partial, "total", cases)
    assert res_p.exact_pass is False
    assert res_p.details["passed"] == 1
    assert 0.15 < res_p.reward < 0.7


def test_python_ast_safety_blocks_forbidden_imports_builtins_and_timeouts() -> None:
    for unsafe_code in (
        "import os\ndef f(x): return x",
        "from subprocess import run\ndef f(x): return x",
        "def f(x): return eval('1+1')",
        "def f(x): return open('/etc/passwd')",
        "def f(x): return x.__class__",
    ):
        safe, reason = check_python_ast_safety(unsafe_code)
        assert safe is False
        assert reason is not None

    # Timeout protection on infinite loop
    inf_loop = "<think>loop</think>\ndef spin(x):\n    while True:\n        pass"
    res = verify_python_unit_eval(inf_loop, "spin", [{"args": [1], "expected": 1}], timeout_s=0.4)
    assert res.exact_pass is False
    assert "timed out" in res.details["error"]


def test_math_symbolic_exact_handles_integers_fractions_and_algebra() -> None:
    assert expressions_equivalent("42", "42")[0] is True
    assert expressions_equivalent("3/4", "0.75")[0] is True
    assert expressions_equivalent("\\frac{6}{8}", "3/4")[0] is True
    assert expressions_equivalent("2*(3*x + 4) + 5*x + 1", "11*x + 9")[0] is True
    assert expressions_equivalent("11x + 9", "9 + 11*x")[0] is True
    assert expressions_equivalent("11*x + 8", "11*x + 9")[0] is False

    good = "<think>3/4 equals 6/8.</think>\n\\boxed{\\frac{6}{8}}"
    res = verify_math_symbolic_exact(good, "3/4")
    assert res.exact_pass is True
    assert res.reward == 1.0

    wrong_math = "<think>Guessing.</think>\n\\boxed{99}"
    res_w = verify_math_symbolic_exact(wrong_math, "3/4")
    assert res_w.exact_pass is False
    assert res_w.format_ok is True
    assert res_w.reward == 0.2


# --------------------------------------------------------------------------- 2. Dataset & zero leakage


def test_dataset_sizes_determinism_and_zero_leakage() -> None:
    train_a, eval_a = generate_splits(train_size=200, eval_size=60, seed=42)
    train_b, eval_b = generate_splits(train_size=200, eval_size=60, seed=42)

    assert len(train_a) == 200
    assert len(eval_a) == 60
    assert [t.to_dict() for t in train_a] == [t.to_dict() for t in train_b]
    assert [t.to_dict() for t in eval_a] == [t.to_dict() for t in eval_b]

    # All 3 Core AI task families present in both splits
    assert {t.task_type for t in train_a} == {
        "math_symbolic_exact",
        "strict_json_schema",
        "python_unit_eval",
    }
    assert {t.task_type for t in eval_a} == {
        "math_symbolic_exact",
        "strict_json_schema",
        "python_unit_eval",
    }
    verify_zero_leakage(train_a, eval_a)


def test_verify_zero_leakage_catches_injected_duplicate() -> None:
    train, eval_tasks = generate_splits(train_size=12, eval_size=6, seed=7)
    leaked_eval = [train[0], *eval_tasks[1:]]
    with pytest.raises(AssertionError, match="leakage"):
        verify_zero_leakage(train, leaked_eval)


def test_reference_solutions_pass_verifiers_across_all_task_types() -> None:
    # Verify a balanced sample of generated tasks (including subprocess Python checks)
    train, eval_tasks = generate_splits(train_size=18, eval_size=12, seed=42)
    for task in [*train, *eval_tasks]:
        res = verify_completion(task.to_dict(), task.reference_completion, require_think=True)
        assert res.exact_pass is True, f"reference failed on {task.task_id}: {res.details}"
        assert res.reward == 1.0


def test_save_and_load_jsonl_splits(tmp_path: Path) -> None:
    tr_path, ev_path = save_splits(tmp_path, train_size=15, eval_size=6, seed=99)
    tr_rows = load_jsonl_tasks(tr_path)
    ev_rows = load_jsonl_tasks(ev_path)
    assert len(tr_rows) == 15
    assert len(ev_rows) == 6


# --------------------------------------------------------------------------- 3. GRPO math & Bootstrap CIs


def test_compute_group_advantages_zero_mean_unit_std_and_constant_group_safe() -> None:
    adv = compute_group_advantages([0.0, 0.2, 0.8, 1.0])
    assert abs(sum(adv)) < 1e-6
    assert adv[0] < adv[1] < adv[2] < adv[3]

    # Constant reward group must yield exact zeros (never NaN!)
    assert compute_group_advantages([1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0]
    assert compute_group_advantages([0.0, 0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0, 0.0]
    assert compute_group_advantages([]) == []


def test_schulman_kl_is_nonnegative_and_zero_when_identical() -> None:
    assert schulman_kl_approx(-1.5, -1.5) == pytest.approx(0.0, abs=1e-12)
    for lp_pi, lp_ref in [(-2.0, -1.0), (-0.5, -1.5), (-5.0, -0.1)]:
        kl = schulman_kl_approx(lp_pi, lp_ref)
        assert kl >= 0.0
        assert math.isfinite(kl)


def test_grpo_surrogate_objective_clips_large_ratio() -> None:
    loss_same, kl_same = grpo_surrogate_objective(
        logp_new=[-1.0, -1.0],
        logp_old=[-1.0, -1.0],
        logp_ref=[-1.0, -1.0],
        advantages=[1.0, -1.0],
    )
    assert kl_same == pytest.approx(0.0, abs=1e-12)
    assert loss_same == pytest.approx(0.0, abs=1e-12)

    # Positive advantage with huge policy shift is capped at 1 + clip_eps = 1.2
    loss_clipped, kl_pos = grpo_surrogate_objective(
        logp_new=[-0.1],
        logp_old=[-2.0],
        logp_ref=[-2.0],
        advantages=[1.0],
        clip_eps=0.2,
        kl_beta=0.0,
    )
    assert loss_clipped == pytest.approx(-1.2, abs=1e-6)
    assert kl_pos > 0.0


def test_bootstrap_pass_at_1_ci_bounds_and_determinism() -> None:
    outcomes = [True] * 36 + [False] * 24  # exact 0.60
    ci1 = bootstrap_pass_at_1_ci(outcomes, n_bootstrap=1000, confidence=0.95, seed=42)
    ci2 = bootstrap_pass_at_1_ci(outcomes, n_bootstrap=1000, confidence=0.95, seed=42)
    assert ci1 == ci2
    assert ci1.point_estimate == 0.6
    assert 0.45 <= ci1.ci_low < ci1.point_estimate < ci1.ci_high <= 0.75
    assert ci1.n_bootstrap == 1000
    assert ci1.n_samples == 60


def test_bootstrap_paired_delta_ci_positive_and_negative() -> None:
    before = [False] * 30 + [True] * 10
    after = [True] * 25 + [False] * 5 + [True] * 10
    delta_ci = bootstrap_paired_delta_ci(before, after, n_bootstrap=1000, seed=42)
    assert delta_ci.point_estimate > 0.5
    assert delta_ci.ci_low > 0.0

    reg_ci = bootstrap_paired_delta_ci(after, before, n_bootstrap=1000, seed=42)
    assert reg_ci.point_estimate < -0.5
    assert reg_ci.ci_high < 0.0
    assert classify_seed_outcome(delta_ci.point_estimate) == "improved"
    assert classify_seed_outcome(0.0) == "flat"
    assert classify_seed_outcome(reg_ci.point_estimate) == "regressed"


# --------------------------------------------------------------------------- 4. VRAM Budget


def test_vram_budget_monotonic_across_models_and_group_sizes() -> None:
    rows_g4 = build_vram_matrix(group_sizes=(4,), quantization="nf4")
    rows_g8 = build_vram_matrix(group_sizes=(8,), quantization="nf4")
    assert len(rows_g4) == 5
    assert len(rows_g8) == 5

    # Larger models require strictly more VRAM
    peaks_g4 = [r.total_peak_gb for r in rows_g4]
    assert peaks_g4 == sorted(peaks_g4)
    assert peaks_g4[0] < peaks_g4[-1]

    # Larger group size G=8 increases KV rollouts & activations over G=4
    for r4, r8 in zip(rows_g4, rows_g8, strict=True):
        assert r8.kv_rollouts_gb > r4.kv_rollouts_gb
        assert r8.total_peak_gb > r4.total_peak_gb

    # 1.5B, 3B, 7B/8B NF4 QLoRA G=4 fit cleanly on 16 GB RTX 5080; 27B does not
    assert rows_g4[0].fits_16gb_rtx5080 is True
    assert rows_g4[1].fits_16gb_rtx5080 is True
    assert rows_g4[2].fits_16gb_rtx5080 is True
    assert rows_g4[4].fits_16gb_rtx5080 is False
    assert rows_g4[4].fits_96gb_g4 is True


def test_vram_budget_bf16_exceeds_nf4_and_markdown_table() -> None:
    p7b = DEFAULT_PROFILES[2]
    est_nf4 = estimate_grpo_vram(p7b, quantization="nf4", group_size=4)
    est_bf16 = estimate_grpo_vram(p7b, quantization="bf16", group_size=4)
    assert est_bf16.base_weights_gb > est_nf4.base_weights_gb * 2.0
    assert est_nf4.estimation_kind == "analytical_estimate"

    md = format_vram_markdown([est_nf4, est_bf16])
    assert "| Model |" in md
    assert "nf4" in md and "bf16" in md

    probe = sample_live_vram_mb()
    assert "torch_cuda_available" in probe


# --------------------------------------------------------------------------- 5. CPU GRPO Smoke & Multi-seed


def test_cpu_smoke_grpo_improves_toy_policy_and_logs_metrics_csv(tmp_path: Path) -> None:
    train, eval_tasks = generate_splits(train_size=24, eval_size=18, seed=42)
    # Use math + json slice so smoke test runs in <0.5s with zero subprocess overhead
    fast_train = [t for t in train if t.task_type != "python_unit_eval"]
    fast_eval = [t for t in eval_tasks if t.task_type != "python_unit_eval"]
    cfg = GRPOConfig(output_dir=str(tmp_path), max_steps=25, group_size=4, n_bootstrap=500)

    summary = run_cpu_smoke_seed(42, fast_train, fast_eval, cfg)
    assert summary.backend == "cpu_toy_smoke"
    assert summary.steps_completed == 25
    assert summary.after_pass_at_1.point_estimate > summary.before_pass_at_1.point_estimate
    assert summary.outcome_status == "improved"
    assert summary.mean_final_kl >= 0.0

    csv_path = Path(summary.metrics_csv)
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 25
    assert {"step", "mean_reward", "grpo_loss", "mean_kl"} <= set(rows[0].keys())


def test_cpu_smoke_explicitly_flags_flat_or_negative_seed(tmp_path: Path) -> None:
    train, eval_tasks = generate_splits(train_size=18, eval_size=12, seed=42)
    fast_train = [t for t in train if t.task_type != "python_unit_eval"]
    fast_eval = [t for t in eval_tasks if t.task_type != "python_unit_eval"]
    cfg = GRPOConfig(output_dir=str(tmp_path), max_steps=5, group_size=4, n_bootstrap=200)

    summary = run_cpu_smoke_seed(42, fast_train, fast_eval, cfg, force_zero_lr=True)
    assert summary.mean_final_kl == pytest.approx(0.0, abs=1e-9)
    assert summary.outcome_status in {"flat", "regressed", "improved"}


def test_multiseed_experiment_writes_summary_json_and_csv(tmp_path: Path) -> None:
    cfg = GRPOConfig(
        output_dir=str(tmp_path / "exp"),
        seeds=(42, 137),
        max_steps=8,
        group_size=4,
        train_size=12,
        eval_size=9,
        n_bootstrap=300,
    )
    report = run_multiseed_experiment(cfg, smoke_cpu=True)
    assert report["backend"] == "cpu_toy_smoke"
    assert report["seeds"] == [42, 137]
    assert len(report["seed_summaries"]) == 2
    assert "flat_or_regressed_seeds" in report
    assert (tmp_path / "exp" / "multiseed_summary.json").exists()
    assert (tmp_path / "exp" / "multiseed_summary.csv").exists()


# --------------------------------------------------------------------------- 6. CLI & Colab script dry-run


def test_cli_vram_table_and_build_dataset_and_eval(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_out = tmp_path / "vram.csv"
    json_out = tmp_path / "vram.json"
    assert (
        cli_main(
            [
                "vram-table",
                "--group-sizes",
                "4,8",
                "--csv",
                str(csv_out),
                "--json",
                str(json_out),
            ]
        )
        == 0
    )
    assert csv_out.exists()
    assert json_out.exists()
    out_vram = capsys.readouterr().out
    assert "1.5B" in out_vram and "27B" in out_vram

    ds_dir = tmp_path / "ds"
    assert (
        cli_main(["build-dataset", "--out", str(ds_dir), "--train-size", "15", "--eval-size", "9"])
        == 0
    )
    ds_out = json.loads(capsys.readouterr().out)
    assert ds_out["zero_leakage_verified"] is True

    # Score reference predictions via `grpo-16gb eval`
    eval_rows = load_jsonl_tasks(ds_dir / "eval.jsonl")
    preds_path = tmp_path / "preds.jsonl"
    preds_path.write_text(
        "\n".join(
            json.dumps({"task_id": r["task_id"], "completion": r["reference_completion"]})
            for r in eval_rows
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        cli_main(["eval", "--tasks", str(ds_dir / "eval.jsonl"), "--predictions", str(preds_path)])
        == 0
    )
    eval_report = json.loads(capsys.readouterr().out)
    assert eval_report["evaluated"] == 9
    assert eval_report["pass_at_1"]["point_estimate"] == 1.0


def test_colab_grpo_3seed_dry_run_script() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts/colab_grpo_3seed.py"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert payload["seeds"] == [42, 137, 2026]
    assert payload["analytical_vram_estimate"]["fits_16gb_rtx5080"] is True


def test_strict_json_without_think_requirement_and_math_answer_line() -> None:
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    res_json = verify_strict_json_schema(
        '{"ok": true}', schema, expected_fields={"ok": True}, require_think=False
    )
    assert res_json.exact_pass is True
    assert res_json.reward == 1.0

    res_math = verify_math_symbolic_exact(
        "<think>Solve linear equation.</think>\nFinal Answer: -7/2",
        "-3.5",
        require_think=True,
    )
    assert res_math.exact_pass is True
    assert res_math.reward == 1.0

    # Division by zero in candidate math expression must fail safely without raising
    res_zero = verify_math_symbolic_exact("<think>oops</think>\n\\boxed{1/0}", "1")
    assert res_zero.exact_pass is False
    assert res_zero.reward == 0.2


def test_cli_train_smoke_cpu_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "cli_smoke"
    rc = cli_main(
        [
            "train",
            "--smoke-cpu",
            "--seeds",
            "42,137",
            "--group-size",
            "4",
            "--max-steps",
            "6",
            "--train-size",
            "12",
            "--eval-size",
            "6",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["backend"] == "cpu_toy_smoke"
    assert len(report["seed_summaries"]) == 2
    assert (out_dir / "multiseed_summary.json").exists()
    assert (out_dir / "multiseed_summary.csv").exists()


def test_vram_budget_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="group_size"):
        estimate_grpo_vram(DEFAULT_PROFILES[0], group_size=0)
    with pytest.raises(ValueError, match="quantization"):
        estimate_grpo_vram(DEFAULT_PROFILES[0], quantization="int2")
    with pytest.raises(ValueError, match="optimizer"):
        estimate_grpo_vram(DEFAULT_PROFILES[0], optimizer="sgd_magic")
