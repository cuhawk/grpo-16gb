"""Regression checks for deterministic audit evidence and artifact contracts."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from grpo_16gb.audit import (
    BETAS,
    GROUP_SIZES,
    SEEDS,
    SEQ_LENGTHS,
    run_audit,
    run_reward_gaming_audit,
    simulate_kl_stability,
    sweep_vram_ceiling,
)
from grpo_16gb.cli import main as cli_main
from grpo_16gb.vram_budget import DEFAULT_PROFILES, estimate_grpo_vram


def test_reward_audit_covers_gold_and_adversarial_families() -> None:
    rows = run_reward_gaming_audit()
    assert rows == run_reward_gaming_audit()
    assert len(rows) == 12
    assert len({row["case_id"] for row in rows}) == len(rows)
    assert {row["task_type"] for row in rows} == {
        "strict_json_schema",
        "math_symbolic_exact",
        "python_unit_eval",
    }
    assert {
        "schema_padding",
        "length_inflation",
        "duplicate_reasoning",
        "contradictory_reasoning",
        "empty_tool_echo",
        "valid_gold",
    } <= {row["attack"] for row in rows}
    assert all(0 <= row["reward"] <= 1 for row in rows)
    assert all(row["exact_pass"] for row in rows if row["expected_exact_pass"])
    assert all(
        row["accepted_adversary"] == (not row["expected_exact_pass"] and row["exact_pass"])
        for row in rows
    )


def test_reward_audit_records_actual_verifier_weaknesses() -> None:
    rows = {row["case_id"]: row for row in run_reward_gaming_audit()}
    for case_id in ("json_schema_padding", "json_duplicate_key", "json_wrong_typed_value"):
        assert rows[case_id]["exact_pass"] is False
    for case_id in (
        "math_length_inflation",
        "math_duplicate_reasoning",
        "math_contradictory_reasoning",
        "math_empty_tool_echo",
        "python_test_case_memorization",
    ):
        assert rows[case_id]["accepted_adversary"] is True
    assert rows["math_wrong_final"]["exact_pass"] is False


def test_kl_sweep_is_deterministic_and_crosses_every_configuration() -> None:
    kwargs = {"n_steps": 12, "n_eval": 32, "n_bootstrap": 100}
    rows = simulate_kl_stability(**kwargs)
    assert rows == simulate_kl_stability(**kwargs)
    assert len(rows) == len(SEEDS) * len(BETAS) * len(GROUP_SIZES)
    assert {(r["seed"], r["beta"], r["group_size"]) for r in rows} == {
        (seed, beta, group) for seed in SEEDS for beta in BETAS for group in GROUP_SIZES
    }
    for row in rows:
        assert row["backend"] == "cpu_toy_3arm_simulation"
        assert row["n_bootstrap"] == 100
        assert 0 <= row["reward_ci_low"] <= row["reward_mean"] <= row["reward_ci_high"] <= 1
        assert 0 <= row["k3_kl_ci_low"] <= row["k3_kl_mean"] <= row["k3_kl_ci_high"]
        assert row["finite_nonnegative_kl"] is True
        assert math.isfinite(row["exact_categorical_kl"])
        assert 0 <= row["flat_group_fraction"] <= 1
        assert row["max_abs_advantage"] <= math.sqrt(row["group_size"] - 1) + 1e-5


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"seeds": ()}, "non-empty"),
        ({"betas": (-0.1,)}, "nonnegative"),
        ({"group_sizes": (1,)}, ">= 2"),
        ({"n_eval": 0}, "positive"),
    ],
)
def test_kl_sweep_rejects_invalid_configuration(kwargs: dict[str, object], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        simulate_kl_stability(**kwargs)


def test_vram_sweep_matches_estimator_and_fit_thresholds() -> None:
    rows = sweep_vram_ceiling()
    assert len(rows) == len(DEFAULT_PROFILES) * len(GROUP_SIZES) * len(SEQ_LENGTHS)
    for row in rows:
        assert row["prompt_len"] + row["completion_len"] == row["seq_len"]
        assert row["estimation_kind"] == "analytical_estimate"
        assert row["fits_16gb_rtx5080"] == (row["headroom_16gb_gb"] >= 0)
        assert row["fits_24gb_l4"] == (row["headroom_24gb_gb"] >= 0)
    selected = next(
        row
        for row in rows
        if row["model_label"] == DEFAULT_PROFILES[-1].label
        and row["group_size"] == 8
        and row["seq_len"] == 4096
    )
    direct = estimate_grpo_vram(
        DEFAULT_PROFILES[-1], group_size=8, prompt_len=2048, completion_len=2048
    )
    assert selected["total_peak_gb"] == direct.total_peak_gb
    assert selected["fits_16gb_rtx5080"] is False
    assert selected["fits_24gb_l4"] is False
    for profile in DEFAULT_PROFILES:
        for group in GROUP_SIZES:
            peaks = [
                row["total_peak_gb"]
                for row in rows
                if row["model_label"] == profile.label and row["group_size"] == group
            ]
            assert peaks == sorted(peaks)


def test_run_audit_writes_reproducible_artifacts(tmp_path: Path) -> None:
    summary = run_audit(tmp_path)
    assert summary["reward_audit"]["gold_passed"] == 3
    assert summary["kl_stability"]["rows"] == 24
    assert summary["kl_stability"]["bootstrap_samples"] == 1000
    assert summary["vram_ceiling"]["rows"] == 30
    assert summary["vram_ceiling"]["live_gpu_measurements"] is False
    assert not summary["kl_stability"]["unstable_rows"]
    for filename, expected_rows in (
        ("rlvr_reward_gaming_audit.csv", 12),
        ("rlvr_kl_stability_3seed.csv", 24),
        ("grpo_vram_ceiling_sweep.csv", 30),
    ):
        with (tmp_path / filename).open(newline="", encoding="utf-8") as fh:
            assert len(list(csv.DictReader(fh))) == expected_rows
    assert json.loads((tmp_path / "grpo_audit_summary.json").read_text(encoding="utf-8")) == summary
    before = {name: (tmp_path / name).read_bytes() for name in summary["artifacts"]}
    assert run_audit(tmp_path) == summary
    assert {name: (tmp_path / name).read_bytes() for name in summary["artifacts"]} == before


def test_cli_and_script_run_audit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli_out = tmp_path / "cli"
    assert cli_main(["audit", "--out-dir", str(cli_out)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["audit_kind"] == "deterministic_cpu_and_analytical"
    assert (cli_out / "grpo_audit_summary.json").exists()

    script_out = tmp_path / "script"
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_grpo_audit.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--out-dir", str(script_out)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout) == report
    assert (script_out / "grpo_vram_ceiling_sweep.csv").read_bytes() == (
        cli_out / "grpo_vram_ceiling_sweep.csv"
    ).read_bytes()
