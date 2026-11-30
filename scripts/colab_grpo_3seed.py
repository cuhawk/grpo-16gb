"""Drop-in single-file 3-seed QLoRA + GRPO script for Google Colab CLI (`gpuq` L4/A100/G4).

Designed to run unattended on a single Colab Pro+ GPU session (L4 24 GB,
A100 40/80 GB, or G4 96 GB) or a local 16 GB consumer GPU (RTX 5080).

Features:
* Auto-detects GPU model, VRAM, bf16 support, and installs/verifies training deps
  when ``--install-deps`` is passed on fresh Colab VMs.
* Runs 3 independent seeds (default ``42,137,2026``) over the zero-leakage
  200-train / 60-eval verifiable dataset (math + strict JSON + Python unit eval).
* Logs live ``torch.cuda.max_memory_allocated()`` and ``nvidia-smi`` VRAM,
  per-step reward/KL CSVs, LoRA adapter checkpoints, and held-out before/after
  ``pass@1`` with 1,000-sample bootstrap 95% CIs — explicitly flagging any
  flat or regressed seed without cherry-picking.

Usage (Colab CLI / gpuq):
    python scripts/colab_grpo_3seed.py --model Qwen/Qwen2.5-1.5B-Instruct \\
        --seeds 42,137,2026 --group-size 4 --max-steps 80 --output-dir runs/colab_3seed

Dry-run / CI verification (no GPU required):
    python scripts/colab_grpo_3seed.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# Allow direct invocation from repo root without editable install
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from grpo_16gb.trainer import GRPOConfig, run_multiseed_experiment  # noqa: E402
from grpo_16gb.vram_budget import (  # noqa: E402
    DEFAULT_PROFILES,
    estimate_grpo_vram,
    sample_live_vram_mb,
)


def maybe_install_training_deps() -> None:
    pkgs = [
        "transformers>=4.46",
        "peft>=0.13",
        "trl>=0.15",
        "bitsandbytes>=0.44",
        "accelerate>=1.0",
        "datasets>=3.0",
        "sympy>=1.12",
    ]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--seeds", default="42,137,2026")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--max-prompt-length", type=int, default=384)
    parser.add_argument("--max-completion-length", type=int, default=384)
    parser.add_argument("--train-size", type=int, default=200)
    parser.add_argument("--eval-size", type=int, default=60)
    parser.add_argument("--output-dir", default="runs/colab_3seed")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument(
        "--install-deps", action="store_true", help="pip install HF/PEFT/TRL/bnb on Colab"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print plan, VRAM estimate, and GPU probe"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    gpu_probe = sample_live_vram_mb()

    # Pick closest analytical profile for pre-flight VRAM estimate
    profile = DEFAULT_PROFILES[0]
    lower_name = args.model.lower()
    if "27b" in lower_name:
        profile = DEFAULT_PROFILES[4]
    elif "14b" in lower_name:
        profile = DEFAULT_PROFILES[3]
    elif "7b" in lower_name or "8b" in lower_name:
        profile = DEFAULT_PROFILES[2]
    elif "3b" in lower_name:
        profile = DEFAULT_PROFILES[1]

    vram_est = estimate_grpo_vram(
        profile,
        group_size=args.group_size,
        quantization="bf16" if args.no_4bit else "nf4",
        lora_rank=args.lora_rank,
        prompt_len=args.max_prompt_length,
        completion_len=args.max_completion_length,
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "model": args.model,
                    "seeds": list(seeds),
                    "group_size": args.group_size,
                    "max_steps": args.max_steps,
                    "output_dir": args.output_dir,
                    "gpu_probe": gpu_probe,
                    "analytical_vram_estimate": vram_est.to_dict(),
                },
                indent=2,
            )
        )
        return 0

    if args.install_deps:
        maybe_install_training_deps()

    if not gpu_probe["torch_cuda_available"] and gpu_probe["nvidia_smi_total_mb"] is None:
        print(
            "ERROR: No CUDA GPU detected. Run this script on Colab L4/A100/G4 or a 16 GB GPU, "
            "or pass --dry-run to validate the run plan.",
            file=sys.stderr,
        )
        return 1

    print(
        f"[colab-grpo-3seed] model={args.model} seeds={seeds} G={args.group_size} "
        f"est_peak_vram={vram_est.total_peak_gb:.2f}GB gpu={gpu_probe.get('gpu_name')}",
        flush=True,
    )
    cfg = GRPOConfig(
        model_name=args.model,
        output_dir=args.output_dir,
        seeds=seeds,
        group_size=args.group_size,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        kl_beta=args.kl_beta,
        lora_rank=args.lora_rank,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        use_4bit=not args.no_4bit,
        train_size=args.train_size,
        eval_size=args.eval_size,
    )
    report = run_multiseed_experiment(cfg, smoke_cpu=False)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
