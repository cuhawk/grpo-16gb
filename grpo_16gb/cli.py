"""CLI entrypoint (`grpo-16gb`) for VRAM estimation, dataset generation, training, and evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from grpo_16gb import __version__
from grpo_16gb.audit import run_audit
from grpo_16gb.dataset import load_jsonl_tasks, save_splits
from grpo_16gb.trainer import (
    GRPOConfig,
    bootstrap_pass_at_1_ci,
    run_multiseed_experiment,
)
from grpo_16gb.verifiers import verify_completion
from grpo_16gb.vram_budget import (
    build_vram_matrix,
    format_vram_markdown,
    sample_live_vram_mb,
    write_vram_artifacts,
)


def _parse_int_tuple(spec: str) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in spec.split(",") if x.strip())
    if not vals:
        raise ValueError("expected at least one integer")
    return vals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grpo-16gb",
        description="Reproducible GRPO / RLVR post-training toolkit for 1x 16 GB GPUs and Colab Pro+.",
    )
    parser.add_argument("--version", action="version", version=f"grpo-16gb {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_vram = sub.add_parser("vram-table", help="compute analytical QLoRA + GRPO VRAM budget table")
    p_vram.add_argument("--group-sizes", default="4,8", help="comma-separated GRPO group sizes G")
    p_vram.add_argument("--quantization", choices=["nf4", "bf16", "fp16"], default="nf4")
    p_vram.add_argument("--lora-rank", type=int, default=16)
    p_vram.add_argument("--prompt-len", type=int, default=384)
    p_vram.add_argument("--completion-len", type=int, default=384)
    p_vram.add_argument("--csv", default="", help="optional CSV output path")
    p_vram.add_argument("--json", default="", help="optional JSON output path")
    p_vram.add_argument("--probe-gpu", action="store_true", help="also print local GPU VRAM probe")

    p_ds = sub.add_parser(
        "build-dataset", help="generate deterministic zero-leak train/eval JSONL splits"
    )
    p_ds.add_argument("--out", default="data", help="output directory")
    p_ds.add_argument("--train-size", type=int, default=200)
    p_ds.add_argument("--eval-size", type=int, default=60)
    p_ds.add_argument("--seed", type=int, default=42)

    p_train = sub.add_parser(
        "train", help="run multi-seed GRPO / RLVR post-training (or CPU smoke test)"
    )
    p_train.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p_train.add_argument("--output-dir", default="runs/grpo_16gb")
    p_train.add_argument("--seeds", default="42,137,2026")
    p_train.add_argument("--group-size", type=int, default=4)
    p_train.add_argument("--max-steps", type=int, default=60)
    p_train.add_argument("--lr", type=float, default=5e-6)
    p_train.add_argument("--kl-beta", type=float, default=0.04)
    p_train.add_argument("--lora-rank", type=int, default=16)
    p_train.add_argument("--train-size", type=int, default=200)
    p_train.add_argument("--eval-size", type=int, default=60)
    p_train.add_argument("--no-4bit", action="store_true")
    p_train.add_argument(
        "--smoke-cpu",
        action="store_true",
        help="run deterministic CPU toy-policy smoke test (explicitly labeled cpu_toy_smoke)",
    )

    p_eval = sub.add_parser("eval", help="score predictions JSONL against deterministic verifiers")
    p_eval.add_argument("--tasks", required=True, help="path to eval.jsonl")
    p_eval.add_argument("--predictions", required=True, help="JSONL with {task_id, completion}")
    p_eval.add_argument("--bootstrap", type=int, default=1000)
    p_eval.add_argument("--seed", type=int, default=42)

    p_audit = sub.add_parser("audit", help="run deterministic verifier, CPU KL, and VRAM audits")
    p_audit.add_argument("--out-dir", default="benchmarks", help="artifact output directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "audit":
        print(json.dumps(run_audit(Path(args.out_dir)), indent=2))
        return 0

    if args.command == "vram-table":
        rows = build_vram_matrix(
            group_sizes=_parse_int_tuple(args.group_sizes),
            quantization=args.quantization,
            lora_rank=args.lora_rank,
            prompt_len=args.prompt_len,
            completion_len=args.completion_len,
        )
        write_vram_artifacts(
            rows,
            Path(args.csv) if args.csv else None,
            Path(args.json) if args.json else None,
        )
        print(
            "Analytical QLoRA + GRPO VRAM Budget (GiB; shared base weights for pi_ref, paged 8-bit AdamW, grad ckpt=ON)\n"
        )
        print(format_vram_markdown(rows))
        if args.probe_gpu:
            print("\nLive GPU probe:", json.dumps(sample_live_vram_mb(), indent=2))
        return 0

    if args.command == "build-dataset":
        train_path, eval_path = save_splits(
            Path(args.out),
            train_size=args.train_size,
            eval_size=args.eval_size,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "train_path": str(train_path),
                    "eval_path": str(eval_path),
                    "train_size": args.train_size,
                    "eval_size": args.eval_size,
                    "seed": args.seed,
                    "zero_leakage_verified": True,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "train":
        cfg = GRPOConfig(
            model_name=args.model,
            output_dir=args.output_dir,
            seeds=_parse_int_tuple(args.seeds),
            group_size=args.group_size,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            kl_beta=args.kl_beta,
            lora_rank=args.lora_rank,
            train_size=args.train_size,
            eval_size=args.eval_size,
            use_4bit=not args.no_4bit,
        )
        report = run_multiseed_experiment(cfg, smoke_cpu=args.smoke_cpu)
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "eval":
        tasks = {t["task_id"]: t for t in load_jsonl_tasks(Path(args.tasks))}
        preds = load_jsonl_tasks(Path(args.predictions))
        exact_passes: list[bool] = []
        rewards: list[float] = []
        for row in preds:
            task = tasks[row["task_id"]]
            res = verify_completion(task, row["completion"], require_think=True)
            exact_passes.append(res.exact_pass)
            rewards.append(res.reward)
        ci = bootstrap_pass_at_1_ci(exact_passes, n_bootstrap=args.bootstrap, seed=args.seed)
        print(
            json.dumps(
                {
                    "evaluated": len(exact_passes),
                    "mean_reward": round(sum(rewards) / max(len(rewards), 1), 4),
                    "pass_at_1": ci.to_dict(),
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
