"""Analytical & live-probed VRAM budget estimator for QLoRA + GRPO post-training.

Models exact GPU memory components for ``1.5B``, ``3B``, ``7B/8B``, ``14B``,
and ``27B`` dense transformer checkpoints under 4-bit NF4 QLoRA (with double
quantization, shared frozen base weights for ``pi_ref`` via PEFT adapter
toggling, paged 8-bit AdamW, and gradient checkpointing) across GRPO rollout
group sizes ``G=4`` and ``G=8``.

Explicitly separates analytical estimates (computed deterministically from
transformer architecture dimensions) from live CUDA ``max_memory_allocated()``
and ``nvidia-smi`` measurements.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ModelArchProfile:
    """Representative dense GQA transformer architecture specs."""

    label: str
    params_b: float
    num_layers: int
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    intermediate_size: int
    vocab_size: int = 151_936

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_q_heads


DEFAULT_PROFILES: tuple[ModelArchProfile, ...] = (
    ModelArchProfile(
        label="1.5B (Qwen2.5-1.5B)",
        params_b=1.54,
        num_layers=28,
        hidden_size=1536,
        num_q_heads=12,
        num_kv_heads=2,
        intermediate_size=8960,
    ),
    ModelArchProfile(
        label="3B (Qwen2.5-3B)",
        params_b=3.09,
        num_layers=36,
        hidden_size=2048,
        num_q_heads=16,
        num_kv_heads=2,
        intermediate_size=11008,
    ),
    ModelArchProfile(
        label="7B/8B (Qwen2.5-7B / Llama3-8B)",
        params_b=7.62,
        num_layers=28,
        hidden_size=3584,
        num_q_heads=28,
        num_kv_heads=4,
        intermediate_size=18944,
    ),
    ModelArchProfile(
        label="14B (Qwen2.5-14B)",
        params_b=14.77,
        num_layers=48,
        hidden_size=5120,
        num_q_heads=40,
        num_kv_heads=8,
        intermediate_size=13824,
    ),
    ModelArchProfile(
        label="27B (Qwen3-27B / Gemma2-27B)",
        params_b=27.20,
        num_layers=64,
        hidden_size=5120,
        num_q_heads=40,
        num_kv_heads=8,
        intermediate_size=25600,
    ),
)


@dataclass(slots=True)
class VRAMBreakdown:
    """Analytical peak VRAM breakdown (GiB) for one model + GRPO configuration."""

    model_label: str
    params_b: float
    quantization: str
    group_size: int
    lora_rank: int
    prompt_len: int
    completion_len: int
    gradient_checkpointing: bool
    optimizer: str
    base_weights_gb: float
    lora_and_grads_gb: float
    optimizer_states_gb: float
    activations_gb: float
    kv_rollouts_gb: float
    cuda_overhead_gb: float
    total_peak_gb: float
    fits_16gb_rtx5080: bool
    fits_24gb_l4: bool
    fits_40gb_a100: bool
    fits_96gb_g4: bool
    estimation_kind: str = "analytical_estimate"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_lora_trainable_params(profile: ModelArchProfile, rank: int) -> int:
    """Exact trainable parameter count for LoRA on all 7 linear projections per layer.

    Targets: ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``, ``gate_proj``,
    ``up_proj``, ``down_proj``.
    """
    h = profile.hidden_size
    kv_dim = profile.num_kv_heads * profile.head_dim
    ff = profile.intermediate_size
    per_layer = (
        rank * (h + h)  # q_proj
        + rank * (h + kv_dim)  # k_proj
        + rank * (h + kv_dim)  # v_proj
        + rank * (h + h)  # o_proj
        + rank * (h + ff)  # gate_proj
        + rank * (h + ff)  # up_proj
        + rank * (ff + h)  # down_proj
    )
    return per_layer * profile.num_layers


def estimate_grpo_vram(
    profile: ModelArchProfile,
    *,
    group_size: int = 4,
    quantization: str = "nf4",
    lora_rank: int = 16,
    prompt_len: int = 384,
    completion_len: int = 384,
    micro_batch_prompts: int = 1,
    gradient_checkpointing: bool = True,
    optimizer: str = "paged_adamw_8bit",
    cuda_overhead_gb: float = 0.85,
) -> VRAMBreakdown:
    """Compute analytical peak VRAM (GiB) for single-GPU QLoRA + GRPO.

    Assumes reference log-probs ``pi_ref`` reuse the same frozen quantized base
    model via PEFT ``disable_adapter()`` (zero duplicate base weights in VRAM).
    """
    if group_size < 1 or lora_rank < 1:
        raise ValueError("group_size and lora_rank must be >= 1")
    gib = float(1024**3)
    seq_len = prompt_len + completion_len

    # 1. Base model weights (4-bit NF4 + double-quant scales/absmax + bf16 embed/lm_head ~0.58 B/param)
    if quantization == "nf4":
        # Embedding & lm_head stay in bf16; linear blocks are 4-bit (~0.55 B/param + double-quant metadata)
        embed_params = 2 * profile.vocab_size * profile.hidden_size
        non_embed_params = max(0.0, profile.params_b * 1e9 - embed_params)
        base_bytes = embed_params * 2.0 + non_embed_params * 0.56
    elif quantization in {"bf16", "fp16"}:
        base_bytes = profile.params_b * 1e9 * 2.0
    else:
        raise ValueError(f"unsupported quantization {quantization!r}; use 'nf4', 'bf16', or 'fp16'")

    # 2. LoRA adapter weights (bf16 = 2B) + fp32 grads/buffers (4B) = 6 B/trainable param
    lora_params = estimate_lora_trainable_params(profile, lora_rank)
    lora_and_grads_bytes = lora_params * 6.0

    # 3. Optimizer states (paged 8-bit AdamW ~2 B/trainable param vs fp32 AdamW 8 B/trainable param)
    if optimizer == "paged_adamw_8bit":
        opt_bytes = lora_params * 2.0
    elif optimizer == "adamw_fp32":
        opt_bytes = lora_params * 8.0
    else:
        raise ValueError(f"unsupported optimizer {optimizer!r}")

    # 4. KV cache across G parallel rollouts per prompt during generation (bf16 = 2B per K and V)
    #    2 (K+V) * n_layers * n_kv_heads * head_dim * 2 bytes * seq_len * (micro_batch * G)
    active_seqs = micro_batch_prompts * group_size
    kv_bytes = (
        2 * profile.num_layers * profile.num_kv_heads * profile.head_dim * 2 * seq_len * active_seqs
    )

    # 5. Activations + logits chunk during backward pass over the group
    #    With gradient checkpointing, stored activations scale ~O(n_layers * seq * hidden)
    #    plus temporary bf16/fp32 logits slice (chunked over completion tokens).
    if gradient_checkpointing:
        ckpt_acts = profile.num_layers * active_seqs * seq_len * profile.hidden_size * 2.0 * 0.14
        logits_buf = active_seqs * completion_len * profile.vocab_size * 2.0 * 0.25
        act_bytes = ckpt_acts + logits_buf
    else:
        act_bytes = (
            profile.num_layers * active_seqs * seq_len * profile.hidden_size * 10.0
            + active_seqs * seq_len * profile.vocab_size * 4.0
        )

    base_gb = base_bytes / gib
    lora_gb = lora_and_grads_bytes / gib
    opt_gb = opt_bytes / gib
    act_gb = act_bytes / gib
    kv_gb = kv_bytes / gib
    total_gb = base_gb + lora_gb + opt_gb + act_gb + kv_gb + cuda_overhead_gb

    return VRAMBreakdown(
        model_label=profile.label,
        params_b=profile.params_b,
        quantization=quantization,
        group_size=group_size,
        lora_rank=lora_rank,
        prompt_len=prompt_len,
        completion_len=completion_len,
        gradient_checkpointing=gradient_checkpointing,
        optimizer=optimizer,
        base_weights_gb=round(base_gb, 2),
        lora_and_grads_gb=round(lora_gb, 3),
        optimizer_states_gb=round(opt_gb, 3),
        activations_gb=round(act_gb, 2),
        kv_rollouts_gb=round(kv_gb, 3),
        cuda_overhead_gb=round(cuda_overhead_gb, 2),
        total_peak_gb=round(total_gb, 2),
        fits_16gb_rtx5080=total_gb <= 15.2,
        fits_24gb_l4=total_gb <= 22.8,
        fits_40gb_a100=total_gb <= 38.5,
        fits_96gb_g4=total_gb <= 92.0,
    )


def build_vram_matrix(
    *,
    group_sizes: tuple[int, ...] = (4, 8),
    quantization: str = "nf4",
    lora_rank: int = 16,
    prompt_len: int = 384,
    completion_len: int = 384,
) -> list[VRAMBreakdown]:
    """Generate the full analytical VRAM budget table across 1.5B..27B and G=4,8."""
    rows: list[VRAMBreakdown] = []
    for profile in DEFAULT_PROFILES:
        for g in group_sizes:
            rows.append(
                estimate_grpo_vram(
                    profile,
                    group_size=g,
                    quantization=quantization,
                    lora_rank=lora_rank,
                    prompt_len=prompt_len,
                    completion_len=completion_len,
                )
            )
    return rows


def format_vram_markdown(rows: list[VRAMBreakdown]) -> str:
    """Format VRAM budget rows into a clean Markdown table."""
    lines = [
        "| Model | Quant | G | Weights (GB) | LoRA+Grad (GB) | Opt (GB) | Act (GB) | KV Rollouts (GB) | CUDA (GB) | Est. Peak (GB) | 16GB 5080 | 24GB L4 | 40GB A100 | 96GB G4 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r.model_label} | {r.quantization} | {r.group_size} | {r.base_weights_gb:.2f} "
            f"| {r.lora_and_grads_gb:.3f} | {r.optimizer_states_gb:.3f} | {r.activations_gb:.2f} "
            f"| {r.kv_rollouts_gb:.3f} | {r.cuda_overhead_gb:.2f} | **{r.total_peak_gb:.2f}** "
            f"| {'YES' if r.fits_16gb_rtx5080 else 'NO'} "
            f"| {'YES' if r.fits_24gb_l4 else 'NO'} "
            f"| {'YES' if r.fits_40gb_a100 else 'NO'} "
            f"| {'YES' if r.fits_96gb_g4 else 'NO'} |"
        )
    return "\n".join(lines)


def write_vram_artifacts(
    rows: list[VRAMBreakdown], csv_path: Path | None, json_path: Path | None
) -> None:
    dicts = [r.to_dict() for r in rows]
    if csv_path is not None and dicts:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(dicts[0].keys()))
            writer.writeheader()
            writer.writerows(dicts)
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(
                {
                    "estimation_kind": "analytical_estimate",
                    "note": "Analytical VRAM estimates (GiB); live GPU peaks are recorded separately during training via torch.cuda.max_memory_allocated() and nvidia-smi.",
                    "rows": dicts,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def sample_live_vram_mb() -> dict[str, Any]:
    """Sample live CUDA allocator peak and nvidia-smi used/total VRAM (graceful on CPU)."""
    result: dict[str, Any] = {
        "torch_cuda_available": False,
        "torch_allocated_mb": None,
        "torch_max_allocated_mb": None,
        "nvidia_smi_used_mb": None,
        "nvidia_smi_total_mb": None,
        "gpu_name": None,
    }
    try:
        import torch

        if torch.cuda.is_available():
            result["torch_cuda_available"] = True
            result["torch_allocated_mb"] = round(torch.cuda.memory_allocated() / (1024**2), 2)
            result["torch_max_allocated_mb"] = round(
                torch.cuda.max_memory_allocated() / (1024**2), 2
            )
            result["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            out = subprocess.check_output(
                [
                    nvsmi,
                    "--query-gpu=name,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            ).strip()
            if out:
                name, used, total = [p.strip() for p in out.splitlines()[0].split(",", 2)]
                result["gpu_name"] = result["gpu_name"] or name
                result["nvidia_smi_used_mb"] = float(used)
                result["nvidia_smi_total_mb"] = float(total)
        except Exception:
            pass
    return result


__all__ = [
    "DEFAULT_PROFILES",
    "ModelArchProfile",
    "VRAMBreakdown",
    "build_vram_matrix",
    "estimate_grpo_vram",
    "estimate_lora_trainable_params",
    "format_vram_markdown",
    "sample_live_vram_mb",
    "write_vram_artifacts",
]
