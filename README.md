# grpo-16gb

**Zero-hype, reproducible GRPO / RLVR post-training engineered for 1× 16 GB consumer GPUs (`RTX 5080`) and single-session Colab Pro+ (`L4` / `A100` / `G4`).**

Most open-source RLVR / GRPO recipes OOM on 16 GB cards for predictable reasons (tracked across ecosystems such as [`LlamaFactory#6792`](https://github.com/hiyouga/LLaMA-Factory/issues/6792)): loading a separate `pi_ref` copy in VRAM, keeping fp32 AdamW optimizer states, skipping gradient checkpointing, or generating unchunked `G=8` rollouts on bf16 weights. `grpo-16gb` solves the memory envelope explicitly and pairs it with **deterministic, executable verifiers** (zero LLM-as-a-judge noise), **zero-leakage splits**, and **multi-seed 1,000-sample bootstrap 95% CIs** that explicitly log flat and negative seeds.

---

## 30-Second Quick Start

```bash
pip install -e ".[dev]"

# 1. Inspect the analytical VRAM breakdown for 1.5B..27B (G=4 and G=8)
grpo-16gb vram-table --group-sizes 4,8 --probe-gpu

# 2. Generate the deterministic, zero-leakage 200-train / 60-eval verifiable dataset
grpo-16gb build-dataset --out data --train-size 200 --eval-size 60 --seed 42

# 3. Verify the full verifier + advantage + KL + bootstrap CI pipeline on CPU (toy policy smoke test)
grpo-16gb train --smoke-cpu --seeds 42,137,2026 --max-steps 20 --output-dir runs/smoke_cpu

# 4. Audit reward gaming, toy-policy KL stability, and analytical VRAM ceilings on CPU
grpo-16gb audit --out-dir benchmarks

# 5. Run real 3-seed 4-bit NF4 QLoRA + GRPO on a 16 GB RTX 5080 or Colab L4/A100/G4
pip install -e ".[train,symbolic]"
make train-5080      # local 16 GB GPU (Qwen2.5-1.5B-Instruct, seeds 42,137,2026)
make train-colab     # single-session Colab Pro+ CLI (Qwen2.5-3B-Instruct, seeds 42,137,2026)
```

---

## Reproducible Audit Results

Run `grpo-16gb audit --out-dir benchmarks` or `python scripts/run_grpo_audit.py --out-dir benchmarks`. The checked-in artifacts are [`grpo_audit_summary.json`](benchmarks/grpo_audit_summary.json), [`rlvr_reward_gaming_audit.csv`](benchmarks/rlvr_reward_gaming_audit.csv), [`rlvr_kl_stability_3seed.csv`](benchmarks/rlvr_kl_stability_3seed.csv), and [`grpo_vram_ceiling_sweep.csv`](benchmarks/grpo_vram_ceiling_sweep.csv). Repeated runs produce byte-identical files.

The verifier audit ran 12 fixed completions against the production `verify_completion` dispatcher: all 3 valid gold completions passed. Of 9 adversarial completions, 5 also received `exact_pass=True`: math length inflation, duplicate reasoning, contradictory reasoning, an empty tool echo, and Python code that memorizes the three visible unit cases. Strict JSON rejected extra-property padding, duplicate keys, and a string in an integer field. These accepted adversaries are **reward-gaming findings**, not passing security checks. Exact final-answer verifiers cannot establish that a reasoning trace is truthful, and finite visible unit cases cannot establish general Python correctness.

The CPU-only KL sweep used a three-arm categorical toy policy, 160 updates per run, seeds `42,137,2026`, `G=4/8`, and `beta=0/0.02/0.04/0.08` (24 runs). All 24 rows had finite, nonnegative sampled Schulman k3 values. Each row reports 1,000-sample percentile bootstrap 95% CIs for mean reward and k3 KL from 512 independent final-policy samples. Across seeds, mean **exact categorical KL** for `G=4` fell from `1.8282` at `beta=0` to `1.7890` at `beta=0.08`; for `G=8`, it fell from `1.8654` to `1.8552`. Sampled k3 means are noisy and do not decrease monotonically at every beta. These figures validate numerical behavior of the toy simulation only; they are not LLM performance or training stability measurements.

The 30-row NF4 analytical VRAM sweep covers 5 architecture profiles, both group sizes, and total sequence lengths `1024/2048/4096` (equal prompt and completion halves). Using the estimator's usable limits of `15.2 GiB` for a nominal 16 GB RTX 5080 and `22.8 GiB` for a nominal 24 GB L4, `21/30` and `27/30` configurations fit, respectively. At sequence length `4096`, `14B/G=4` estimates `15.78 GiB` and misses the 16 GB usable limit; `27B/G=4` estimates `24.06 GiB` and misses the 24 GB usable limit. These are model estimates with **no live GPU measurements**.

---

## Why Naive 16 GB GRPO OOMs (`LlamaFactory#6792`) — and How `grpo-16gb` Fixes It

1. **Zero duplicate `pi_ref` weights:** Instead of loading a second frozen reference model into VRAM, `grpo-16gb` shares one 4-bit NF4 double-quantized base model and toggles PEFT adapters (`model.disable_adapter()`) to compute reference log-probabilities for the non-negative Schulman $k_3$ KL estimator $D_{\text{KL}} = e^{r} - r - 1$.
2. **Paged 8-bit AdamW + LoRA-only trainable state:** Optimizer state scales with trainable LoRA parameters (`~2 bytes/param`), not the full base parameter count.
3. **Gradient checkpointing + micro-batch `1`:** Caps activation memory across `G=4` or `G=8` group rollouts.
4. **Live allocator telemetry:** Every real GPU run records `torch.cuda.max_memory_allocated()` alongside `nvidia-smi` total used VRAM per step so analytical estimates are verified against real silicon.

---

## VRAM Budget Table (Analytical Estimates — `prompt_len=384`, `completion_len=384`, `r=16`)

Generated directly by `grpo-16gb vram-table --group-sizes 4,8` (`estimation_kind="analytical_estimate"`). Live measured GPU peak columns are recorded in `runs/*/multiseed_summary.csv` when `make train-5080` or `make train-colab` executes on CUDA hardware — **no GPU numbers are fabricated ahead of live runs**.

| Model | Quant | G | Weights (GB) | LoRA+Grad (GB) | Opt (GB) | Act (GB) | KV Rollouts (GB) | CUDA (GB) | Est. Peak (GB) | 16GB 5080 | 24GB L4 | 40GB A100 | 96GB G4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| 1.5B (Qwen2.5-1.5B) | nf4 | 4 | 1.43 | 0.103 | 0.034 | 0.14 | 0.082 | 0.85 | **2.64** | YES | YES | YES | YES |
| 1.5B (Qwen2.5-1.5B) | nf4 | 8 | 1.43 | 0.103 | 0.034 | 0.29 | 0.164 | 0.85 | **2.87** | YES | YES | YES | YES |
| 3B (Qwen2.5-3B) | nf4 | 4 | 2.45 | 0.167 | 0.056 | 0.17 | 0.105 | 0.85 | **3.79** | YES | YES | YES | YES |
| 3B (Qwen2.5-3B) | nf4 | 8 | 2.45 | 0.167 | 0.056 | 0.34 | 0.211 | 0.85 | **4.07** | YES | YES | YES | YES |
| 7B/8B (Qwen2.5-7B / Llama3-8B) | nf4 | 4 | 5.43 | 0.226 | 0.075 | 0.19 | 0.164 | 0.85 | **6.94** | YES | YES | YES | YES |
| 7B/8B (Qwen2.5-7B / Llama3-8B) | nf4 | 8 | 5.43 | 0.226 | 0.075 | 0.38 | 0.328 | 0.85 | **7.29** | YES | YES | YES | YES |
| 14B (Qwen2.5-14B) | nf4 | 4 | 9.79 | 0.385 | 0.128 | 0.31 | 0.562 | 0.85 | **12.02** | YES* | YES | YES | YES |
| 14B (Qwen2.5-14B) | nf4 | 8 | 9.79 | 0.385 | 0.128 | 0.61 | 1.125 | 0.85 | **12.89** | YES* | YES | YES | YES |
| 27B (Qwen3-27B / Gemma2-27B) | nf4 | 4 | 16.27 | 0.715 | 0.238 | 0.37 | 0.750 | 0.85 | **19.20** | NO | YES | YES | YES |
| 27B (Qwen3-27B / Gemma2-27B) | nf4 | 8 | 16.27 | 0.715 | 0.238 | 0.74 | 1.500 | 0.85 | **20.32** | NO | YES | YES | YES |

*\*On 16 GB GPUs, 14B QLoRA leaves tight allocator headroom: set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and keep `max_completion_length <= 384`. For comfortable headroom on 16 GB consumer cards, prefer `1.5B`, `3B`, or `7B/8B`.*

---

## Deterministic Verifiers & Zero-Leakage Dataset

### 3 Programmatic RLVR Verifiers (`grpo_16gb/verifiers.py`)
1. **`strict_json_schema`:** Enforces single `<think>...</think>` prefix discipline followed by raw JSON (no markdown fences, no duplicate object keys, no `NaN`/`Infinity`), validates against Draft 2020-12 JSON Schema, and checks exact typed ground-truth field values.
2. **`python_unit_eval`:** Parses candidate Python code with `ast.parse` to reject forbidden imports/builtins/dunders, executes candidate functions in an isolated Python subprocess (`python -I`) under strict wall-clock timeouts, and scores fractional unit-test pass rate + strict binary `exact_pass`.
3. **`math_symbolic_exact`:** Extracts final answers from `\boxed{...}` or `Final Answer: ...` and verifies exact integer, rational (`Fraction`), and symbolic algebraic equivalence (via `sympy` when installed, with a deterministic exact-rational AST multi-point verifier fallback).

### Zero-Leakage Splits (`grpo_16gb/dataset.py`)
- **`200` train tasks** (`70` math + `65` strict JSON + `65` Python) and **`60` held-out eval tasks** (`20` math + `20` strict JSON + `20` Python), pinned by `--seed 42`.
- Train and held-out pools draw from **disjoint parameter ranges, model/engine/GPU vocabularies, and window/modulus bands**.
- `verify_zero_leakage(train, eval)` enforces zero `task_id` overlap, zero canonical prompt overlap, and zero SHA-256 fingerprint collisions on every run.

---

## Evaluation & Multi-Seed Reporting Protocol (`grpo_16gb/trainer.py`)

- **Multi-seed default:** `--seeds 42,137,2026`. Every seed initializes from the exact same base model weights.
- **Bootstrap 95% CIs:** Held-out `before_pass_at_1`, `after_pass_at_1`, and paired per-task `paired_delta` each use deterministic **1,000-sample percentile bootstrap 95% confidence intervals**.
- **Explicit flat/negative seed tracking:** Every seed is tagged `improved`, `flat`, or `regressed` in `multiseed_summary.json` and `multiseed_summary.csv`, and all non-improving seeds are surfaced in top-level `flat_or_regressed_seeds` — never silently dropped.
- **Colab CLI (`gpuq`) Ready:** [`scripts/colab_grpo_3seed.py`](scripts/colab_grpo_3seed.py) runs unattended on Colab Pro+ `L4` / `A100` / `G4`, writes per-step reward/KL/VRAM CSVs + LoRA adapters + 3-seed summary, and supports `--dry-run` for CI checks.

---

## What I'd Distrust

If you are auditing this repository before running it on your own GPU, read these caveats first:

1. **Analytical VRAM ≠ measured PyTorch allocator peak:** `vram_budget.py` computes exact theoretical tensor footprints (weights, LoRA+grads, 8-bit optimizer, GQA KV rollouts, checkpointed activations) plus a fixed `0.85 GB` CUDA context baseline. Real CUDA runs can peak `15–25%` higher due to caching-allocator fragmentation, unchunked lm-head cross-entropy logits in specific TRL versions, or long completions. Always verify against the live `torch_max_allocated_mb` and `nvidia_smi_used_mb` columns logged during training.
2. **CPU `--smoke-cpu` is NOT LLM training:** `--smoke-cpu` optimizes a 3-arm tabular softmax toy policy (`backend="cpu_toy_smoke"`) solely to unit-test verifier rewards, group advantage normalization, Schulman KL, CSV logging, and bootstrap CI aggregation in `< 2 s` without a GPU. Never cite smoke-test rewards as model performance.
3. **No live GPU pass@1 lift is claimed in git yet:** Held-out LLM `before` vs `after` pass@1 gains must be produced by executing `make train-5080` or `make train-colab` on real CUDA hardware.
4. **Synthetic task templates have narrow transfer:** The built-in 260-task benchmark verifies format discipline, exact symbolic math, strict JSON extraction, and concise Python functions deterministically, but RLVR gains on parametric templates do not automatically imply general out-of-distribution reasoning gains. Always evaluate checkpoints on external held-out benchmarks too.
5. **Small `N=60` held-out CIs are wide:** A 60-example held-out set has a ~±10–13 percentage-point 95% bootstrap CI width around `p=0.5`. Only trust multi-seed paired deltas whose 95% CI excludes zero across multiple seeds.

---

## Project Layout

```
grpo-16gb/
├── grpo_16gb/
│   ├── verifiers.py       # strict_json_schema, python_unit_eval, math_symbolic_exact
│   ├── dataset.py         # deterministic 200-train / 60-eval generator + zero-leak check
│   ├── vram_budget.py     # analytical VRAM estimator (1.5B..27B, G=4,8) + live GPU probe
│   ├── audit.py           # verifier attacks, CPU k3 sweep, and VRAM ceiling sweep
│   ├── trainer.py         # GRPO math, 1000-sample bootstrap CIs, QLoRA/TRL + native loop
│   └── cli.py             # `grpo-16gb` CLI entrypoint
├── scripts/
│   ├── colab_grpo_3seed.py # drop-in single-file Colab CLI (`gpuq`) 3-seed runner
│   └── run_grpo_audit.py  # source-checkout audit launcher
├── tests/
│   ├── test_grpo_16gb.py  # existing CPU-runnable pytest tests
│   └── test_grpo_audit.py # audit invariants and artifact determinism
├── benchmarks/           # checked-in deterministic audit CSVs and summary
├── Makefile               # make test | vram-table | train-5080 | train-colab
├── llms.txt               # machine-readable project index
└── .github/workflows/ci.yml
```

## License

MIT — see [LICENSE](LICENSE).
