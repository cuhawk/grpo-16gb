.PHONY: test lint vram-table build-dataset smoke-cpu train-5080 train-colab

PYTHON ?= python

test:
	$(PYTHON) -m pytest -v

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

vram-table:
	$(PYTHON) -m grpo_16gb.cli vram-table --group-sizes 4,8 --csv runs/vram_budget.csv --json runs/vram_budget.json

build-dataset:
	$(PYTHON) -m grpo_16gb.cli build-dataset --out data --train-size 200 --eval-size 60 --seed 42

smoke-cpu:
	$(PYTHON) -m grpo_16gb.cli train --smoke-cpu --seeds 42,137,2026 --max-steps 20 --output-dir runs/smoke_cpu

train-5080:
	$(PYTHON) -m grpo_16gb.cli train \
		--model Qwen/Qwen2.5-1.5B-Instruct \
		--seeds 42,137,2026 \
		--group-size 4 \
		--max-steps 80 \
		--lora-rank 16 \
		--output-dir runs/rtx5080_3seed

train-colab:
	$(PYTHON) scripts/colab_grpo_3seed.py \
		--model Qwen/Qwen2.5-3B-Instruct \
		--seeds 42,137,2026 \
		--group-size 4 \
		--max-steps 100 \
		--output-dir runs/colab_3seed \
		--install-deps
