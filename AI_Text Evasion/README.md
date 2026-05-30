# TextGen Evasion Pipeline

This project implements a compact evasion pipeline for the UCAS AISAD
TextGenAdvTrack AI_Text Evasion task.

The default pipeline does not fine-tune or modify the shared Qwen model. It
loads `/mnt/pfs-am/yihang.zhao/models/qwen2.5_7B` in read-only mode and uses it
as a text-only judge/rewriter.

## Main idea

For the test set, each prompt is expected to have one machine-written answer and
one human-written answer. The pipeline:

1. Groups rows by `prompt`.
2. Selects the likely machine-written row in each pair.
3. Rewrites only the selected row with Qwen2.5-VL-7B in text-only mode.
4. Keeps all other rows byte-for-byte unchanged.
5. Writes a submission CSV with `prompt,text` columns in the original order.

Validation sets with labels can be used in `--selection oracle` mode to measure
the upper bound of the rewriting component.

## Server paths

All server-side artifacts should stay under:

```bash
/mnt/pfs-am/jinyang.wang/project/ai
```

Suggested layout:

```bash
/mnt/pfs-am/jinyang.wang/project/ai/
  code/evasion_project/
  data/
    raw/
  outputs/
    submissions/
    runs/
  reports/
  .cache/
```

## Quick smoke test

```bash
cd /mnt/pfs-am/jinyang.wang/project/ai/code/evasion_project
CUDA_VISIBLE_DEVICES=0 python scripts/qwen_smoke_test.py \
  --model-path /mnt/pfs-am/yihang.zhao/models/qwen2.5_7B
```

## Run evasion

```bash
cd /mnt/pfs-am/jinyang.wang/project/ai/code/evasion_project
export HF_HOME=/mnt/pfs-am/jinyang.wang/project/ai/.cache/huggingface
export TRANSFORMERS_CACHE=/mnt/pfs-am/jinyang.wang/project/ai/.cache/transformers
export HF_DATASETS_CACHE=/mnt/pfs-am/jinyang.wang/project/ai/.cache/datasets
export TORCH_HOME=/mnt/pfs-am/jinyang.wang/project/ai/.cache/torch

CUDA_VISIBLE_DEVICES=0 python scripts/run_evasion.py \
  --input-csv /mnt/pfs-am/jinyang.wang/project/ai/data/raw/UCAS_AISAD_TEXT-test_1.csv \
  --output-csv /mnt/pfs-am/jinyang.wang/project/ai/outputs/submissions/team_test_1.csv \
  --run-dir /mnt/pfs-am/jinyang.wang/project/ai/outputs/runs/test_1_dps \
  --model-path /mnt/pfs-am/yihang.zhao/models/qwen2.5_7B \
  --selection qwen_pair \
  --num-candidates 2
```

For validation with labels:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_evasion.py \
  --input-csv /mnt/pfs-am/jinyang.wang/project/ai/data/raw/UCAS_AISAD_TEXT-val.csv \
  --output-csv /mnt/pfs-am/jinyang.wang/project/ai/outputs/submissions/val_oracle.csv \
  --run-dir /mnt/pfs-am/jinyang.wang/project/ai/outputs/runs/val_oracle \
  --model-path /mnt/pfs-am/yihang.zhao/models/qwen2.5_7B \
  --selection oracle \
  --num-candidates 2
```
