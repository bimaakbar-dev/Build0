#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
EPOCHS="${EPOCHS:-20}"
python training/train_stage.py --stage 1 --epochs "$EPOCHS"
python training/train_stage.py --stage 2 --epochs "$EPOCHS" --replay-frac 0.30
python training/train_stage.py --stage 3 --epochs "$EPOCHS" --replay-frac 0.30
python training/baseline.py
python training/eval_harness.py
