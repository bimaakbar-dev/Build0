#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python training/template_generator.py --count "${COUNT:-1000}"
rm -f data/heldout/stage_*_heldout.txt
python training/curriculum_manager.py --split-heldout --frac 0.15
python training/curriculum_manager.py --validate
