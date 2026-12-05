#!/usr/bin/env bash
# Detached generation -> certainty filter -> gates+refinement chain.
# Survives session disconnect; log: outputs/craft_run.log
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=/home/rtx6000/andrea_alf/pipeline_framework_library/src:.
PY=.venv/bin/python

echo "=== craft chain started: $(date) ==="
START=$(date +%s)
$PY run_pipeline.py --config configs/01_single_step_raw_accessibility_mcqa_nvfp4_v5s_from_tournament.json --force
echo "GENERATION_SECONDS: $(( $(date +%s) - START ))"
MID=$(date +%s)
$PY run_pipeline.py --config configs/03d_v5_hallucination_judge_and_refine.json --force
echo "REFINE_SECONDS: $(( $(date +%s) - MID ))"
$PY scripts/make_refinement_report.py \
  --refined-csv outputs/adversarial_refined_v5_judged_nvfp4.csv \
  --winners-csv outputs/raw_accessibility_mcqa_nvfp4_v5_winners.csv \
  --output-html outputs/refinement_review_v5_judged.html
echo "=== craft chain finished: $(date) ==="
