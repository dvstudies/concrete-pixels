#!/usr/bin/env bash
# Detached FULL-HD experiment: Swiss tournament -> per-type generation ->
# certainty filter -> adversarial gates + refinement -> HTML reports.
# Log: outputs/fullhd_run.log
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=/home/rtx6000/andrea_alf/pipeline_framework_library/src:.
PY=.venv/bin/python

echo "=== fullhd chain started: $(date) ==="
T0=$(date +%s)
$PY run_pipeline.py --config configs/00_image_tournament_fullhd.json --force
echo "TOURNAMENT_SECONDS: $(( $(date +%s) - T0 ))"
$PY scripts/make_tournament_report.py --tournament-csv outputs/image_tournament_fullhd.csv --output-html outputs/tournament_review_fullhd.html

T1=$(date +%s)
$PY run_pipeline.py --config configs/01_v5s_fullhd.json --force
echo "GENERATION_SECONDS: $(( $(date +%s) - T1 ))"

T2=$(date +%s)
$PY run_pipeline.py --config configs/03e_judge_refine_fullhd.json --force
echo "REFINE_SECONDS: $(( $(date +%s) - T2 ))"

$PY scripts/make_refinement_report.py \
  --refined-csv outputs/adversarial_refined_fullhd.csv \
  --winners-csv outputs/raw_accessibility_mcqa_fullhd.csv \
  --output-html outputs/refinement_review_fullhd.html
echo "=== fullhd chain finished: $(date) ==="
