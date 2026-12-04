#!/usr/bin/env bash
# Zurich chain v2: Swiss image tournament (5 rounds) -> per-type generation with
# Qwen reasoning (24k cap) -> gates-only (refinement paused, max_attempts 0) ->
# question Swiss tournament (5 rounds) -> reports (gates report sorted by points).
# Log: outputs/zurich_run.log
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=/home/rtx6000/andrea_alf/pipeline_framework_library/src:.
PY=.venv/bin/python

echo "=== zurich chain v2 started: $(date) ==="
T0=$(date +%s)
$PY run_pipeline.py --config configs/00_image_tournament_zurich.json --force
echo "TOURNAMENT_SECONDS: $(( $(date +%s) - T0 ))"
$PY scripts/make_tournament_report.py --tournament-csv outputs/image_tournament_zurich.csv --output-html outputs/tournament_review_zurich.html

T1=$(date +%s)
$PY run_pipeline.py --config configs/01_v5s_zurich.json --force
echo "GENERATION_SECONDS: $(( $(date +%s) - T1 ))"

T2=$(date +%s)
$PY run_pipeline.py --config configs/03f_gates_only_zurich.json --force
echo "GATES_SECONDS: $(( $(date +%s) - T2 ))"

T3=$(date +%s)
$PY run_pipeline.py --config configs/06_question_tournament_zurich.json --force
echo "QUESTION_TOURNAMENT_SECONDS: $(( $(date +%s) - T3 ))"

$PY scripts/make_question_tournament_report.py \
  --tournament-csv outputs/question_tournament_zurich.csv \
  --output-html outputs/question_tournament_review_zurich.html
$PY scripts/make_refinement_report.py \
  --refined-csv outputs/adversarial_gated_zurich.csv \
  --winners-csv outputs/raw_accessibility_mcqa_zurich.csv \
  --output-html outputs/gates_only_review_zurich.html
echo "=== zurich chain v2 finished: $(date) ==="
