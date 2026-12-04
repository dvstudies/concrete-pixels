#!/usr/bin/env bash
# Craft one navigation question per image via Codex CLI (parallel) + HTML report.
# Default prompt: configs/codex_nav_prompt_default.txt  (the original free-form
# navigation setting — preferred over the step-format and text-blindness variants,
# which remain in outputs/codex_nav_steps/ and outputs/codex_nav_blind/ as experiments).
#
# Usage: run_codex_nav.sh <images_list.txt> <out_dir> [prompt.txt]
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGES="${1:?images list file}"; OUT="${2:?output dir}"; PROMPT="${3:-configs/codex_nav_prompt_default.txt}"
mkdir -p "$OUT"
cp "$IMAGES" "$OUT/top10.txt"
cp "$PROMPT" "$OUT/prompt.txt"
i=0
while read -r img; do
  i=$((i+1))
  # NB: codex exec reads the prompt from stdin when stdin is not a TTY —
  # feed the prompt file per call; never let it inherit the loop's stdin.
  ( codex exec --skip-git-repo-check -i "$img" \
      < "$PROMPT" \
      > "$OUT/q$(printf '%02d' $i).out" 2> "$OUT/q$(printf '%02d' $i).err" ) &
done < "$IMAGES"
wait
.venv/bin/python scripts/make_codex_nav_report.py \
  --dir "$OUT" \
  --out "$OUT/review.html" \
  --title "Codex navigation questions — $(basename "$OUT")"
echo "report: $OUT/review.html"
