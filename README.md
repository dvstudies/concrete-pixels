# ConcretePixels — Differential Urban Accessibility Benchmark

Unified codebase for the **Urban Accessibility Benchmark** (evaluating the Moravec gap in embodied visual accessibility reasoning across manual wheelchair, blind white-cane, and unimpaired pedestrian conditions over 100 curated Zurich street scenes).

## Directory Layout

- `urban_pipeline/` — Street-level image pipeline, configs, ontology YAMLs (`data/*.yaml`), tests, and scripts (consolidated from `city_project_framework_based`; raw Zurich images remain at `~/andrea_alf/city_project_framework_based/data/images_zurich/`).
- `benchmark_runner/` — Candidate answer runner (`pedestrian_answers.py`), GPT-5.6 Sol (High) cross-family judge (`pedestrian_evaluate.py` + `judge_backends.py` supporting both OpenAI Codex CLI subscription and OpenAI API), batch runner (`run_all.sh`), items (`pedestrian_items.json`), and unit tests (`test_judge_backends.py`).
- `analysis/` — RQ1 attribute audit and figure generation scripts (`analyze_rq1_attributes.py`, `generate_rq_figures.py`).
- `prompts/` — Assessment, question-generation, candidate, judge, and reinspection prompt templates for Blind, Wheelchair, and Pedestrian conditions.
- `dataset/` — Curated top-100 benchmark dataset (`dataset.jsonl`, `All categories - combined.csv`, `images.txt`).

## Setup & Tests

```bash
cd urban_pipeline
pip install -r requirements.txt
pytest tests
pytest ../benchmark_runner/test_judge_backends.py
```

If you have a local checkout of `pipeline_framework_library`, install it in editable mode (`pip install -e /path/to/pipeline_framework_library`) or add its `src/` directory to `PYTHONPATH`.

## Running the Pedestrian Benchmark & GPT-5.6 Sol Judge

Candidate answers are generated locally via vLLM (four Qwen3.5 scales), and judging is performed cross-family by **GPT-5.6 Sol (`gpt-5.6-sol`, High reasoning)** using either:

1. **OpenAI Codex CLI subscription (default, matches paper Footnote a):**
   ```bash
   codex login  # once
   JUDGE_BACKEND=codex \
   JUDGE_MODEL=gpt-5.6-sol \
   JUDGE_REASONING_EFFORT=high \
   VLLM_PORT=8010 \
   CONCRETEPIXELS_IMAGES_DIR=/path/to/images_zurich \
   ./benchmark_runner/run_all.sh
   ```
2. **OpenAI API (or OpenAI-compatible endpoint):**
   ```bash
   export OPENAI_API_KEY="sk-..."
   JUDGE_BACKEND=api \
   JUDGE_MODEL=gpt-5.6-sol \
   JUDGE_REASONING_EFFORT=high \
   JUDGE_ENDPOINT=https://api.openai.com/v1 \
   VLLM_PORT=8010 \
   CONCRETEPIXELS_IMAGES_DIR=/path/to/images_zurich \
   ./benchmark_runner/run_all.sh
   ```

You can also invoke `pedestrian_evaluate.py` standalone with either backend:
```bash
# Codex subscription
python3 benchmark_runner/pedestrian_evaluate.py \
  --judge-backend codex --judge-model gpt-5.6-sol --reasoning-effort high \
  --candidate qwen122b_answers.jsonl --candidate-model nvidia/Qwen3.5-122B-A10B-NVFP4 \
  --output qwen122b_evaluations.jsonl --manifest qwen122b_evaluations_manifest.json

# OpenAI API
OPENAI_API_KEY="sk-..." python3 benchmark_runner/pedestrian_evaluate.py \
  --judge-backend api --judge-model gpt-5.6-sol --reasoning-effort high \
  --endpoint https://api.openai.com/v1 \
  --candidate qwen122b_answers.jsonl --candidate-model nvidia/Qwen3.5-122B-A10B-NVFP4 \
  --output qwen122b_evaluations.jsonl --manifest qwen122b_evaluations_manifest.json
```

### Environment Variables
- `VLLM_BIN`, `PYTHON_BIN`, `VLLM_PORT` (default `8000`)
- `CONCRETEPIXELS_IMAGES_DIR` (or `--images-dir` on `pedestrian_answers.py`; falls back to `benchmark_runner/images/`, `dataset/images_zurich/`, or sibling `city_project_framework_based/data/images_zurich/`)
- `QWEN_122B_MODEL`, `QWEN_35B_MODEL`, `QWEN_9B_MODEL`, `QWEN_08B_MODEL` (default to Hugging Face repo IDs; override with local snapshot paths if offline)
- `JUDGE_BACKEND` (`codex` or `api`, default `codex`), `JUDGE_MODEL` (default `gpt-5.6-sol`), `JUDGE_REASONING_EFFORT` (default `high`), `JUDGE_ENDPOINT` (default `https://api.openai.com/v1`), `CODEX_BIN` (default `codex`), `OPENAI_API_KEY`

`run_all.sh` only terminates vLLM server processes that it launched itself (`SERVER_PID`) and refuses to kill pre-existing processes listening on `VLLM_PORT`.
