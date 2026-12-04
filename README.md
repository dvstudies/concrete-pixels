# ConcretePixels — Differential Urban Accessibility Benchmark

Unified codebase for the **Urban Accessibility Benchmark** (evaluating the Moravec gap in embodied visual accessibility reasoning across manual wheelchair, blind white-cane, and unimpaired pedestrian conditions over 100 curated Zurich street scenes).

## Directory Layout

- `urban_pipeline/` — Street-level image pipeline, configs, ontology YAMLs (`data/*.yaml`), tests, and scripts (consolidated from `city_project_framework_based`; raw Zurich images remain at `~/andrea_alf/city_project_framework_based/data/images_zurich/`).
- `benchmark_runner/` — Model answer generation and LLM-judge evaluation harness (`pedestrian_answers.py`, `pedestrian_evaluate.py`, `run_all.sh`, `pedestrian_items.json`, `imagelist.txt`).
- `analysis/` — RQ1 attribute audit and figure generation scripts (`analyze_rq1_attributes.py`, `generate_rq_figures.py`).
- `prompts/` — Assessment, question-generation, candidate, judge, and reinspection prompt templates for Blind, Wheelchair, and Pedestrian conditions.
- `dataset/` — Curated top-100 benchmark dataset (`dataset.jsonl`, `All categories - combined.csv`, `images.txt`).

## Setup & Tests

```bash
cd urban_pipeline
pip install -r requirements.txt
pytest tests
```

If you have a local checkout of `pipeline_framework_library`, install it in editable mode (`pip install -e /path/to/pipeline_framework_library`) or add its `src/` directory to `PYTHONPATH`.

## Running the Pedestrian Benchmark

`benchmark_runner/run_all.sh` defaults to official Hugging Face model IDs and discovers `vllm`/`python3` from `PATH`. All paths and ports can be overridden via environment variables:

```bash
VLLM_PORT=8010 \
CONCRETEPIXELS_IMAGES_DIR=/path/to/images_zurich \
./benchmark_runner/run_all.sh
```

- `VLLM_BIN`, `PYTHON_BIN`, `VLLM_PORT` (default `8000`)
- `CONCRETEPIXELS_IMAGES_DIR` (or `--images-dir` on `pedestrian_answers.py`; falls back to `benchmark_runner/images/`, `dataset/images_zurich/`, or sibling `city_project_framework_based/data/images_zurich/`)
- `QWEN_122B_MODEL`, `QWEN_35B_MODEL`, `QWEN_9B_MODEL`, `QWEN_08B_MODEL` (default to Hugging Face repo IDs; override with local snapshot paths if offline)

`run_all.sh` only terminates vLLM server processes that it launched itself (`SERVER_PID`) and refuses to kill pre-existing processes listening on `VLLM_PORT`.
