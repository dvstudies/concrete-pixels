# ConcretePixels — Differential Urban Accessibility Benchmark

Unified codebase for the **Urban Accessibility Benchmark** (evaluating the Moravec gap in embodied visual accessibility reasoning across manual wheelchair, blind white-cane, and unimpaired pedestrian conditions over 100 curated Zurich street scenes).

## Directory Layout

- `urban_pipeline/` — Street-level image pipeline, configs, ontology, and scripts (consolidated from `city_project_framework_based`; raw Zurich images remain at `~/andrea_alf/city_project_framework_based/data/images_zurich/`).
- `benchmark_runner/` — Model answer generation and LLM-judge evaluation harness (`pedestrian_answers.py`, `pedestrian_evaluate.py`, `run_all.sh`, `pedestrian_items.json`, `imagelist.txt`).
- `analysis/` — RQ1 attribute audit and figure generation scripts (`analyze_rq1_attributes.py`, `generate_rq_figures.py`).
- `prompts/` — Assessment, question-generation, candidate, judge, and reinspection prompt templates for Blind, Wheelchair, and Pedestrian conditions.
- `dataset/` — Curated top-100 benchmark dataset (`dataset.jsonl`, `All categories - combined.csv`, `images.txt`).
