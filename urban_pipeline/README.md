# City Project Framework-Based Pipeline

Minimal rewrite of the Urban image/question workflow on top of
`pipeline_framework_library`.

The project is intentionally split into row-preserving CSV stages:

1. `image -> visual_cues_json`
2. `visual_cues_json -> cue_item rows -> question_json`
3. `question_json -> model_answer -> correct`

The framework owns orchestration, config validation, CSV writing, column
dependencies, and accuracy aggregation. This project only provides local
loaders and steps.

## Setup

```bash
cd /home/dvs/andrea_alf/city_project_framework_based
python -m pip install -r requirements.txt
```

## Smoke Test Without vLLM

```bash
cd /home/dvs/andrea_alf/city_project_framework_based
PYTHONPATH=/home/dvs/nli-llm-pipeline/pipeline_framework_library/src:. \
  python run_pipeline.py --config configs/smoke_fake.json --force
```

This uses `api_base_url: fake://vllm` and writes:

```text
outputs/smoke_visual_cues.csv
```

## Run With vLLM

Start a visual-language vLLM server:

```bash
cd /home/dvs/andrea_alf/city_project_framework_based
MODEL_NAME=Qwen/Qwen2.5-VL-7B-Instruct ./scripts/start_vllm_api.sh
```

Generate visual cues:

```bash
python run_pipeline.py --config configs/01_generate_visual_cues.json --force
```

Generate one question per cue:

```bash
python run_pipeline.py --config configs/02_generate_questions_from_cues.json --force
```

Evaluate a model with answer-letter logprobs and entropy:

```bash
MODEL_NAME=Qwen/Qwen3.5-2B-Instruct VLLM_CONTAINER_NAME=city-project-vllm-eval-2b ./scripts/start_vllm_api.sh
python run_pipeline.py --config configs/03_evaluate_questions_qwen35_2b.json --force
```

Visualize final questions with their images and answer choices:

```bash
python run_pipeline.py --config configs/04_visualize_questions.json --force
```

This writes `outputs/question_review.html` and `outputs/question_review.csv`.
Open the HTML file from VS Code over SSH to review each image with the question
and A/B/C/D choices underneath.

Run additional adversarial checks:

```bash
python run_pipeline.py --config configs/04_option_only_adversary.json --force
python run_pipeline.py --config configs/05_low_resolution_adversary.json --force
```

The option-only adversary sees only the A/B/C/D option text. The low-resolution
adversary sees the full question and a version of the image downsampled by 8x
and then upscaled back to the original display size.

The evaluation summary is written next to the CSV:

```text
evaluation_results/qwen35_2b_eval.csv.summary.json
```

## Batch Semantics

The framework calls each step exactly once with the full column:

```python
run_batch(values)
```

Each vLLM step then chunks that column by `vllm_batch_size` and sends each chunk
concurrently to the OpenAI-compatible `/chat/completions` endpoint. Output order
is preserved and every step returns the same number of rows it received.

## Files

```text
run_pipeline.py              # tiny CLI around PipelineRunner
configs/                     # three-stage pipeline configs
urban_pipeline/loaders.py    # image, cue CSV, and question CSV loaders
urban_pipeline/steps.py      # vLLM-backed batch steps
urban_pipeline/vllm_client.py
scripts/start_vllm_api.sh
scripts/stop_vllm_api.sh
```
