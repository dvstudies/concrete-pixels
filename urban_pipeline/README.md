# Urban Pipeline (Framework-Based)

Row-preserving CSV pipeline for street-level image selection (Swiss tournament),
visual cue extraction, accessibility question generation, adversarial shortcut
checks, and evaluation built on top of the vendored `pipeline_framework_library`.

The core stages are:

1. `image -> visual_cues_json`
2. `visual_cues_json -> cue_item rows -> question_json`
3. `question_json -> model_answer -> correct`

The framework (`../vendor/pipeline_framework_library`) owns orchestration,
config validation, CSV writing, column dependencies, and accuracy aggregation.
This package provides the domain loaders, prompts, ontology YAMLs, and steps.

## Setup

From the repository root:

```bash
cd urban_pipeline
python3 -m pip install -r requirements.txt
pytest tests
```

`requirements.txt` installs `../vendor/pipeline_framework_library` automatically
with no external authentication required.

## Smoke Test Without vLLM

```bash
cd urban_pipeline
python3 run_pipeline.py --config configs/smoke_fake.json --force
```

This uses `api_base_url: fake://vllm` with the bundled synthetic fixture image
in `tests/fixtures/smoke_images/` and writes:

```text
outputs/smoke_visual_cues.csv
```

## Run With vLLM

Start a local OpenAI-compatible vLLM server (or use `./scripts/start_vllm_api.sh`):

```bash
MODEL_NAME=Qwen/Qwen2.5-VL-7B-Instruct ./scripts/start_vllm_api.sh
```

Generate visual cues:

```bash
python3 run_pipeline.py --config configs/01_generate_visual_cues.json --force
```

Generate one question per cue:

```bash
python3 run_pipeline.py --config configs/02_generate_questions_from_cues.json --force
```

Evaluate a model with answer-letter logprobs and entropy:

```bash
MODEL_NAME=Qwen/Qwen3.5-2B-Instruct ./scripts/start_vllm_api.sh
python3 run_pipeline.py --config configs/03_evaluate_questions_qwen35_2b.json --force
```

Visualize final questions with their images and answer choices:

```bash
python3 run_pipeline.py --config configs/04_visualize_questions.json --force
```

This writes `outputs/question_review.html` and `outputs/question_review.csv`.

Run additional adversarial shortcut checks:

```bash
python3 run_pipeline.py --config configs/04_option_only_adversary.json --force
python3 run_pipeline.py --config configs/05_low_resolution_adversary.json --force
```

The option-only adversary sees only the A/B/C/D option text. The low-resolution
adversary sees the full question and a version of the image downsampled by 8x
and then upscaled back to the original display size.

## Batch Semantics

The framework calls each step once with the full column (`run_batch(values)`).
Each vLLM step chunks that column by `vllm_batch_size` and sends each chunk
concurrently to the OpenAI-compatible `/chat/completions` endpoint while
preserving input row order.

## Files

```text
run_pipeline.py                  # CLI around PipelineRunner
configs/                         # stage & smoke-test pipeline configs
data/                            # ontology & catalog YAMLs
tests/                           # 42 unit & smoke tests + fixtures
urban_pipeline/loaders.py        # image, cue CSV, and question CSV loaders
urban_pipeline/steps.py          # vLLM-backed batch steps
urban_pipeline/vllm_client.py    # async OpenAI-compatible vLLM client
scripts/                         # KartaView fetcher, HTML reports, vLLM helpers
```
