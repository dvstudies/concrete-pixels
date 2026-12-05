# ConcretePixels — Differential Urban Accessibility Benchmark

Unified codebase for **Concrete Pixels: Grounding Urban Accessibility via Vision-Language Models** (evaluating the Moravec gap in embodied visual accessibility reasoning across manual wheelchair, blind white-cane, and unimpaired pedestrian conditions over **84 byte-distinct KartaView Zürich street photographs** spanning **100 tournament-ranked scene slots**).

> **Corpus note (84 unique photos / 100 ranked slots):** The 100 tournament-ranked slots in `dataset/images.txt` correspond to **84 byte-distinct KartaView photographs** (13 photographs were retrieved under more than one district query seed, producing 16 duplicate slots). Every slot's `photo_id`, `sha256`, and `canonical_rank` are recorded in [`dataset/image_attribution.csv`](dataset/image_attribution.csv), matching the 84 unique KartaView photographs reported in Section 5 of the chapter.

## Directory Layout

- `urban_pipeline/` — Street-level image pipeline, configs (including portable `configs/smoke_fake.json`), ontology YAMLs (`data/*.yaml`), unit tests, and scripts.
- `vendor/pipeline_framework_library/` — Vendored runtime-only CSV pipeline framework (`v0.1.0`), installed automatically via `urban_pipeline/requirements.txt` with no private repository access required.
- `benchmark_runner/` — Candidate answer runner (`pedestrian_answers.py`), GPT-5.6 Sol (High) cross-family judge (`pedestrian_evaluate.py` + `judge_backends.py` supporting both OpenAI Codex CLI subscription and OpenAI API), batch runner (`run_all.sh`), items (`pedestrian_items.json`), and unit tests (`test_judge_backends.py`).
- `analysis/` — RQ1 attribute-persistence audit (`analyze_rq1_attributes.py`, reads directly from `dataset/All categories - combined.csv`) and SVG figure generator (`generate_rq_figures.py`).
- `prompts/` — Assessment, question-generation, candidate, judge, and reinspection prompt templates for Blind, Wheelchair, and Pedestrian conditions.
- `dataset/` — Curated benchmark annotations and scored outputs (`dataset.jsonl`, `All categories - combined.csv`), portable image manifest (`images.txt`), per-image KartaView/Mapillary attribution & checksums (`image_attribution.csv`, `ATTRIBUTION.md`), and image staging/download helper (`fetch_and_stage_images.py`).
- `LICENSE` — Dual license notice (**MIT** for code, **CC BY-SA 4.0** for benchmark annotations/prompts/manifests; street-view imagery is fetched from KartaView under CC BY-SA 4.0, with four offline 2016 fallback photos archived in `dataset/fallback_images/` under CC BY-SA 4.0).

## Setup & Tests

```bash
cd urban_pipeline
pip install -r requirements.txt
pytest tests
pytest ../benchmark_runner/test_judge_backends.py
```

Run the offline portable smoke test (uses the bundled fixture in `tests/fixtures/smoke_images/`):

```bash
cd urban_pipeline
python3 run_pipeline.py --config configs/smoke_fake.json --force
```

## Obtaining & Staging Street-View Images

Street-view photographs are fetched from KartaView by their public identifiers in [`dataset/image_attribution.csv`](dataset/image_attribution.csv) (four 2016 KartaView photos whose legacy `storage1` origin shard currently returns HTTP 500 are archived in `dataset/fallback_images/` under CC BY-SA 4.0 so `--download --verify-sha256` succeeds for all 100/100 slots). See [`dataset/ATTRIBUTION.md`](dataset/ATTRIBUTION.md) for full credit to **Grab and KartaView contributors** and **Mapillary contributor `sattler`**.

```bash
# Option A: Download the 84 unique KartaView photos from the public KartaView API and stage all 100 slots
python3 dataset/fetch_and_stage_images.py \
  --download \
  --out-dir benchmark_runner/images \
  --verify-sha256

# Option B: Stage from an existing local folder of KartaView Zurich images
python3 dataset/fetch_and_stage_images.py \
  --from-dir /path/to/images_zurich \
  --out-dir benchmark_runner/images \
  --verify-sha256
```

`benchmark_runner/pedestrian_answers.py` also resolves both rank-prefixed (`001_kv_...jpg`) and unprefixed (`kv_...jpg`) filenames automatically when pointed at a local Zurich image directory via `--images-dir` or `CONCRETEPIXELS_IMAGES_DIR`.

## Running the Pedestrian Benchmark & GPT-5.6 Sol Judge

Candidate answers are generated locally via vLLM (four Qwen3.5 scales), and judging is performed cross-family by **GPT-5.6 Sol (`gpt-5.6-sol`, High reasoning)** using either:

1. **OpenAI Codex CLI subscription (default, matches chapter Footnote a):**
   ```bash
   codex login  # once
   JUDGE_BACKEND=codex \
   JUDGE_MODEL=gpt-5.6-sol \
   JUDGE_REASONING_EFFORT=high \
   VLLM_PORT=8010 \
   CONCRETEPIXELS_IMAGES_DIR=/path/to/images \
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
   CONCRETEPIXELS_IMAGES_DIR=/path/to/images \
   ./benchmark_runner/run_all.sh
   ```

`run_all.sh` only terminates vLLM server processes that it launched itself (`SERVER_PID`) and refuses to kill pre-existing processes listening on `VLLM_PORT`.

## Running the RQ1 Analysis & Figures

```bash
python3 analysis/analyze_rq1_attributes.py
python3 analysis/generate_rq_figures.py
```

Reads directly from `dataset/All categories - combined.csv` and writes `analysis/RQ1 Attribute Audit.csv`, `analysis/RQ1 Attribute Audit.md`, and `analysis/rq_figures/*.svg`.

## License & Attribution

- **Code:** MIT License (see [`LICENSE`](LICENSE))
- **Annotations, prompts, and manifests:** CC BY-SA 4.0 (see [`LICENSE`](LICENSE))
- **Street-view imagery:** Fetched on demand from KartaView (plus four offline 2016 KartaView fallback photos archived in `dataset/fallback_images/` under CC BY-SA 4.0); KartaView imagery © **Grab and KartaView contributors** (CC BY-SA 4.0) and Mapillary Figure 10.1 © **`sattler`** (CC BY-SA 4.0). See [`dataset/ATTRIBUTION.md`](dataset/ATTRIBUTION.md).
