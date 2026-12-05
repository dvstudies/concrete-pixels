import json
from pathlib import Path

import pandas as pd
from PIL import Image
from pipeline_framework_library import PipelineRunner, load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOPICS_YAML = PROJECT_ROOT / "data" / "streetscape_aspects.yaml"


def _write_config(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2))


def _run(config_path: Path) -> None:
    PipelineRunner(load_config(str(config_path))).run(force=True)


def test_fake_three_stage_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(PROJECT_ROOT)

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.new("RGB", (64, 64), color=(128, 128, 128)).save(image_dir / "sample_001.jpg")

    visual_cues_csv = tmp_path / "visual_cues.csv"
    questions_csv = tmp_path / "questions.csv"
    eval_csv = tmp_path / "eval.csv"

    stage1 = {
        "global": {
            "data_loader": {
                "class": "urban_pipeline.loaders.ImageFolderLoader",
                "source_dir": str(image_dir),
                "limit": 1,
                "output_column": "image",
            },
            "output_csv": str(visual_cues_csv),
            "api_base_url": "fake://vllm",
            "model": "fake-model",
            "n_retries": 1,
        },
        "steps": [
            {
                "name": "select_visual_cues",
                "input_columns": ["image"],
                "template": "{image}",
                "output_column": "visual_cues_json",
                "working_column": False,
                "class": "urban_pipeline.steps.SelectVisualCuesStep",
                "topics_yaml": str(TOPICS_YAML),
                "max_cues": 1,
                "vllm_batch_size": 256,
                "max_tokens": 128,
            }
        ],
    }
    stage1_path = tmp_path / "stage1.json"
    _write_config(stage1_path, stage1)
    _run(stage1_path)

    cues_df = pd.read_csv(visual_cues_csv)
    cues = json.loads(cues_df.loc[0, "visual_cues_json"])
    assert len(cues["cues"]) == 1

    stage2 = {
        "global": {
            "data_loader": {
                "class": "urban_pipeline.loaders.CueCsvLoader",
                "source_csv": str(visual_cues_csv),
                "source_column": "visual_cues_json",
                "output_column": "cue_item",
            },
            "output_csv": str(questions_csv),
            "api_base_url": "fake://vllm",
            "model": "fake-model",
            "n_retries": 1,
        },
        "steps": [
            {
                "name": "generate_question",
                "input_columns": ["cue_item"],
                "template": "{cue_item}",
                "output_column": "question_json",
                "working_column": False,
                "class": "urban_pipeline.steps.GenerateQuestionStep",
                "vllm_batch_size": 256,
                "max_tokens": 128,
            }
        ],
    }
    stage2_path = tmp_path / "stage2.json"
    _write_config(stage2_path, stage2)
    _run(stage2_path)

    questions_df = pd.read_csv(questions_csv)
    question = json.loads(questions_df.loc[0, "question_json"])
    assert question["answer"] == "A"
    assert set(question["choices"]) == {"A", "B", "C", "D"}

    stage3 = {
        "global": {
            "data_loader": {
                "class": "urban_pipeline.loaders.QuestionCsvLoader",
                "source_csv": str(questions_csv),
                "source_column": "question_json",
                "output_column": "question_item",
            },
            "output_csv": str(eval_csv),
            "api_base_url": "fake://vllm",
            "model": "fake-model",
            "n_retries": 1,
        },
        "steps": [
            {
                "name": "answer_with_logprobs",
                "input_columns": ["question_item"],
                "template": "{question_item}",
                "output_column": "model_answer",
                "working_column": False,
                "class": "urban_pipeline.steps.AnswerWithLogprobsStep",
                "vllm_batch_size": 256,
                "top_logprobs": 20,
            },
            {
                "name": "accuracy",
                "input_columns": ["model_answer"],
                "template": "{model_answer}",
                "output_column": "correct",
                "working_column": False,
                "class": "urban_pipeline.steps.CorrectnessStep",
                "aggregation": "mean",
            },
        ],
    }
    stage3_path = tmp_path / "stage3.json"
    _write_config(stage3_path, stage3)
    _run(stage3_path)

    eval_df = pd.read_csv(eval_csv)
    answer = json.loads(eval_df.loc[0, "model_answer"])
    assert answer["prediction"] == "A"
    assert answer["correct"] is True
    assert answer["entropy"] > 0
    assert eval_df.loc[0, "correct"] == 1
    summary = json.loads(Path(str(eval_csv) + ".summary.json").read_text())
    assert summary["accuracy"] == 1.0

