import asyncio
import csv
import json
from pathlib import Path

from urban_pipeline.json_utils import extract_json_object
from urban_pipeline.loaders import CueCsvLoader, QuestionCsvLoader
from urban_pipeline.steps import CorrectnessStep, GenerateQuestionStep
from urban_pipeline.vllm_client import VLLMClient


def test_csv_loaders_skip_empty_and_invalid_json_cells(tmp_path):
    cues_csv = tmp_path / "cues.csv"
    with cues_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["visual_cues_json"])
        writer.writeheader()
        writer.writerow({"visual_cues_json": ""})
        writer.writerow({"visual_cues_json": "not json"})
        writer.writerow(
            {
                "visual_cues_json": json.dumps(
                    {
                        "image_path": "/tmp/image.jpg",
                        "cues": [{"aspect_id": "a", "aspect": "A", "cue": "visible"}],
                    }
                )
            }
        )

    questions_csv = tmp_path / "questions.csv"
    with questions_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question_json"])
        writer.writeheader()
        writer.writerow({"question_json": ""})
        writer.writerow({"question_json": "[]"})
        writer.writerow(
            {
                "question_json": json.dumps(
                    {
                        "image_path": "/tmp/image.jpg",
                        "question": "Q?",
                        "choices": {"A": "a", "B": "b", "C": "c", "D": "d"},
                        "answer": "A",
                    }
                )
            }
        )

    cues = CueCsvLoader(
        {
            "source_csv": str(cues_csv),
            "source_column": "visual_cues_json",
            "output_column": "cue_item",
        }
    ).load()
    questions = QuestionCsvLoader(
        {
            "source_csv": str(questions_csv),
            "source_column": "question_json",
            "output_column": "question_item",
        }
    ).load()

    assert len(cues) == 1
    assert len(questions) == 1


def test_correctness_step_outputs_blank_for_errors_and_malformed_input():
    step = CorrectnessStep(api_base_url="fake://vllm", model="identity", n_retries=1, config={})

    output = step.run_batch(
        [
            json.dumps({"correct": True}),
            json.dumps({"correct": False}),
            json.dumps({"value": None, "error": "timeout"}),
            "not json",
        ]
    )

    assert output == ["1", "0", "", ""]


class _PromptCaptureClient:
    def __init__(self):
        self.calls = []

    async def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "question": "What is visible?",
                                "choices": {"A": "a", "B": "b", "C": "c", "D": "d"},
                                "answer": "A",
                                "rationale": "visible",
                            }
                        )
                    }
                }
            ]
        }

    async def aclose(self):
        pass


def test_generate_question_prompt_excludes_loader_metadata():
    step = GenerateQuestionStep(api_base_url="fake://vllm", model="identity", n_retries=1, config={})
    capture = _PromptCaptureClient()
    step.client = capture
    cue_item = {
        "image_path": "/tmp/filename-with-content.jpg",
        "source_row": 3,
        "cue_index": 2,
        "grounded": True,
        "aspect_id": "sidewalk",
        "aspect": "Sidewalk",
        "cue": "A curb is visible.",
    }

    step.run_batch([json.dumps(cue_item)])

    prompt = capture.calls[0]["prompt"]
    assert "sidewalk" in prompt
    assert "A curb is visible." in prompt
    assert "image_path" not in prompt
    assert "source_row" not in prompt
    assert "cue_index" not in prompt
    assert "filename-with-content" not in prompt


def test_generate_question_prompt_uses_only_matching_domain_metrics(tmp_path):
    topics = tmp_path / "expert.yaml"
    topics.write_text(
        """
aspects:
  - id: vehicular_infrastructure
    aspect: Vehicular Infrastructure
    features:
      - {name: width, prompt: Visible roadway width.}
      - {name: condition, prompt: Visible pavement condition.}
      - {name: occupancy, prompt: Visible parking occupancy.}
    question_targets:
      - Determine whether parking occupancy narrows usable movement space.
    reject_if_only:
      - vehicle color
    rationale: Accommodate diverse transport, ensure safety.
  - id: natural_environment
    aspect: Natural Environment
    features:
      - {name: canopy, prompt: Visible tree canopy.}
    rationale: Integrate nature safely.
"""
    )
    step = GenerateQuestionStep(
        api_base_url="fake://vllm",
        model="identity",
        n_retries=1,
        config={"aspect_context_yaml": str(topics)},
    )
    capture = _PromptCaptureClient()
    step.client = capture
    cue_item = {
        "image_path": "/tmp/scene.jpg",
        "aspect_id": "vehicular_infrastructure",
        "aspect": "Vehicular Infrastructure",
        "cue": "Cars occupy most of the visible roadway edge.",
        "metric": "occupancy",
        "accessibility_issue": "Parked cars narrow the usable roadway edge.",
        "question_target": "Assess whether vehicle occupancy creates a mobility obstruction.",
    }

    step.run_batch([json.dumps(cue_item)])

    prompt = capture.calls[0]["prompt"]
    assert "Parked cars narrow the usable roadway edge." in prompt
    assert "Assess whether vehicle occupancy creates a mobility obstruction." in prompt
    assert "occupancy" in prompt
    assert "Determine whether parking occupancy narrows usable movement space." in prompt
    assert "vehicle color" in prompt
    assert "diagnostic accessibility assessment" in prompt
    assert "Key metrics for this main domain" in prompt
    assert "width" in prompt
    assert "condition" in prompt
    assert "occupancy" in prompt
    assert "Accommodate diverse transport, ensure safety." in prompt
    assert "canopy" not in prompt
    assert "Integrate nature safely" not in prompt


def test_extract_json_object_finds_first_valid_object_with_trailing_prose():
    parsed = extract_json_object('prefix {not json} middle {"ok": true} trailing text')

    assert parsed == {"ok": True}


class _FakeAsyncClient:
    instances = []

    def __init__(self, *args, **kwargs):
        self.posts = []
        self.closed = False
        _FakeAsyncClient.instances.append(self)

    async def post(self, url, json):
        self.posts.append((url, json))
        return _FakeResponse()

    async def aclose(self):
        self.closed = True


class _FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": "A"}}]}


def test_vllm_client_reuses_async_client_and_closes(monkeypatch):
    import urban_pipeline.vllm_client as vllm_client

    _FakeAsyncClient.instances = []
    monkeypatch.setattr(vllm_client.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(vllm_client, "image_data_url_async", _fake_image_data_url_async)
    client = VLLMClient("http://localhost:8000/v1", "model")

    async def run():
        await client.chat("one")
        await client.chat("two", image_path="/tmp/image.jpg")
        await client.aclose()

    asyncio.run(run())

    assert len(_FakeAsyncClient.instances) == 1
    assert len(_FakeAsyncClient.instances[0].posts) == 2
    assert _FakeAsyncClient.instances[0].closed is True


async def _fake_image_data_url_async(path: str, max_side: int | None = None) -> str:
    return f"data:image/jpeg;base64,{Path(path).name}"
