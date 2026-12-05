import csv
import json

from urban_pipeline.loaders import AccessibilityJudgedQuestionCsvLoader
from urban_pipeline.steps import AccessibilityRelevanceJudgeStep


class _JudgeClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps(self.response)}}]}

    async def aclose(self):
        pass


def _question():
    return {
        "image_path": "/tmp/scene.jpg",
        "aspect_id": "pathway_infrastructure",
        "aspect": "Pathway Infrastructure",
        "metric": "condition",
        "cue": "A narrow pedestrian path has a broken surface.",
        "accessibility_issue": "Broken pavement creates an uneven pedestrian route.",
        "question_target": "Assess visible path surface condition as an accessibility barrier.",
        "question": "What condition affects the visible pedestrian path?",
        "choices": {"A": "Broken surface", "B": "Fresh paint", "C": "Glass roof", "D": "Wide plaza"},
        "answer": "A",
    }


def test_accessibility_relevance_judge_uses_image_question_and_ontology(tmp_path):
    ontology = tmp_path / "expert.yaml"
    ontology.write_text(
        """
aspects:
  - id: pathway_infrastructure
    aspect: Pathway Infrastructure
    features:
      - {name: width, prompt: Visible path width.}
      - {name: slope, prompt: Visible path slope.}
      - {name: condition, prompt: Visible path condition.}
    rationale: Ensure continuous, safe, accessible paths.
  - id: natural_environment
    aspect: Natural Environment
    features:
      - {name: canopy, prompt: Visible tree canopy.}
    rationale: Integrate nature safely.
"""
    )
    step = AccessibilityRelevanceJudgeStep(
        api_base_url="fake://vllm",
        model="identity",
        n_retries=1,
        config={"aspect_context_yaml": str(ontology)},
    )
    capture = _JudgeClient(
        {
            "relevant": True,
            "accessibility_dimension": "pathway condition",
            "reason": "The question asks about a visible path condition that affects accessibility.",
        }
    )
    step.client = capture

    output = step.run_batch([json.dumps(_question())])
    parsed = json.loads(output[0])

    assert parsed["relevant"] is True
    assert parsed["image_path"] == "/tmp/scene.jpg"
    assert parsed["question"] == "What condition affects the visible pedestrian path?"
    assert capture.calls[0]["image_path"] == "/tmp/scene.jpg"
    assert "Pathway Infrastructure" in capture.calls[0]["prompt"]
    assert "Key metrics for this main domain" in capture.calls[0]["prompt"]
    assert "width" in capture.calls[0]["prompt"]
    assert "slope" in capture.calls[0]["prompt"]
    assert "condition" in capture.calls[0]["prompt"]
    assert "Broken pavement creates an uneven pedestrian route." in capture.calls[0]["prompt"]
    assert "Assess visible path surface condition as an accessibility barrier." in capture.calls[0]["prompt"]
    assert "Ensure continuous, safe, accessible paths." in capture.calls[0]["prompt"]
    assert "canopy" not in capture.calls[0]["prompt"]
    assert "Integrate nature safely" not in capture.calls[0]["prompt"]
    assert "What condition affects" in capture.calls[0]["prompt"]


def test_accessibility_judged_loader_keeps_only_relevant_questions(tmp_path):
    judged = tmp_path / "judged.csv"
    relevant = _question()
    irrelevant = dict(_question())
    irrelevant["question"] = "What color is the car?"

    with judged.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question_item", "accessibility_judge"])
        writer.writeheader()
        writer.writerow(
            {
                "question_item": json.dumps(relevant),
                "accessibility_judge": json.dumps({"relevant": True, "reason": "path condition"}),
            }
        )
        writer.writerow(
            {
                "question_item": json.dumps(irrelevant),
                "accessibility_judge": json.dumps({"relevant": False, "reason": "vehicle color only"}),
            }
        )

    rows = AccessibilityJudgedQuestionCsvLoader(
        {
            "source_csv": str(judged),
            "output_column": "question_item",
        }
    ).load()

    assert len(rows) == 1
    kept = json.loads(rows.loc[0, "question_item"])
    assert kept["question"] == relevant["question"]
    assert kept["accessibility_relevance"]["reason"] == "path condition"
