import json

import yaml

from urban_pipeline.steps import SelectVisualCuesStep


class _CueValidationClient:
    def __init__(self):
        self.calls = []

    async def chat(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "cues": [
                                        {
                                            "aspect_id": "unknown",
                                            "aspect": "Unknown",
                                            "cue": "Something visible.",
                                            "grounded": True,
                                        },
                                        {
                                            "aspect_id": "sidewalks",
                                            "aspect": "Sidewalks",
                                            "metric": "condition",
                                            "cue": "A cracked sidewalk is visible.",
                                            "accessibility_issue": "Cracks create an uneven walking surface.",
                                            "question_target": "Assess the visible sidewalk surface condition.",
                                            "grounded": True,
                                        },
                                        {
                                            "aspect_id": "street_pavement",
                                            "aspect": "Street pavement",
                                            "cue": "The road surface is asphalt.",
                                            "grounded": True,
                                        },
                                    ]
                                }
                            )
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": json.dumps({"accepted_indices": [0]})}}]}

    async def aclose(self):
        pass


def _topics_yaml(path):
    path.write_text(
        yaml.safe_dump(
            {
                "aspects": [
                    {
                        "id": "sidewalks",
                        "aspect": "Sidewalks",
                        "category": "Pathway Infrastructure",
                        "domain": "Pedestrian paths",
                        "detectable_elements": ["Are cracks visible?"],
                        "features": [{"name": "condition", "prompt": "Surface condition"}],
                        "rationale": "Ensure continuous, safe paths.",
                    },
                    {
                        "id": "street_pavement",
                        "aspect": "Street pavement",
                        "category": "Vehicular Infrastructure",
                        "domain": "Roadways",
                        "detectable_elements": ["Is the road surface type identifiable?"],
                        "features": [{"name": "surface_type", "prompt": "Dominant road surface"}],
                        "rationale": "Roadway condition.",
                    },
                ]
            }
        )
    )


def test_select_visual_cues_filters_unknown_aspect_ids_and_runs_ontology_validation(tmp_path):
    topics = tmp_path / "topics.yaml"
    ontology = tmp_path / "expert_ontology.md"
    _topics_yaml(topics)
    ontology.write_text("| Main Domain | Elements | Key Metrics |\n|---|---|---|\n| Pathway Infrastructure | Pedestrian Paths | Width, condition |\n")

    step = SelectVisualCuesStep(
        api_base_url="fake://vllm",
        model="identity",
        n_retries=1,
        config={
            "topics_yaml": str(topics),
            "ontology_markdown": str(ontology),
            "validate_ontology": True,
            "max_cues": 3,
        },
    )
    capture = _CueValidationClient()
    step.client = capture

    output = step.run_batch([json.dumps({"image_path": "/tmp/scene.jpg", "image_name": "scene.jpg"})])
    parsed = json.loads(output[0])

    assert [cue["aspect_id"] for cue in parsed["cues"]] == ["sidewalks"]
    assert parsed["cues"][0]["metric"] == "condition"
    assert parsed["cues"][0]["accessibility_issue"] == "Cracks create an uneven walking surface."
    assert parsed["cues"][0]["question_target"] == "Assess the visible sidewalk surface condition."
    assert "Pathway Infrastructure" in capture.calls[0]["prompt"]
    assert "detectable_elements" in capture.calls[0]["prompt"]
    assert capture.calls[1]["image_path"] == "/tmp/scene.jpg"
