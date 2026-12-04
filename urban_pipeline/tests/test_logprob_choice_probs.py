import math
import json

from PIL import Image

from urban_pipeline.steps import (
    AnswerWithLogprobsStep,
    LowResolutionAnswerWithLogprobsStep,
    OptionOnlyAnswerWithLogprobsStep,
    _choice_probs_from_response,
)


def test_choice_probs_sum_token_variants_for_same_letter():
    response = {
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {
                            "top_logprobs": [
                                {"token": "A", "logprob": math.log(0.20)},
                                {"token": " A", "logprob": math.log(0.10)},
                                {"token": "B", "logprob": math.log(0.30)},
                                {"token": " C", "logprob": math.log(0.40)},
                            ]
                        }
                    ]
                }
            }
        ]
    }

    probs = _choice_probs_from_response(response)

    assert probs == {
        "A": 0.30000000000000004,
        "B": 0.3,
        "C": 0.4,
        "D": 0.0,
    }


def test_choice_probs_scan_forward_to_first_answer_token_position():
    response = {
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {
                            "top_logprobs": [
                                {"token": "\n", "logprob": math.log(0.6)},
                                {"token": " ", "logprob": math.log(0.4)},
                            ]
                        },
                        {
                            "top_logprobs": [
                                {"token": " A", "logprob": math.log(0.8)},
                                {"token": "B", "logprob": math.log(0.2)},
                            ]
                        },
                    ]
                }
            }
        ]
    }

    probs = _choice_probs_from_response(response)

    assert probs == {"A": 0.8, "B": 0.2, "C": 0.0, "D": 0.0}


class _CaptureClient:
    def __init__(self):
        self.calls = []

    async def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "choices": [
                {
                    "message": {"content": "B"},
                    "logprobs": {
                        "content": [
                            {
                                "top_logprobs": [
                                    {"token": "A", "logprob": math.log(0.1)},
                                    {"token": "B", "logprob": math.log(0.7)},
                                    {"token": "C", "logprob": math.log(0.1)},
                                    {"token": "D", "logprob": math.log(0.1)},
                                ]
                            }
                        ]
                    },
                }
            ]
        }

    async def aclose(self):
        pass


def test_text_only_answer_step_sends_only_question_and_choices():
    step = AnswerWithLogprobsStep(
        api_base_url="fake://vllm",
        model="fake-model",
        n_retries=1,
        config={"use_image": False},
    )
    capture = _CaptureClient()
    step.client = capture
    item = {
        "image_path": "/tmp/secret-image.jpg",
        "question": "Which curb color is visible?",
        "choices": {"A": "blue", "B": "red", "C": "green", "D": "yellow"},
        "answer": "B",
        "cue": "PRIVATE CUE SHOULD NOT LEAK",
        "rationale": "PRIVATE RATIONALE SHOULD NOT LEAK",
    }

    result = step.run_batch([json.dumps(item)])[0]

    assert json.loads(result)["correct"] is True
    assert capture.calls[0]["image_path"] is None
    assert "Which curb color is visible?" in capture.calls[0]["prompt"]
    assert "PRIVATE CUE SHOULD NOT LEAK" not in capture.calls[0]["prompt"]
    assert "PRIVATE RATIONALE SHOULD NOT LEAK" not in capture.calls[0]["prompt"]
    assert "/tmp/secret-image.jpg" not in capture.calls[0]["prompt"]


def test_option_only_answer_step_sends_only_choices():
    step = OptionOnlyAnswerWithLogprobsStep(
        api_base_url="fake://vllm",
        model="fake-model",
        n_retries=1,
        config={},
    )
    capture = _CaptureClient()
    step.client = capture
    item = {
        "image_path": "/tmp/secret-image.jpg",
        "question": "Which curb color is visible?",
        "choices": {"A": "blue", "B": "red", "C": "green", "D": "yellow"},
        "answer": "B",
        "cue": "PRIVATE CUE SHOULD NOT LEAK",
        "rationale": "PRIVATE RATIONALE SHOULD NOT LEAK",
    }

    result = step.run_batch([json.dumps(item)])[0]

    assert json.loads(result)["correct"] is True
    assert capture.calls[0]["image_path"] is None
    assert "Which curb color is visible?" not in capture.calls[0]["prompt"]
    assert "PRIVATE CUE SHOULD NOT LEAK" not in capture.calls[0]["prompt"]
    assert "PRIVATE RATIONALE SHOULD NOT LEAK" not in capture.calls[0]["prompt"]
    assert "/tmp/secret-image.jpg" not in capture.calls[0]["prompt"]
    assert "A. blue" in capture.calls[0]["prompt"]
    assert "B. red" in capture.calls[0]["prompt"]


def test_low_resolution_answer_step_sends_downsampled_upscaled_image(tmp_path):
    image_path = tmp_path / "street.png"
    Image.new("RGB", (16, 8), color=(120, 80, 40)).save(image_path)
    output_dir = tmp_path / "lowres"
    step = LowResolutionAnswerWithLogprobsStep(
        api_base_url="fake://vllm",
        model="fake-model",
        n_retries=1,
        config={"lowres_dir": str(output_dir), "downsample_factor": 8},
    )
    capture = _CaptureClient()
    step.client = capture
    item = {
        "image_path": str(image_path),
        "question": "Which curb color is visible?",
        "choices": {"A": "blue", "B": "red", "C": "green", "D": "yellow"},
        "answer": "B",
    }

    result = step.run_batch([json.dumps(item)])[0]

    payload = json.loads(result)
    lowres_path = output_dir / "street_lowres_x8.png"
    assert payload["correct"] is True
    assert payload["lowres_image_path"] == str(lowres_path)
    assert capture.calls[0]["image_path"] == str(lowres_path)
    with Image.open(lowres_path) as image:
        assert image.size == (16, 8)
