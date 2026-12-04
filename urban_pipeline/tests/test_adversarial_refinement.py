import json

from PIL import Image

from urban_pipeline.steps import AdversarialRefinementLoopStep


def _item(question="What blocks the route?", answer="B"):
    return {
        "image_path": "/tmp/refine_test.jpg",
        "image_name": "refine_test.jpg",
        "item_id": "refine_test.jpg::Q1",
        "type": "perception",
        "question": question,
        "choices": {"A": "a", "B": "b", "C": "c", "D": "d"},
        "answer": answer,
        "decidability": "visible",
        "alive": True,
        "gates": {},
    }


class _ScriptedAttackClient:
    """Answers letter attacks from a script; pattern calls always say no match."""

    def __init__(self, letters):
        self.letters = list(letters)
        self.calls = []

    async def chat(self, prompt="", **kwargs):
        self.calls.append(prompt)
        if "shares_skeleton" in prompt:
            return {"choices": [{"message": {"content": '{"shares_skeleton": false, "match_index": null}'}}]}
        letter = self.letters.pop(0) if self.letters else "A"
        return {"choices": [{"message": {"content": f"{letter} | the gold option is the most complete one"}}]}

    async def aclose(self):
        pass


class _RefineClient:
    def __init__(self):
        self.calls = []

    async def chat(self, prompt="", **kwargs):
        self.calls.append(prompt)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "choices": {"A": "x", "B": "y", "C": "z", "D": "w"},
                                "answer": "C",
                                "decidability": "the surface boundary is visible",
                                "distractor_failure_modes": {"A": "f", "B": "f", "D": "f"},
                            }
                        )
                    }
                }
            ]
        }

    async def aclose(self):
        pass


def _step(max_attempts=5):
    step = AdversarialRefinementLoopStep(
        api_base_url="fake://vllm",
        model="m",
        n_retries=1,
        config={"max_attempts": max_attempts, "thinking_budget": 100},
    )
    return step


def _make_image(tmp_path):
    path = tmp_path / "refine_test.jpg"
    Image.new("RGB", (64, 48), (90, 90, 90)).save(path)
    return str(path)


def test_passes_first_round_when_all_gates_lose(tmp_path):
    step = _step()
    item = _item()
    item["image_path"] = _make_image(tmp_path)
    # 3 letter attacks all wrong (gold B, attacker says A)
    step.attack_client = _ScriptedAttackClient(["A", "A", "A"])
    step.client = _RefineClient()
    out = json.loads(step.run_batch([json.dumps(item)])[0])
    assert out["status"] == "passed"
    assert out["refine_attempts"] == 0
    assert step.client.calls == []


def test_refines_then_passes(tmp_path):
    step = _step()
    item = _item()
    item["image_path"] = _make_image(tmp_path)
    # round 1: blind attack correct (B) -> eliminated; rounds 2: all wrong vs new gold C
    step.attack_client = _ScriptedAttackClient(["B", "A", "A", "A", "A", "A"])
    step.client = _RefineClient()
    out = json.loads(step.run_batch([json.dumps(item)])[0])
    assert out["status"] == "passed"
    assert out["refine_attempts"] == 1
    # the stem is frozen: only options/answer may change
    assert out["question"] == "What blocks the route?"
    assert out["choices"] == {"A": "x", "B": "y", "C": "z", "D": "w"}
    assert out["answer"] == "C"
    # the why reached the refiner prompt
    assert "most complete one" in step.client.calls[0]
    assert "What blocks the route?" in step.client.calls[0]


def test_dies_after_max_attempts(tmp_path):
    step = _step(max_attempts=2)
    item = _item()
    item["image_path"] = _make_image(tmp_path)

    class _AlwaysCorrect(_ScriptedAttackClient):
        async def chat(self, prompt="", **kwargs):
            self.calls.append(prompt)
            if "shares_skeleton" in prompt:
                return {"choices": [{"message": {"content": '{"shares_skeleton": false, "match_index": null}'}}]}
            # always picks the current gold: first rounds B, after refine C (options become x/y/z/w)
            letter = "C" if "A. x" in prompt else "B"
            return {"choices": [{"message": {"content": f"{letter} | tell"}}]}

    step.attack_client = _AlwaysCorrect([])
    step.client = _RefineClient()
    out = json.loads(step.run_batch([json.dumps(item)])[0])
    assert out["status"] == "dead"
    assert out["refine_attempts"] == 2
    assert len(out["history"]) == 3  # attack rounds: initial + after each refinement


def test_discarded_items_skip_the_loop(tmp_path):
    step = _step()
    item = _item()
    item["alive"] = False
    step.attack_client = _ScriptedAttackClient(["B"])
    step.client = _RefineClient()
    out = json.loads(step.run_batch([json.dumps(item)])[0])
    assert out["status"] == "discarded"
    assert out["refine_attempts"] == 0
    assert step.attack_client.calls == []
    assert step.client.calls == []


def test_hallucination_gate_discards():
    from urban_pipeline.steps import HallucinationGateStep

    class _HalluClient:
        def __init__(self):
            self.calls = []

        async def chat(self, **kwargs):
            self.calls.append(kwargs)
            return {"choices": [{"message": {"content": '{"hallucinated": true, "reason": "no concrete path visible"}'}}]}

        async def aclose(self):
            pass

    step = HallucinationGateStep(
        api_base_url="fake://vllm", model="m", n_retries=1, config={}
    )
    step.client = _HalluClient()
    out = json.loads(step.run_batch([json.dumps(_item())])[0])
    assert out["alive"] is False
    assert out["gates"]["hallucination_check"]["eliminated"] is True
    assert "concrete path" in out["gates"]["hallucination_check"]["reason"]
    assert step.client.calls[0]["image_path"] == "/tmp/refine_test.jpg"


def test_condition_extract_and_check_two_step():
    from urban_pipeline.steps import (
        HallucinationConditionCheckStep,
        HallucinationConditionExtractStep,
    )

    class _ExtractClient:
        def __init__(self):
            self.calls = []

        async def chat(self, **kwargs):
            self.calls.append(kwargs)
            return {"choices": [{"message": {"content": '{"conditions": ["there is no marked crossing", "a curb separates road and walkway"]}'}}]}

        async def aclose(self):
            pass

    class _CheckClient:
        """Per-condition True/False judge: first condition true, second false."""

        def __init__(self):
            self.calls = []

        async def chat(self, prompt="", **kwargs):
            self.calls.append({"prompt": prompt, **kwargs})
            answer = "True" if "no marked crossing" in prompt else "False"
            other = "False" if answer == "True" else "True"
            return {
                "choices": [
                    {
                        "message": {"content": answer},
                        "logprobs": {
                            "content": [
                                {
                                    "token": answer,
                                    "top_logprobs": [
                                        {"token": answer, "logprob": -0.05},
                                        {"token": other, "logprob": -3.5},
                                    ],
                                }
                            ]
                        },
                    }
                ]
            }

        async def aclose(self):
            pass

    extract = HallucinationConditionExtractStep(api_base_url="fake://vllm", model="m", n_retries=1, config={})
    extract.client = _ExtractClient()
    mid = extract.run_batch([json.dumps(_item())])[0]
    # extraction is text-only: no image must be sent
    assert "image_path" not in extract.client.calls[0] or extract.client.calls[0].get("image_path") is None
    obj = json.loads(mid)
    assert obj["verification_conditions"] == ["there is no marked crossing", "a curb separates road and walkway"]

    check = HallucinationConditionCheckStep(api_base_url="fake://vllm", model="m", n_retries=1, config={})
    check.client = _CheckClient()
    out = json.loads(check.run_batch([mid])[0])
    assert out["alive"] is False
    gate = out["gates"]["hallucination_check"]
    assert gate["eliminated"] is True
    # one judge call PER condition, image attached each time
    assert len(check.client.calls) == 2
    assert all(c["image_path"] == "/tmp/refine_test.jpg" for c in check.client.calls)
    v1, v2 = gate["verdicts"]
    assert v1["verbalized"] == "true" and v1["p_true"] > 0.9 and v1["confident_true"]
    assert v2["verbalized"] == "false" and v2["confident_true"] is False
    assert "curb separates" in gate["failed_conditions"][0]


def test_blurry_gate_skipped_for_cannot_determine(tmp_path):
    step = _step()
    item = _item(answer="B")
    item["type"] = "cannot-determine"
    item["image_path"] = _make_image(tmp_path)
    # only blind + options consume letters: both wrong (A vs gold B) -> passes
    # if blurry ran it would answer B (third letter) and kill the item
    step.attack_client = _ScriptedAttackClient(["A", "A", "B"])
    step.client = _RefineClient()
    out = json.loads(step.run_batch([json.dumps(item)])[0])
    assert out["status"] == "passed"
    blurry = out["history"][0]["attacks"]["blurry_reader"]
    assert blurry["eliminated"] is False
    assert "exempt" in blurry["skipped"]
    # exactly one scripted letter left: blurry was never called
    assert step.attack_client.letters == ["B"]
