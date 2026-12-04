import json

import pytest

from urban_pipeline.loaders import RawMcqaItemLoader
from urban_pipeline.steps import (
    BlindReaderGateStep,
    OptionsOnlyGateStep,
    PatternMatcherGateStep,
)

RAW_TEXT = """Q1 [perception]: A person with low vision walks toward the entrance. What blocks the route?
A) A staircase
B) A grass patch
C) A locked gate
D) A hedge
Correct: B
Grounding: a grass patch lies between the sidewalk and the entrance ; no paved path crosses the grass
Decidability: The grass area is clearly visible.
Distractor failure modes: [A: x, C: y, D: z]

Q2 [chained]: An older adult wants to reach the door. Which statement explains the situation?
A) Path clear, handle high
B) Grass crossing and no bench
C) Stairs are faster
D) Sidewalk too narrow
Correct: B
Decidability: Visible.
Distractor failure modes: [A: x, C: y, D: z]
"""


def _item(alive=True, answer="B"):
    return json.dumps(
        {
            "image_path": "/tmp/img.jpg",
            "image_name": "img.jpg",
            "item_id": "img.jpg::Q1",
            "type": "perception",
            "question": "What blocks the route?",
            "choices": {"A": "a", "B": "b", "C": "c", "D": "d"},
            "answer": answer,
            "alive": alive,
            "gates": {},
        }
    )


class _LetterClient:
    def __init__(self, letter="B"):
        self.letter = letter
        self.calls = []

    async def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": self.letter}}]}

    async def aclose(self):
        pass


def _gate(cls, **config):
    step = cls(
        api_base_url="fake://vllm",
        model="m",
        n_retries=1,
        config=config,
    )
    return step


def test_loader_explodes_couples(tmp_path):
    import pandas as pd

    csv = tmp_path / "winners.csv"
    pd.DataFrame(
        {
            "image": [json.dumps({"image_path": "/tmp/a.jpg", "image_name": "a.jpg"})],
            "raw_accessibility_mcqa": [RAW_TEXT],
        }
    ).to_csv(csv, index=False)
    loader = RawMcqaItemLoader(config={"source_csv": str(csv)})
    df = loader.load()
    assert len(df) == 2
    first = json.loads(df["item"][0])
    assert first["answer"] == "B" and first["alive"] is True
    assert first["choices"]["A"] == "A staircase"
    assert first["item_id"] == "a.jpg::Q1"
    assert first["verification_conditions"] == [
        "a grass patch lies between the sidewalk and the entrance",
        "no paved path crosses the grass",
    ]
    second = json.loads(df["item"][1])
    assert second["verification_conditions"] == []


def test_blind_gate_kills_on_correct_answer():
    step = _gate(BlindReaderGateStep)
    step.client = _LetterClient("B")
    out = json.loads(step.run_batch([_item()])[0])
    assert out["alive"] is False
    assert out["gates"]["blind_reader"]["eliminated"] is True
    assert out["gates"]["blind_reader"]["prediction"] == "B"


def test_options_gate_spares_on_wrong_answer():
    step = _gate(OptionsOnlyGateStep)
    step.client = _LetterClient("A")
    out = json.loads(step.run_batch([_item()])[0])
    assert out["alive"] is True
    assert out["gates"]["options_only"]["eliminated"] is False


def test_dead_items_pass_through_without_model_call():
    step = _gate(BlindReaderGateStep)
    step.client = _LetterClient("B")
    out = json.loads(step.run_batch([_item(alive=False)])[0])
    assert out["alive"] is False
    assert step.client.calls == []
    assert "blind_reader" not in out["gates"]


def test_pattern_gate_uses_pool_and_kills_on_match():
    class _MatchClient(_LetterClient):
        async def chat(self, **kwargs):
            self.calls.append(kwargs)
            return {
                "choices": [
                    {"message": {"content": '{"shares_skeleton": true, "match_index": 1}'}}
                ]
            }

    step = _gate(PatternMatcherGateStep)
    step.client = _MatchClient()
    a = json.loads(_item())
    a["question"] = "A wheelchair user wants to enter. What blocks them?"
    b = json.loads(_item())
    b["question"] = "A blind user wants to enter. What blocks them?"
    rows = step.run_batch([json.dumps(a), json.dumps(b)])
    outs = [json.loads(r) for r in rows]
    assert all(o["alive"] is False for o in outs)
    assert outs[0]["gates"]["pattern_matcher"]["matched_stem"] == b["question"]
    # the other stem was shown in the prompt
    assert b["question"] in step.client.calls[0]["prompt"]


def test_loader_min_certainty_filter(tmp_path):
    import pandas as pd

    text = """Q1 [route, DERIVE]: Sure question?
A) a
B) b
C) c
D) d
Correct: A
Grounding: a curb is visible
Certainty: 95
Decidability: clear.
Distractor failure modes: [B: x, C: y, D: z]

Q2 [chained, GIVEN]: Unsure question?
A) a
B) b
C) c
D) d
Correct: B
Grounding: something distant
Certainty: 70
Decidability: unclear.
Distractor failure modes: [A: x, C: y, D: z]
"""
    csv = tmp_path / "w.csv"
    pd.DataFrame(
        {
            "image": [json.dumps({"image_path": "/tmp/a.jpg", "image_name": "a.jpg"})],
            "raw_accessibility_mcqa": [text],
        }
    ).to_csv(csv, index=False)
    loader = RawMcqaItemLoader(config={"source_csv": str(csv), "min_certainty": 90})
    df = loader.load()
    assert len(df) == 1
    only = json.loads(df["item"][0])
    assert only["certainty"] == 95 and only["item_id"] == "a.jpg::Q1"
    # without the filter both survive, certainty stored
    loader_all = RawMcqaItemLoader(config={"source_csv": str(csv)})
    assert len(loader_all.load()) == 2


def test_loader_rejects_step_refs_without_steps_in_stem(tmp_path):
    import pandas as pd

    text = """Q1 [route, DERIVE]: A visitor at the curb heads for the red bus. Which description matches their route?
A) Along the sidewalk past the bench to the bus door
B) Step 2 is blocked by a parked vehicle near the entrance
C) Across the planted strip to the far lane
D) The route is not visible in this photo
Correct: A
Grounding: a bench sits on the sidewalk
Certainty: 95
Decidability: clear.
Distractor failure modes: [B: x, C: y, D: z]

Q2 [route, GIVEN]: A visitor plans: (1) follow the sidewalk past the bench, (2) pass the kiosk, (3) reach the bus door. Which step does the photo contradict?
A) Step 1 — the sidewalk is blocked at the bench
B) Step 2 — there is no kiosk here
C) Step 3 — the bus door faces away
D) No step — the route matches the photo
Correct: B
Grounding: no kiosk is visible along the sidewalk
Certainty: 95
Decidability: clear.
Distractor failure modes: [A: x, C: y, D: z]
"""
    csv = tmp_path / "w.csv"
    pd.DataFrame(
        {
            "image": [json.dumps({"image_path": "/tmp/a.jpg", "image_name": "a.jpg"})],
            "raw_accessibility_mcqa": [text],
        }
    ).to_csv(csv, index=False)
    loader = RawMcqaItemLoader(config={"source_csv": str(csv)})
    df = loader.load()
    # Q1 (DERIVE, option references "Step 2", stem has no steps) is rejected;
    # Q2 (GIVEN, numbered steps in stem) is kept
    assert len(df) == 1
    kept = json.loads(df["item"][0])
    assert kept["item_id"] == "a.jpg::Q2"
