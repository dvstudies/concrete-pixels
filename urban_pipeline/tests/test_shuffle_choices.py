import json

from urban_pipeline.steps import ShuffleChoicesStep


def _question(row: int) -> str:
    return json.dumps(
        {
            "image_path": f"/tmp/{row}.jpg",
            "question": f"Question {row}?",
            "choices": {
                "A": f"correct {row}",
                "B": f"distractor b {row}",
                "C": f"distractor c {row}",
                "D": f"distractor d {row}",
            },
            "answer": "A",
        }
    )


def test_shuffle_choices_remaps_gold_label_and_balances_positions():
    step = ShuffleChoicesStep(
        api_base_url="fake://vllm",
        model="identity",
        n_retries=1,
        config={"seed": 0},
    )

    rows = [json.loads(value) for value in step.run_batch([_question(i) for i in range(4)])]

    assert [row["answer"] for row in rows] == ["A", "B", "C", "D"]
    for index, row in enumerate(rows):
        assert row["choices"][row["answer"]] == f"correct {index}"
        assert set(row["choices"]) == {"A", "B", "C", "D"}
        assert row["choice_shuffle"]["old_answer"] == "A"
        assert row["choice_shuffle"]["new_answer"] == row["answer"]
