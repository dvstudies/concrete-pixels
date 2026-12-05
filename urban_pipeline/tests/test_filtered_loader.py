import json

import pandas as pd

from urban_pipeline.loaders import FilteredQuestionCsvLoader
from urban_pipeline.loaders import MultiAdversaryEntropyFilteredQuestionCsvLoader


def _question(answer: str, question_id: str) -> str:
    return json.dumps(
        {
            "image_path": f"/tmp/{question_id}.jpg",
            "question": f"question {question_id}",
            "choices": {"A": "one", "B": "two", "C": "three", "D": "four"},
            "answer": answer,
        }
    )


def _answer(gold: str, prediction: str, probs: dict[str, float]) -> str:
    return json.dumps(
        {
            "gold": gold,
            "prediction": prediction,
            "correct": prediction == gold,
            "entropy": 1.0,
            "choice_probs": probs,
        }
    )


def _answer_with_entropy(gold: str, prediction: str, entropy: float) -> str:
    return json.dumps(
        {
            "gold": gold,
            "prediction": prediction,
            "correct": prediction == gold,
            "entropy": entropy,
            "choice_probs": {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},
        }
    )


def test_filtered_loader_ranks_by_gold_probability_not_argmax_correctness(tmp_path):
    source_csv = tmp_path / "answers.csv"
    pd.DataFrame(
        [
            {
                "question_item": _question("A", "correct_low_gold_prob"),
                "model_answer": _answer(
                    "A", "A", {"A": 0.10, "B": 0.30, "C": 0.30, "D": 0.30}
                ),
            },
            {
                "question_item": _question("B", "wrong_low_gold_prob"),
                "model_answer": _answer(
                    "B", "C", {"A": 0.30, "B": 0.20, "C": 0.40, "D": 0.10}
                ),
            },
            {
                "question_item": _question("C", "wrong_high_gold_prob"),
                "model_answer": _answer(
                    "C", "D", {"A": 0.02, "B": 0.03, "C": 0.90, "D": 0.05}
                ),
            },
        ]
    ).to_csv(source_csv, index=False)

    loader = FilteredQuestionCsvLoader(
        {
            "source_csv": str(source_csv),
            "output_column": "question_item",
            "accepted_count": 2,
        }
    )

    output = loader.load()

    selected = [json.loads(value) for value in output["question_item"]]
    assert [row["image_path"] for row in selected] == [
        "/tmp/correct_low_gold_prob.jpg",
        "/tmp/wrong_low_gold_prob.jpg",
    ]
    assert selected[0]["text_only_filter"]["text_only_gold_probability"] == 0.10


def test_multi_adversary_entropy_filter_requires_all_entropy_thresholds(tmp_path):
    text_csv = tmp_path / "text.csv"
    lowres_csv = tmp_path / "lowres.csv"
    option_csv = tmp_path / "option.csv"
    rows = [
        {
            "question_item": _question("A", "kept"),
            "text": _answer_with_entropy("A", "B", 1.20),
            "lowres": _answer_with_entropy("A", "C", 1.15),
            "option": _answer_with_entropy("A", "D", 1.30),
        },
        {
            "question_item": _question("B", "rejected"),
            "text": _answer_with_entropy("B", "A", 1.25),
            "lowres": _answer_with_entropy("B", "B", 0.80),
            "option": _answer_with_entropy("B", "C", 1.20),
        },
    ]
    for path, key in [(text_csv, "text"), (lowres_csv, "lowres"), (option_csv, "option")]:
        pd.DataFrame(
            [
                {
                    "question_item": row["question_item"],
                    "model_answer": row[key],
                    "correct": "0",
                }
                for row in rows
            ]
        ).to_csv(path, index=False)

    loader = MultiAdversaryEntropyFilteredQuestionCsvLoader(
        {
            "adversary_csvs": {
                "text_only": str(text_csv),
                "lowres": str(lowres_csv),
                "option_only": str(option_csv),
            },
            "entropy_threshold": 1.10,
            "output_column": "question_item",
        }
    )

    output = loader.load()

    selected = [json.loads(value) for value in output["question_item"]]
    assert len(selected) == 1
    assert selected[0]["question"] == "question kept"
    assert selected[0]["adversary_entropy_filter"]["min_entropy"] == 1.15
    assert set(selected[0]["adversary_entropy_filter"]["adversaries"]) == {
        "text_only",
        "lowres",
        "option_only",
    }
