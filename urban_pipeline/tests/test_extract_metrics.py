import csv
import json
from pathlib import Path

from scripts.extract_metrics import collect_metrics, extract_metrics


def _write_eval_csv(path: Path) -> None:
    rows = [
        {
            "model_answer": json.dumps(
                {"correct": True, "entropy": 0.2, "prediction": "A", "gold": "A"}
            ),
            "correct": "1",
        },
        {
            "model_answer": json.dumps(
                {"correct": False, "entropy": 1.0, "prediction": "B", "gold": "C"}
            ),
            "correct": "0",
        },
        {
            "model_answer": json.dumps({"error": "timeout", "value": None}),
            "correct": "0",
        },
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model_answer", "correct"])
        writer.writeheader()
        writer.writerows(rows)


def test_extract_metrics_from_evaluation_csv(tmp_path):
    csv_path = tmp_path / "qwen_eval.csv"
    _write_eval_csv(csv_path)

    metrics = extract_metrics(csv_path)

    assert metrics["file"] == str(csv_path)
    assert metrics["rows"] == 3
    assert metrics["valid_rows"] == 2
    assert metrics["error_rows"] == 1
    assert metrics["correct"] == 1
    assert metrics["accuracy"] == 0.5
    assert metrics["mean_entropy"] == 0.6


def test_collect_metrics_recursively_skips_summary_csv(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    eval_csv = run_dir / "qwen_eval.csv"
    summary_csv = run_dir / "model_summary.csv"
    _write_eval_csv(eval_csv)
    summary_csv.write_text("model,accuracy\nx,1.0\n")

    metrics = collect_metrics(tmp_path)

    assert [row["file"] for row in metrics] == [str(eval_csv)]

