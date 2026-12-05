#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _load_answer(value: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def extract_metrics(csv_path: str | Path) -> dict[str, Any]:
    path = Path(csv_path)
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    valid_rows = 0
    error_rows = 0
    correct = 0
    entropy_values: list[float] = []
    predictions: dict[str, int] = {}
    gold: dict[str, int] = {}

    for row in rows:
        answer = _load_answer(row.get("model_answer", ""))
        if answer is None:
            continue
        if "error" in answer:
            error_rows += 1
            continue
        valid_rows += 1
        if answer.get("correct") is True:
            correct += 1
        if answer.get("entropy") is not None:
            entropy_values.append(float(answer["entropy"]))
        prediction = str(answer.get("prediction", ""))
        expected = str(answer.get("gold", ""))
        if prediction:
            predictions[prediction] = predictions.get(prediction, 0) + 1
        if expected:
            gold[expected] = gold.get(expected, 0) + 1

    accuracy = correct / valid_rows if valid_rows else None
    return {
        "file": str(path),
        "rows": len(rows),
        "valid_rows": valid_rows,
        "error_rows": error_rows,
        "correct": correct,
        "accuracy": accuracy,
        "mean_entropy": _mean(entropy_values),
        "prediction_distribution": json.dumps(predictions, sort_keys=True),
        "gold_distribution": json.dumps(gold, sort_keys=True),
    }


def collect_metrics(path: str | Path) -> list[dict[str, Any]]:
    root = Path(path)
    if root.is_file():
        candidates = [root]
    else:
        candidates = sorted(root.rglob("*.csv"))

    results = []
    for candidate in candidates:
        if candidate.name == "model_summary.csv":
            continue
        try:
            with candidate.open(newline="") as f:
                fieldnames = csv.DictReader(f).fieldnames or []
        except OSError:
            continue
        if "model_answer" not in fieldnames:
            continue
        results.append(extract_metrics(candidate))
    return results


def write_metrics(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file",
        "rows",
        "valid_rows",
        "error_rows",
        "correct",
        "accuracy",
        "mean_entropy",
        "prediction_distribution",
        "gold_distribution",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="Evaluation CSV file or directory")
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path. Defaults to <path>/aggregated_metrics.csv for directories.",
    )
    args = parser.parse_args()

    source = Path(args.path)
    rows = collect_metrics(source)
    if args.output:
        output = Path(args.output)
    elif source.is_dir():
        output = source / "aggregated_metrics.csv"
    else:
        output = source.with_suffix(source.suffix + ".metrics.csv")
    write_metrics(rows, output)
    print(output)


if __name__ == "__main__":
    main()

