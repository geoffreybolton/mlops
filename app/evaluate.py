"""
Evaluate a trained Iris classifier and emit validation metrics.

This module loads the Iris dataset, evaluates a saved scikit-learn pipeline
on a fixed validation split, writes the resulting metrics to a JSON file for
CI/CD consumers, and can enforce a minimum accuracy threshold by exiting with
a non-zero status code.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib


def evaluate(model_path: Path, out_path: Path, min_acc: float = 0.9) -> dict:
    """
    Evaluate a saved Iris model pipeline and write accuracy metrics to disk.

    Steps:
        1. Load the Iris dataset as a pandas DataFrame.
        2. Create a stratified validation split.
        3. Load a serialized bundle from `model_path` whose 'pipeline' key
           holds the fitted pipeline
        4. Compute validation accuracy on the validation split.
        5. Write metrics as JSON to `out_path` and print them to stdout.
        6. Raise SystemExit with a non-zero status code if accuracy falls below
           `min_acc`.

    Args:
        model_path:
            Filesystem path to the serialized model bundle (e.g., a
            `joblib` file with {"pipeline": fitted_pipeline}).
        out_path:
            Target path for the metrics JSON output.
        min_acc:
            Minimum acceptable validation accuracy. If the measured accuracy is
            below this threshold, a SystemExit is raised.

    Returns:
        Metrics dictionary, currently:
            - "val_accuracy": Validation accuracy as a float in [0, 1].

    Raises:
        SystemExit:
            If the measured validation accuracy is less than `min_acc`.
    """
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target

    _, X_val, _, y_val = train_test_split(X, y, test_size=0.2, random_state=42,
                                          stratify=y)

    bundle = joblib.load(model_path)
    pipe = bundle["pipeline"]
    y_pred = pipe.predict(X_val)
    acc = accuracy_score(y_val, y_pred)

    metrics = {"val_accuracy": acc}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))

    # Treat models below min_acc as a hard failure so CI can gate on accuracy
    if acc < min_acc:
        raise SystemExit(f"Accuracy {acc:.3f} below threshold {min_acc:.3f}")

    return metrics


def main():
    """
    Command-line entry point for model evaluation.

    Parses CLI arguments and invokes the `evaluate` function with the model
    path, metrics output path, and minimum accuracy threshold.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--out", type=str, default="model/metrics.json")
    parser.add_argument("--min-acc", type=float, default=0.9)
    args = parser.parse_args()

    evaluate(Path(args.model), Path(args.out), args.min_acc)


if __name__ == "__main__":
    main()
