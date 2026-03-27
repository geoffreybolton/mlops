"""
Iris candidate model training script.

This script trains a `LogisticRegression` classifier on the Iris dataset,
evaluates it on a held-out validation split, and writes a candidate model
artifact and metrics to disk.

The key points in this script include:
    - Loading the Iris dataset from `sklearn.datasets.load_iris`.
    - Creating a stratified train/validation split.
    - Fitting a `LogisticRegression` classifier with a fixed configuration.
    - Computing validation accuracy and assembling a metrics dictionary.
    - Writing `model.joblib` and `metrics.json` into the configured output
      directory.
"""
from pathlib import Path
import json
import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def train_and_evaluate(output_dir: str = "models/candidate") -> dict:
    """
    Train a LogisticRegression on the Iris dataset, evaluate it, and save
    artifacts.

    Steps:
        1. Load the Iris dataset from `sklearn.datasets.load_iris`.
        2. Create a stratified train and validation split.
        3. Fit a `LogisticRegression` classifier.
        4. Compute validation accuracy on the validation split.
        5. Write a joblib artifact in `output_dir` containing the fitted model
           and `iris.target_names` as `model.joblib`.
        6. Write a `metrics.json` file in `output_dir` with the validation
           accuracy.

    Args:
        output_dir:
            Directory in which to store the candidate model artifact and
            metrics. It is created if it doesn't exist.

    Returns:
        Metrics dictionary with an "accuracy" key holding the validation
        accuracy as a floating-point number.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2,
                                                      random_state=42,
                                                      stratify=y)

    clf = LogisticRegression(max_iter=200, multi_class="auto")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)

    artifact = {
        "model": clf,
        "target_names": iris.target_names,
    }
    joblib.dump(artifact, out / "model.joblib")

    metrics = {"accuracy": acc}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    return metrics


if __name__ == "__main__":
    m = train_and_evaluate()
    print("Candidate model metrics:", m)
