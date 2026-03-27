"""
Iris training, evaluation, and promotion pipeline.

This module provides the `train_and_evaluate` function, which trains a
candidate LogisticRegression model on the Iris dataset, evaluates it on a
held-out test split, compares it against the current production model (if any),
and optionally promotes the candidate when it meets the configured accuracy
thresholds.

Key responsibilities:
    - Load configuration (data split, artifact locations, promotion rules) from
      `config/config.yaml` by default.
    - Train a `LogisticRegression` classifier on the Iris dataset and compute
      accuracy on a test split.
    - Persist candidate model artifacts (model and metrics) under the
      configured `artifacts/` directory.
    - Evaluate the existing production model on the same test split when
      available.
    - Decide whether to promote the candidate based on an absolute accuracy
      threshold and a minimum improvement over the baseline, and copy the
      promoted model to the configured production path.
"""
from __future__ import annotations

import os, shutil
from typing import Tuple

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

from .data import get_iris
from .utils import ensure_dir, save_json, load_yaml, timestamp, resolve_paths

DEFAULT_CONFIG = "config/config.yaml"


def train_and_evaluate(
        config_path: str = DEFAULT_CONFIG,
        artifacts_dir_override: str | None = None,
        write_artifacts: bool = True,
) -> Tuple[LogisticRegression, dict, bool, dict]:
    """
    Train a LogisticRegression on the Iris dataset, evaluate it, and optionally
    promote the candidate model.

    Steps:
        1. Load configuration from `config_path` (YAML).
        2. Resolve candidate artifact and production model paths from the
           configuration (and any override).
        3. Fetch a train/test split of the Iris dataset via `get_iris`.
        4. Train a `LogisticRegression` with hyperparameters from the config
           and compute accuracy on the test split.
        5. Build a metrics dictionary containing accuracy, a timestamp, and the
           test-set size.
        6. If `write_artifacts` is True:
            - Save the candidate model and metrics under the artifacts
              directory.
            - If a production model exists, evaluate it on the same test split
              and compute a baseline accuracy.
            - Decide whether to promote based on an absolute accuracy threshold
              and a minimum improvement over the baseline.
            - If promotion is triggered, copy the candidate model to the
              configured production path and write production metrics.

    Args:
        config_path:
            Path to the YAML config file controlling data split, artifact
            locations, and promotion thresholds.
        artifacts_dir_override:
            Optional override for the directory where artifacts are written.
            When provided, this takes precedence over the directory in the
            config file.
        write_artifacts:
            If False, skip writing any files or promotion logic and simply
            return the trained model, metrics, a promoted flag, and an empty
            `paths` dictionary.

    Returns:
        A 4-tuple `(clf, metrics, promoted, paths)` where:
            - `clf` is the fitted `LogisticRegression` model.
            - `metrics` is a dictionary describing the evaluation, with a
              "metric" key for the metric name, typically "accuracy", an
              "accuracy" entry for the validation accuracy as a floating-point
              number, a "timestamp" entry for the timestamp of this run, and a
              "samples_test" entry for the number of samples in the test split.
            - `promoted` is True if the candidate model was copied to the
              production path and False otherwise.
            - `paths` is a dictionary of relevant filesystem paths, with
              entries such as "model_path" pointing to the candidate model
              artifact, "metrics_path" holding the path to the candidate
              metrics JSON, and "production_model_path" giving the location of
              the final production model when a promotion occurs.
    """
    cfg = load_yaml(config_path)
    artifacts_dir, production_model_path = resolve_paths(
        cfg,
        artifacts_dir_override
    )

    (X_train, y_train), (X_test, y_test), _, _ = get_iris(
        test_size=cfg.get("test_size", 0.2),
        random_state=cfg.get("random_state", 42),
    )

    clf = LogisticRegression(
        max_iter=cfg.get("model", {}).get("max_iter", 200))
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    metrics = {
        "metric": cfg.get("promotion", {}).get("metric", "accuracy"),
        "accuracy": float(acc),
        "timestamp": timestamp(),
        "samples_test": int(len(y_test)),
    }

    paths = {}
    promoted = False

    if write_artifacts:
        # Save the candidate model and its evaluation metrics to disk
        ensure_dir(artifacts_dir)
        model_path = os.path.join(artifacts_dir,
                                  f"model-{metrics['timestamp']}.joblib")
        joblib.dump(clf, model_path)
        metrics_path = os.path.join(artifacts_dir, "metrics.json")
        save_json({**metrics, "model_path": model_path}, metrics_path)
        paths["model_path"] = model_path
        paths["metrics_path"] = metrics_path

        # Evaluate the current production model (if any) on the same test split
        baseline_acc = 0.0
        if os.path.exists(production_model_path):
            prod_clf = joblib.load(production_model_path)
            baseline_acc = accuracy_score(y_test, prod_clf.predict(X_test))

        # Apply the promotion rule: require an absolute accuracy threshold
        # and a minimum improvement over the existing production model
        abs_thr = cfg.get("promotion", {}).get("absolute_threshold", 0.85)
        min_impr = cfg.get("promotion", {}).get("min_improvement", 0.001)
        should_promote = (acc >= abs_thr) and (acc >= baseline_acc + min_impr)
        if should_promote:
            ensure_dir(os.path.dirname(production_model_path))
            shutil.copyfile(model_path, production_model_path)
            save_json(
                {"production_model_path": production_model_path,
                 "accuracy": float(acc),
                 "promoted_at": metrics["timestamp"]},
                os.path.join(os.path.dirname(production_model_path),
                             "production_metrics.json"),
            )
            promoted = True
            paths["production_model_path"] = production_model_path

    return clf, metrics, promoted, paths


if __name__ == "__main__":
    clf, metrics, promoted, paths = train_and_evaluate()
    print(f"Trained model accuracy: {metrics['accuracy']:.3f}")
    if promoted:
        print(f"Promoted to production: {paths.get('production_model_path')}")
    else:
        print("Model not promoted (did not beat threshold/baseline).")
