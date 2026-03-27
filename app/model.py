"""
Wrapper around trained Iris classifier artifacts.

`IrisModel` is a thin wrapper over a trained scikit-learn pipeline and its
metadata. It loads a serialized model bundle from disk, reads the current
production version from a JSON registry, and exposes the `predict` method,
which returns a species name and its associated probability for a single
feature vector.
"""
import json
import os
import joblib
from pathlib import Path
from typing import Tuple

DEFAULT_MODEL_DIR = Path(os.getenv("MODEL_DIR", "models/production"))
REGISTRY_PATH = Path("models/registry.json")


class IrisModel:
    """
    Thin wrapper over a trained Iris classifier pipeline.

    The model is expected to be a scikit-learn estimator with `predict_proba`
    support, and `target_names` are the class labels corresponding to the
    estimator's output indices.

    Attributes:
        model:
            Fitted scikit-learn estimator (e.g., a pipeline) with
            `predict_proba`.
        target_names:
            Class labels for the Iris species, ordered to align with the
            estimator's output probabilities.
        version:
            Logical model version string, typically read from the registry
            JSON (e.g., "1.2.0").
    """

    def __init__(self, model, target_names, version: str = "0.0.0"):
        self.model = model
        self.target_names = list(target_names)
        self.version = version

    @staticmethod
    def _read_version_from_registry() -> str:
        """
        Read the current production model version from the registry file.

        The registry is a small JSON document at `REGISTRY_PATH` expected to
        contain a "current_version" field. If the file is missing or cannot be
        parsed, a conservative default version "0.0.0" is returned.

        Returns:
            Version string recorded as the current model version in the
            registry, or "0.0.0" if unavailable.
        """
        if REGISTRY_PATH.exists():
            try:
                reg = json.loads(REGISTRY_PATH.read_text())
                return reg.get("current_version", "0.0.0")
            except Exception:
                return "0.0.0"
        return "0.0.0"

    @classmethod
    def load(cls, model_file: Path) -> "IrisModel":
        """
        Load an `IrisModel` instance from a serialized artifact bundle.

        The artifact is expected to be a `joblib` file containing a mapping
        with at least:
            - "model": Fitted scikit-learn estimator (with `predict_proba`).
            - "target_names": Iterable of class label strings.

        The model version is read separately from the registry JSON to decouple
        logical versioning from the underlying artifact filename.

        Args:
            model_file:
                Path to the serialized model artifact.

        Returns:
            Fully initialized `IrisModel` loaded from the artifact bundle.
        """
        artifact = joblib.load(model_file)
        version = cls._read_version_from_registry()
        return cls(artifact["model"], artifact["target_names"], version)

    @classmethod
    def load_default(cls) -> "IrisModel":
        """
        Load the default production model from `DEFAULT_MODEL_DIR`.

        This method looks for `model.joblib` inside `DEFAULT_MODEL_DIR`, which
        can be overridden via the `MODEL_DIR` environment variable. If the file
        is missing, it raises a FileNotFoundError with guidance on how to train
        and promote a model.

        Returns:
            Production `IrisModel` instance loaded from the default model path.

        Raises:
            FileNotFoundError:
                If the expected `model.joblib` file doesn't exist.
        """
        model_file = DEFAULT_MODEL_DIR / "model.joblib"
        if not model_file.exists():
            raise FileNotFoundError(
                f"Could not find production model at {model_file}. "
                "Run `python pipeline.py` first to train and promote a model."
            )
        return cls.load(model_file)

    def predict(self, features: Tuple[float, float, float, float]) -> Tuple[
        str, float]:
        """
        Predict the Iris species and its probability for a single feature
        vector.

        The input is a 4-tuple of floats:
        `(sepal_length, sepal_width, petal_length, petal_width)`.

        The underlying estimator's `predict_proba` is used to obtain class
        probabilities, and the most likely class is mapped to a species name
        using `target_names`.

        Args:
            features:
                Iris measurements for one sample as
                `(sepal_length, sepal_width, petal_length, petal_width)`.

        Returns:
            A `(label, probability)` pair with:
                - `label` is the predicted species name.
                - `probability` is the model-reported probability for that
                  class.
        """
        import numpy as np
        X = np.array([list(features)], dtype=float)
        probs = self.model.predict_proba(X)[0]
        pred_idx = int(probs.argmax())
        return self.target_names[pred_idx], float(probs[pred_idx])
