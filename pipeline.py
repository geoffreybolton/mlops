"""
Model promotion orchestration.

This module provides a simple CLI-style function, `promote_if_better()`, which
trains a candidate Iris model, compares it against the current production
model, and promotes it if it meets or exceeds the baseline accuracy.

Key responsibilities:
    - Train a candidate model and write artifacts into `models/candidate`.
    - Compare candidate and production accuracies from their
      `metrics.json` files.
    - Copy promoted artifacts into `models/production` and update
      `models/registry.json`.
"""
import json
from pathlib import Path
from shutil import copy2
from train.train import train_and_evaluate

CANDIDATE_DIR = Path("models/candidate")
PRODUCTION_DIR = Path("models/production")
REGISTRY = Path("models/registry.json")


def _read_metrics(path: Path) -> float:
    """
    Read the accuracy metric from a model directory.

    Expects a `metrics.json` file in `path` containing an "accuracy" field.
    If the file is missing or malformed, returns 0.0 as a safe default.

    Args:
        path:
            Directory containing `metrics.json`.

    Returns:
        float:
            Parsed accuracy value, or 0.0 on error.
    """
    try:
        data = json.loads((path / "metrics.json").read_text())
        return float(data.get("accuracy", 0.0))
    except Exception:
        return 0.0


def _read_registry() -> dict:
    """
    Load the model registry JSON if it exists, or return a default skeleton.

    The registry file tracks the current production version, a version history,
    and per-version metrics.

    Returns:
        dict: Registry structure with keys:
            - "current_version": the latest promoted version string.
            - "history": a list of all promoted version strings in order.
            - "metrics": a mapping from version string to stored metrics
              (currently just accuracy).
    """
    if REGISTRY.exists():
        return json.loads(REGISTRY.read_text())
    return {"current_version": "0.0.0", "history": [], "metrics": {}}


def _write_registry(reg):
    """
    Persist the registry dictionary to `REGISTRY` as pretty-printed JSON.

    Parent directories are created if necessary.

    Args:
        reg:
            Registry data to write.
    """
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(reg, indent=2))


def _bump_patch(v: str) -> str:
    """
    Increment the patch component of a semantic-version-like string.

    Given a version of the form "MAJOR.MINOR.PATCH", this increments PATCH
    by 1. If parsing fails, a conservative default "0.1.0" is returned.

    Examples:
        "0.0.0" becomes "0.0.1"
        "1.2.3" becomes "1.2.4"

    Args:
        v:
            Current version string.

    Returns:
        str:
            New version string with the patch component incremented.
    """
    try:
        major, minor, patch = [int(x) for x in v.split(".")]
        patch += 1
        return f"{major}.{minor}.{patch}"
    except Exception:
        return "0.1.0"


def promote_if_better():
    """
    Train a candidate model and promote it if it matches or exceeds the current
    production model.

    Steps:
        1. Train a candidate model by calling `train_and_evaluate`, which
           writes its artifacts into `CANDIDATE_DIR`.
        2. Read the candidate model's accuracy from
           `CANDIDATE_DIR/metrics.json`.
        3. Read the current production model's accuracy from
           `PRODUCTION_DIR/metrics.json` if that file exists. Otherwise, treat
           the production accuracy as zero.
        4. Decide whether to promote:
            - If the candidate accuracy is at least as high as the production
              accuracy, bump the patch component of the version in the
              registry, copy `model.joblib` and `metrics.json` from the
              candidate directory into the production directory, and update
              `registry.json` with the new current version, version history,
              and per-version metrics.
            - Otherwise, print a message and leave the production model
              unchanged.

    This function is intended to be used as a CI/CD pipeline step.
    """
    # Train candidate
    cand_metrics = train_and_evaluate(str(CANDIDATE_DIR))
    cand_acc = float(cand_metrics["accuracy"])

    # Ensure production dir exists
    PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)

    # Get current production accuracy (if any)
    prod_acc = _read_metrics(PRODUCTION_DIR)

    # Compare and promote
    reg = _read_registry()
    if cand_acc >= prod_acc:
        # Bump version and promote the candidate
        new_version = _bump_patch(reg.get("current_version", "0.0.0"))
        # Copy artifacts from the candidate to the production directory
        copy2(CANDIDATE_DIR / "model.joblib", PRODUCTION_DIR / "model.joblib")
        copy2(CANDIDATE_DIR / "metrics.json", PRODUCTION_DIR / "metrics.json")
        # Update registry with new current version and metrics
        reg["current_version"] = new_version
        reg["history"].append(new_version)
        reg.setdefault("metrics", {})[new_version] = {"accuracy": cand_acc}
        _write_registry(reg)
        print(
            f"Promoted candidate to production, version={new_version} "
            f"accuracy={cand_acc:.4f}")
    else:
        print(
            f"Candidate NOT promoted (candidate_acc={cand_acc:.4f} < "
            f"production_acc={prod_acc:.4f})")


if __name__ == "__main__":
    promote_if_better()
