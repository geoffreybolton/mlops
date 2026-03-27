"""
Utility helpers for file I/O, configuration, and path resolution.

This module provides helper functions to create directories safely, read and
write JSON and YAML configuration and metrics files, generate UTC timestamps
for artifact names, and resolve artifact and production model paths from
configuration dictionaries.
"""
import os, json, pathlib, datetime, yaml


def ensure_dir(path: str) -> None:
    """Create `path` and any missing parent directories if they don't exist."""
    pathlib.Path(path).mkdir(parents=True, exist_ok=True)


def save_json(d: dict, path: str) -> None:
    """
    Write a dictionary to JSON on disk, creating parent directories if needed
    and formatting with indentation and stable key ordering for readability.
    """
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(d, f, indent=2, sort_keys=True)


def load_json(path: str) -> dict | None:
    """Load and parse a JSON file if it exists; return None otherwise."""
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def load_yaml(path: str) -> dict:
    """Load and parse a YAML configuration file into a dictionary."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def timestamp() -> str:
    """
    Return a compact UTC timestamp string for artifact names in the format
    YYYYMMDD-HHMMSS, e.g., "20251121-145932".
    """
    return datetime.datetime.utcnow().strftime("%Y%m%d-%H%M%S")


def resolve_paths(config: dict, artifacts_dir_override: str | None = None) -> \
        tuple[str, str]:
    """
    Resolve the artifacts directory and production model path from
    configuration.

    The configuration may include an optional `paths` section, e.g.:

        paths:
          artifacts_dir: "artifacts"
          production_model: "artifacts/production/model.joblib"

    If `artifacts_dir_override` is provided, it takes precedence over
    `paths.artifacts_dir`. If `paths.production_model` is omitted, a default
    path is constructed as `<artifacts_dir>/production/model.joblib`.

    Args:
        config:
            Configuration dictionary, typically loaded from YAML.
        artifacts_dir_override:
            Optional override for the artifacts directory; when set, it
            replaces any `paths.artifacts_dir` value from the configuration.

    Returns:
        A pair `(artifacts_dir, production_model_path)` giving the resolved
        artifacts directory and production model path.
    """
    cfg_art_dir = config.get("paths", {}).get("artifacts_dir", "artifacts")
    artifacts_dir = artifacts_dir_override or cfg_art_dir
    prod = config.get("paths", {}).get("production_model", None)
    production_model = prod or os.path.join(artifacts_dir, "production",
                                            "model.joblib")
    return artifacts_dir, production_model
