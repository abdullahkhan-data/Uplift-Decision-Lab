"""Run metadata and lightweight, optional experiment tracking.

Tracking is a small protocol with three backends: ``none`` (default), ``jsonl``
(append-only local file, no dependencies) and ``mlflow`` (the ``[mlflow]`` extra).
The pipeline only ever calls :class:`Tracker` methods, so adding a backend does
not touch modelling code.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

from uplift_lab import __version__

_TRACKED_PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "xgboost")


def git_revision(cwd: Path | None = None) -> dict[str, Any]:
    """Current git commit and whether the working tree is dirty (``unknown`` if unavailable)."""
    git = shutil.which("git")
    if git is None:
        return {"sha": "unknown", "dirty": None}
    try:
        sha = subprocess.run(  # noqa: S603 - fixed argument list, no shell
            [git, "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(  # noqa: S603
            [git, "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return {"sha": "unknown", "dirty": None}
    return {"sha": sha, "dirty": bool(status.strip())}


def package_versions() -> dict[str, str]:
    """Versions of the key numerical dependencies (``not installed`` if missing)."""
    out = {"python": sys.version.split()[0], "uplift-decision-lab": __version__}
    for name in _TRACKED_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def run_metadata(seed: int, config_hash: str, cwd: Path | None = None) -> dict[str, Any]:
    """Metadata recorded with every result file."""
    created = datetime.now(UTC).replace(microsecond=0)
    return {
        "run_id": f"{created.strftime('%Y%m%dT%H%M%SZ')}-{config_hash}",
        "created_utc": created.isoformat(),
        "seed": seed,
        "config_hash": config_hash,
        "git": git_revision(cwd),
        "versions": package_versions(),
        "platform": platform.platform(),
    }


class Tracker(Protocol):
    """Minimal experiment-tracking interface."""

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Record run parameters."""

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Record numeric metrics."""

    def log_artifact(self, path: Path) -> None:
        """Record an output file."""

    def close(self) -> None:
        """Finish the run."""


class NullTracker:
    """Tracker that does nothing (the default)."""

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Ignore parameters."""

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Ignore metrics."""

    def log_artifact(self, path: Path) -> None:
        """Ignore artifacts."""

    def close(self) -> None:
        """Nothing to close."""


class JsonlTracker:
    """Append one JSON line per event to a local file."""

    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, kind: str, payload: Any) -> None:
        record = {"run_id": self.run_id, "event": kind, "payload": payload}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Append a params event."""
        self._write("params", dict(params))

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Append a metrics event."""
        self._write("metrics", dict(metrics))

    def log_artifact(self, path: Path) -> None:
        """Append an artifact event (the path only)."""
        self._write("artifact", str(path))

    def close(self) -> None:
        """Append an end event."""
        self._write("end", None)


class MlflowTracker:  # pragma: no cover - exercised only with the [mlflow] extra and a server
    """Forward events to MLflow (``pip install uplift-decision-lab[mlflow]``)."""

    def __init__(self, uri: str | None, experiment: str, run_name: str) -> None:
        import mlflow

        if uri:
            mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment)
        self._mlflow = mlflow
        self._run = mlflow.start_run(run_name=run_name)

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Log parameters (values stringified by MLflow)."""
        self._mlflow.log_params(dict(params))

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Log metrics."""
        self._mlflow.log_metrics(dict(metrics))

    def log_artifact(self, path: Path) -> None:
        """Upload a file."""
        self._mlflow.log_artifact(str(path))

    def close(self) -> None:
        """End the MLflow run."""
        self._mlflow.end_run()


def make_tracker(backend: str, uri: str | None, *, experiment: str, run_id: str) -> Tracker:
    """Build the configured tracker."""
    if backend == "none":
        return NullTracker()
    if backend == "jsonl":
        return JsonlTracker(Path(uri or "runs/tracking.jsonl"), run_id)
    if backend == "mlflow":  # pragma: no cover - optional dependency
        return MlflowTracker(uri, experiment, run_id)
    raise ValueError(f"unknown tracking backend {backend!r}")


def flatten(prefix: str, value: Any) -> dict[str, Any]:
    """Flatten nested dicts into ``a.b.c`` keys (for tracking params)."""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            out.update(flatten(f"{prefix}.{k}" if prefix else str(k), v))
        return out
    return {prefix: value}
