"""Experiment configuration (YAML) validated with pydantic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from uplift_lab.models.base_models import BASE_MODEL_NAMES
from uplift_lab.models.meta import ESTIMATORS


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SyntheticConfig(_Strict):
    """Parameters for :func:`uplift_lab.data.make_synthetic`."""

    n_samples: int = Field(20_000, ge=100)
    n_treatments: int = Field(2, ge=1, le=3)
    outcome: Literal["continuous", "binary", "revenue"] = "revenue"
    assignment: Literal["rct", "confounded"] = "rct"


class DataConfig(_Strict):
    """Which data to use and how to split it."""

    source: Literal["hillstrom", "synthetic"] = "hillstrom"
    outcome: str = "spend"
    outcome_unit: Literal["money", "count"] = "money"
    secondary_outcome: str | None = "conversion"
    test_size: float = Field(0.5, gt=0.0, lt=1.0)
    validation_size: float = Field(0.25, gt=0.0, lt=1.0)
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)
    cache_dir: str | None = None


class EstimatorConfig(_Strict):
    """One estimator to fit and compare."""

    name: str
    base_model: str = "hgb"
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _known(self) -> EstimatorConfig:
        if self.name not in ESTIMATORS:
            raise ValueError(f"unknown estimator {self.name!r}; choose from {sorted(ESTIMATORS)}")
        if self.base_model not in BASE_MODEL_NAMES:
            raise ValueError(f"unknown base model {self.base_model!r}")
        return self


class EvaluationConfig(_Strict):
    """Held-out evaluation settings."""

    n_bootstrap: int = Field(200, ge=10)
    k: float = Field(0.3, gt=0.0, le=1.0)
    n_bins: int = Field(10, ge=2)
    n_folds: int = Field(5, ge=2)


class TreatmentEconomicsConfig(_Strict):
    """Cost and value assumptions per treatment."""

    cost_per_contact: float = Field(ge=0.0)
    value_per_unit: float = Field(1.0, ge=0.0)


class ExclusionConfig(_Strict):
    """A business exclusion rule applied before optimisation."""

    name: str
    column: str
    op: Literal["==", "!=", "<", "<=", ">", ">=", "in", "not in"]
    value: Any


class DecisionConfig(_Strict):
    """Targeting constraints, economics and guardrails."""

    budget: float | None = Field(None, ge=0.0)
    capacity: int | None = Field(None, ge=0)
    method: Literal["greedy", "exact", "auto"] = "auto"
    economics: dict[str, TreatmentEconomicsConfig]
    exclusions: list[ExclusionConfig] = Field(default_factory=list)
    holdout_fraction: float | None = Field(None, gt=0.0, lt=1.0)
    max_holdout_fraction: float = Field(0.2, gt=0.0, lt=1.0)
    fairness_attribute: str | None = None
    fairness_threshold: float = Field(0.8, gt=0.0, le=1.0)
    min_segment_size: int = Field(500, ge=1)
    segment_depth: int = Field(3, ge=1, le=5)
    alpha: float = Field(0.05, gt=0.0, lt=1.0)
    power: float = Field(0.8, gt=0.0, lt=1.0)


class TrackingConfig(_Strict):
    """Optional experiment tracking."""

    backend: Literal["none", "jsonl", "mlflow"] = "none"
    uri: str | None = None


class ExperimentConfig(_Strict):
    """Top-level configuration of a run."""

    name: str
    description: str = ""
    seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    estimators: list[EstimatorConfig]
    primary_estimator: str = "auto"
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    decision: DecisionConfig
    feature_labels: dict[str, str] = Field(default_factory=dict)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)

    @model_validator(mode="after")
    def _consistent(self) -> ExperimentConfig:
        names = [e.name for e in self.estimators]
        if not names:
            raise ValueError("at least one estimator is required")
        if len(set(names)) != len(names):
            raise ValueError("estimator names must be unique")
        if self.primary_estimator != "auto" and self.primary_estimator not in names:
            raise ValueError("primary_estimator must be 'auto' or one of the estimators")
        return self

    def config_hash(self) -> str:
        """Stable short hash of the configuration."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:12]


def load_config(path: str | Path) -> ExperimentConfig:
    """Read and validate a YAML experiment configuration."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return ExperimentConfig.model_validate(raw)
