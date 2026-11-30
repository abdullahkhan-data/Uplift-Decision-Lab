"""FastAPI scoring service for a fitted run.

Endpoints:

* ``GET /health`` - liveness and the model in use.
* ``GET /metadata`` - expected features, treatments and economics.
* ``POST /score`` - per-customer uplift, net value per treatment and the
  next-best action (unconstrained; budgets are applied in batch via the CLI).

The service loads a run directory created by ``uplift fit``. Model files are
pickles: deploy only run directories you produced yourself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from uplift_lab import __version__
from uplift_lab.config import ExperimentConfig
from uplift_lab.decision import TreatmentEconomics, net_values, next_best_action
from uplift_lab.pipeline import CONFIG_FILE, MODELS_FILE, read_json

MAX_BATCH = 10_000


class ScoreRequest(BaseModel):
    """A batch of customers, each a mapping from feature name to value."""

    model_config = ConfigDict(extra="forbid")
    customers: list[dict[str, float]] = Field(min_length=1, max_length=MAX_BATCH)


class CustomerScore(BaseModel):
    """Scores for one customer."""

    uplift: dict[str, float]
    net_value: dict[str, float]
    recommended_action: str


class ScoreResponse(BaseModel):
    """Scores for a batch."""

    model: str
    scores: list[CustomerScore]


def create_app(run_dir: Path | str) -> FastAPI:
    """Build the app for the run in ``run_dir``."""
    run = Path(run_dir)
    cfg = ExperimentConfig.model_validate(read_json(run / CONFIG_FILE))
    stored = joblib.load(run / MODELS_FILE)
    name: str = stored["selected"]
    model = stored["models"][name]
    features = [str(f) for f in getattr(model, "feature_names_in_", [])]
    if not features:
        raise ValueError("the selected model was not fitted on named features")
    arms = list(cfg.decision.economics)
    economics = [
        TreatmentEconomics(a, e.cost_per_contact, e.value_per_unit)
        for a, e in cfg.decision.economics.items()
    ]
    if len(arms) != model.n_treatments_:
        raise ValueError("config economics do not match the model's treatments")

    app = FastAPI(title="Uplift Decision Lab scoring API", version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": name, "version": __version__}

    @app.get("/metadata")
    def metadata() -> dict[str, Any]:
        return {
            "model": name,
            "display_name": model.display_name,
            "features": features,
            "treatments": arms,
            "economics": [e.__dict__ for e in economics],
        }

    @app.post("/score")
    def score(request: ScoreRequest) -> ScoreResponse:
        rows = []
        for i, customer in enumerate(request.customers):
            missing = [f for f in features if f not in customer]
            unknown = [k for k in customer if k not in features]
            if missing or unknown:
                raise HTTPException(
                    status_code=422,
                    detail=f"customer {i}: missing features {missing}, unknown features {unknown}",
                )
            rows.append([customer[f] for f in features])
        X = np.asarray(rows, dtype=np.float64)
        if not np.all(np.isfinite(X)):
            raise HTTPException(status_code=422, detail="feature values must be finite")
        tau = model.predict(X)
        values = net_values(tau, economics)
        actions = next_best_action(values)
        labels = ["no contact", *arms]
        return ScoreResponse(
            model=name,
            scores=[
                CustomerScore(
                    uplift={a: float(tau[i, k]) for k, a in enumerate(arms)},
                    net_value={a: float(values[i, k]) for k, a in enumerate(arms)},
                    recommended_action=labels[int(actions[i])],
                )
                for i in range(len(rows))
            ],
        )

    return app
