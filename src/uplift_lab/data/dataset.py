"""The :class:`UpliftDataset` container shared by all loaders."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from uplift_lab._types import FloatArray, IntArray
from uplift_lab._validation import check_random_state


@dataclass(frozen=True)
class UpliftDataset:
    """A randomised (or observational) marketing experiment in model-ready form.

    Attributes:
        X: Feature frame (numeric, one-hot encoded), one row per customer.
        treatment: Arm index per customer: ``0`` is control, ``1..K`` are treatments.
        outcomes: Mapping from outcome name (e.g. ``"spend"``) to a float vector.
        treatment_names: Human-readable arm names; ``treatment_names[0]`` is control.
        segments: Raw categorical attributes kept for reporting, fairness checks and
            exclusion rules (not used as model features unless also in ``X``).
        true_effects: Ground-truth CATE per outcome, shape ``(n, K)``. Only known for
            synthetic data.
        true_mean_outcomes: Ground-truth ``E[Y | X, T=k]`` per outcome, shape
            ``(n, K + 1)``. Only known for synthetic data.
        propensity: Known assignment probabilities, shape ``(n, K + 1)``, if any.
        name: Short identifier used in reports.
        source: Citation or description of the data source.
        checksum: SHA-256 of the raw file the dataset was built from, if any.
    """

    X: pd.DataFrame
    treatment: IntArray
    outcomes: dict[str, FloatArray]
    treatment_names: tuple[str, ...]
    segments: pd.DataFrame = field(default_factory=pd.DataFrame)
    true_effects: dict[str, FloatArray] | None = None
    true_mean_outcomes: dict[str, FloatArray] | None = None
    propensity: FloatArray | None = None
    name: str = "dataset"
    source: str = ""
    checksum: str | None = None

    def __post_init__(self) -> None:
        n = len(self.X)
        if self.treatment.shape != (n,):
            raise ValueError("treatment must have one entry per row of X")
        for key, values in self.outcomes.items():
            if values.shape != (n,):
                raise ValueError(f"outcome {key!r} must have one entry per row of X")
        if len(self.segments) not in (0, n):
            raise ValueError("segments must be empty or have one row per row of X")
        k = int(self.treatment.max()) if n else 0
        if len(self.treatment_names) != k + 1:
            raise ValueError(
                f"expected {k + 1} treatment names (control first), got {len(self.treatment_names)}"
            )

    @property
    def n_samples(self) -> int:
        """Number of customers."""
        return len(self.X)

    @property
    def n_treatments(self) -> int:
        """Number of active (non-control) treatments ``K``."""
        return len(self.treatment_names) - 1

    @property
    def feature_names(self) -> list[str]:
        """Model feature names."""
        return [str(c) for c in self.X.columns]

    def outcome(self, name: str) -> FloatArray:
        """Return the outcome vector ``name`` with a helpful error if it is missing."""
        try:
            return self.outcomes[name]
        except KeyError as exc:
            raise KeyError(f"unknown outcome {name!r}; available: {sorted(self.outcomes)}") from exc

    def subset(self, index: IntArray) -> UpliftDataset:
        """Return the rows ``index`` as a new dataset (positional indexing)."""
        idx = np.asarray(index, dtype=np.int64)

        def take(d: dict[str, FloatArray] | None) -> dict[str, FloatArray] | None:
            return None if d is None else {k: v[idx] for k, v in d.items()}

        return UpliftDataset(
            X=self.X.iloc[idx].reset_index(drop=True),
            treatment=self.treatment[idx],
            outcomes={k: v[idx] for k, v in self.outcomes.items()},
            treatment_names=self.treatment_names,
            segments=(
                self.segments.iloc[idx].reset_index(drop=True)
                if len(self.segments)
                else self.segments
            ),
            true_effects=take(self.true_effects),
            true_mean_outcomes=take(self.true_mean_outcomes),
            propensity=None if self.propensity is None else self.propensity[idx],
            name=self.name,
            source=self.source,
            checksum=self.checksum,
        )

    def train_test_split(
        self, test_size: float = 0.5, seed: int | None = 0
    ) -> tuple[UpliftDataset, UpliftDataset]:
        """Split stratified by treatment arm so every arm keeps its share."""
        if not 0.0 < test_size < 1.0:
            raise ValueError("test_size must be in (0, 1)")
        rng = check_random_state(seed)
        train_parts: list[IntArray] = []
        test_parts: list[IntArray] = []
        for arm in np.unique(self.treatment):
            members = np.flatnonzero(self.treatment == arm)
            rng.shuffle(members)
            n_test = round(len(members) * test_size)
            test_parts.append(members[:n_test])
            train_parts.append(members[n_test:])
        train = np.sort(np.concatenate(train_parts))
        test = np.sort(np.concatenate(test_parts))
        return self.subset(train), self.subset(test)

    def summary(self) -> dict[str, object]:
        """Per-arm sample sizes and outcome means (a quick randomisation check)."""
        arms: list[dict[str, object]] = []
        for k, arm_name in enumerate(self.treatment_names):
            mask = self.treatment == k
            arms.append(
                {
                    "arm": arm_name,
                    "n": int(mask.sum()),
                    **{f"mean_{o}": float(v[mask].mean()) for o, v in self.outcomes.items()},
                }
            )
        return {"name": self.name, "n_samples": self.n_samples, "arms": arms}
