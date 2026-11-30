"""Interpretable uplift segments phrased for business users.

A shallow regression tree is fitted to the uplift model's predictions on the
training data ("distillation"), so each leaf is a short, readable rule. Each
segment's effect is then *re-measured* on held-out data as a plain difference in
means between treated and control customers in that leaf, so the reported numbers
do not depend on the model being right.

Segments are labelled with the classic uplift taxonomy:

* Persuadables - the held-out effect is significantly positive.
* Sleeping dogs - the held-out effect is significantly negative: do not contact.
* Uncertain - the interval includes zero.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from uplift_lab._types import ArrayLike, FloatArray, IntArray
from uplift_lab._validation import as_float_vector, as_treatment_vector


@dataclass(frozen=True)
class Condition:
    """``lower < feature <= upper`` (either bound may be open)."""

    feature: str
    lower: float | None
    upper: float | None


@dataclass(frozen=True)
class Segment:
    """One leaf of the uplift tree with its held-out effect."""

    segment_id: int
    rule: str
    conditions: list[Condition]
    n_train: int
    n_eval: int
    share: float
    predicted_uplift: float
    observed_uplift: float
    lower: float
    upper: float
    label: str

    def to_dict(self) -> dict[str, object]:
        """JSON-friendly representation."""
        d = asdict(self)
        d["conditions"] = [asdict(c) for c in self.conditions]
        return d


def _is_binary(values: FloatArray) -> bool:
    return bool(np.isin(np.unique(values), [0.0, 1.0]).all())


def _fmt(x: float) -> str:
    """Readable threshold: 0 decimals from 100, 1 from 1, otherwise 2 (no "-0")."""
    decimals = 0 if abs(x) >= 100 else 1 if abs(x) >= 1 else 2
    text = f"{x:,.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "0") else text


def describe_condition(cond: Condition, label: str, binary: bool) -> str:
    """Phrase one condition in plain language."""
    if binary:
        if cond.lower is not None and cond.lower >= 0.0:
            return label
        return f"not {label}"
    if cond.lower is not None and cond.upper is not None:
        return f"{label} between {_fmt(cond.lower)} and {_fmt(cond.upper)}"
    if cond.upper is not None:
        return f"{label} at most {_fmt(cond.upper)}"
    return f"{label} above {_fmt(cond.lower or 0.0)}"


def _leaf_conditions(tree: DecisionTreeRegressor, names: list[str]) -> dict[int, list[Condition]]:
    t = tree.tree_
    out: dict[int, list[Condition]] = {}

    def walk(node: int, bounds: dict[str, tuple[float | None, float | None]]) -> None:
        left, right = int(t.children_left[node]), int(t.children_right[node])
        if left == right:  # leaf
            out[node] = [Condition(f, lo, hi) for f, (lo, hi) in bounds.items()]
            return
        name = names[int(t.feature[node])]
        thr = float(t.threshold[node])
        lo, hi = bounds.get(name, (None, None))
        walk(left, {**bounds, name: (lo, thr if hi is None else min(hi, thr))})
        walk(right, {**bounds, name: (thr if lo is None else max(lo, thr), hi)})

    walk(0, {})
    return out


def _label(lower: float, upper: float) -> str:
    if lower > 0:
        return "Persuadables"
    if upper < 0:
        return "Sleeping dogs"
    return "Uncertain"


def uplift_segments(
    X_train: pd.DataFrame,
    predicted_train: ArrayLike,
    X_eval: pd.DataFrame,
    y_eval: ArrayLike,
    treated_eval: ArrayLike,
    *,
    max_depth: int = 3,
    min_segment_size: int = 500,
    feature_labels: Mapping[str, str] | None = None,
    z: float = 1.959964,
    random_state: int | None = 0,
) -> list[Segment]:
    """Fit a shallow uplift tree and measure each leaf on held-out data.

    Args:
        X_train: Training features used to fit the tree.
        predicted_train: The uplift model's predictions on ``X_train`` for one
            treatment (or any per-customer score to explain).
        X_eval: Held-out features.
        y_eval: Held-out outcomes.
        treated_eval: Held-out binary treatment indicator (``1`` treated,
            ``0`` control) for the same treatment.
        max_depth: Tree depth (at most ``2 ** max_depth`` segments).
        min_segment_size: Minimum training customers per segment (a guardrail
            against acting on tiny, noisy groups).
        feature_labels: Business-friendly names for features.
        z: Normal quantile for the intervals.
        random_state: Seed for the tree.

    Returns:
        Segments sorted by held-out uplift, highest first.
    """
    pred = as_float_vector(predicted_train, name="predicted_train")
    y = as_float_vector(y_eval, name="y_eval")
    w = as_treatment_vector(treated_eval, name="treated_eval")
    if len(pred) != len(X_train) or len(y) != len(X_eval) or len(w) != len(X_eval):
        raise ValueError("inputs have inconsistent lengths")
    if w.max(initial=0) > 1:
        raise ValueError("treated_eval must be binary")
    if min_segment_size < 1 or min_segment_size * 2 > len(X_train):
        raise ValueError("min_segment_size must be between 1 and half the training size")
    if list(X_train.columns) != list(X_eval.columns):
        raise ValueError("X_train and X_eval must have the same columns")
    names = [str(c) for c in X_train.columns]
    labels = dict(feature_labels or {})
    tree = DecisionTreeRegressor(
        max_depth=max_depth, min_samples_leaf=min_segment_size, random_state=random_state
    ).fit(X_train.to_numpy(dtype=float), pred)
    conditions = _leaf_conditions(tree, names)
    leaf_train: IntArray = tree.apply(X_train.to_numpy(dtype=float))
    leaf_eval: IntArray = tree.apply(X_eval.to_numpy(dtype=float))
    binary = {n: _is_binary(X_train[n].to_numpy(dtype=float)) for n in names}

    segments: list[Segment] = []
    for leaf, conds in conditions.items():
        in_eval = leaf_eval == leaf
        yt = y[in_eval & (w == 1)]
        yc = y[in_eval & (w == 0)]
        if len(yt) < 2 or len(yc) < 2:
            observed, se = float("nan"), float("nan")
        else:
            observed = float(yt.mean() - yc.mean())
            se = float(np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc)))
        lower, upper = observed - z * se, observed + z * se
        ordered = sorted(conds, key=lambda c: names.index(c.feature))
        phrases = [
            describe_condition(c, labels.get(c.feature, c.feature), binary[c.feature])
            for c in ordered
        ]
        segments.append(
            Segment(
                segment_id=int(leaf),
                rule=" and ".join(phrases) if phrases else "all customers",
                conditions=ordered,
                n_train=int((leaf_train == leaf).sum()),
                n_eval=int(in_eval.sum()),
                share=float(in_eval.mean()),
                predicted_uplift=float(tree.tree_.value[leaf].ravel()[0]),
                observed_uplift=observed,
                lower=lower,
                upper=upper,
                label=_label(lower, upper) if np.isfinite(observed) else "Uncertain",
            )
        )
    segments.sort(key=lambda s: -s.observed_uplift if np.isfinite(s.observed_uplift) else np.inf)
    return segments
