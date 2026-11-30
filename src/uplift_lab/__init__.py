"""Uplift Decision Lab: who to target, with which offer, and what it is worth.

Subpackages:

* :mod:`uplift_lab.data` - Hillstrom loader and synthetic data with known effects.
* :mod:`uplift_lab.models` - S/T/X, transformed-outcome and DR meta-learners.
* :mod:`uplift_lab.metrics` - Qini/uplift curves, AUUC, calibration, policy value.
* :mod:`uplift_lab.decision` - constrained targeting, economics, guardrails, test design.
* :mod:`uplift_lab.insights` - interpretable uplift segments.
* :mod:`uplift_lab.report` - executive memo with numeric-consistency checks.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
