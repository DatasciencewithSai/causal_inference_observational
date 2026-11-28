"""causal: causal inference for observational data and quasi-experiments."""

from causal.did import diff_in_diff
from causal.event_study import EventStudyResult, event_study
from causal.propensity import (
    ipw_ate,
    ipw_weights,
    propensity_scores,
    standardized_mean_differences,
)
from causal.synthetic_control import SyntheticControlResult, synthetic_control

__all__ = [
    "EventStudyResult",
    "SyntheticControlResult",
    "diff_in_diff",
    "event_study",
    "ipw_ate",
    "ipw_weights",
    "propensity_scores",
    "standardized_mean_differences",
    "synthetic_control",
]

__version__ = "0.1.0"
