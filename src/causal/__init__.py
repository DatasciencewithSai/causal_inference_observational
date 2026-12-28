"""causal: causal inference for observational data and quasi-experiments."""

from causal.adoption import USER_METHODS, Adoption, analyze_adoption
from causal.counterfactual import METHODS
from causal.did import diff_in_diff, market_diff_in_diff
from causal.doubly_robust import aipw_ate
from causal.impact import CausalImpactResult, causal_impact
from causal.panel import Panel
from causal.propensity import (
    ipw_ate,
    ipw_weights,
    propensity_scores,
    standardized_mean_differences,
)
from causal.rehearsal import Rehearsal, Verdict, analyze, rehearse

__all__ = [
    "METHODS",
    "USER_METHODS",
    "Adoption",
    "CausalImpactResult",
    "Panel",
    "Rehearsal",
    "Verdict",
    "aipw_ate",
    "analyze",
    "analyze_adoption",
    "causal_impact",
    "diff_in_diff",
    "ipw_ate",
    "ipw_weights",
    "market_diff_in_diff",
    "propensity_scores",
    "rehearse",
    "standardized_mean_differences",
]

__version__ = "0.1.0"
