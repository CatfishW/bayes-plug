"""BayesPlug: Loss-Agnostic Compute & Credit Plug-In for RLVR and Prompt Evolution."""
from bayes_plug.advantages import AdvantageResult, LengthDualController, compute_advantages
from bayes_plug.allocator import (
    allocation_entropy,
    plan_wave1_allocation,
    plan_wave2_allocation,
    waterfill_allocate,
)
from bayes_plug.cbrr import CBRRRouter, CandidateCalibrationRow, ContextRoutingDecision
from bayes_plug.config import (
    AllocatorMode,
    BaselineMode,
    BayesPlugConfig,
    CBRRConfig,
    HostLossMode,
    LengthDualConfig,
)
from bayes_plug.dspy_router import CBRRModule, GEPACandidate, extract_pareto_frontier
from bayes_plug.features import OnlineFeaturePrior, extract_prompt_features
from bayes_plug.frontier_cache import VerifiedFrontierCache, VerifiedTrajectory
from bayes_plug.posterior import (
    HierarchicalBayesTracker,
    PosteriorSnapshot,
    PromptPosterior,
    beta_epistemic_variance,
    beta_mean,
    expected_bernoulli_variance,
)
from bayes_plug.token_credit import (
    combine_with_asymmetric_entropy_torch,
    compute_contrastive_token_weights,
)

__all__ = [
    "AdvantageResult",
    "AllocatorMode",
    "BaselineMode",
    "BayesPlugConfig",
    "CBRRConfig",
    "CBRRModule",
    "CBRRRouter",
    "CandidateCalibrationRow",
    "ContextRoutingDecision",
    "GEPACandidate",
    "HierarchicalBayesTracker",
    "HostLossMode",
    "LengthDualConfig",
    "LengthDualController",
    "OnlineFeaturePrior",
    "PosteriorSnapshot",
    "PromptPosterior",
    "VerifiedFrontierCache",
    "VerifiedTrajectory",
    "allocation_entropy",
    "beta_epistemic_variance",
    "beta_mean",
    "combine_with_asymmetric_entropy_torch",
    "compute_advantages",
    "compute_contrastive_token_weights",
    "expected_bernoulli_variance",
    "extract_pareto_frontier",
    "extract_prompt_features",
    "plan_wave1_allocation",
    "plan_wave2_allocation",
    "waterfill_allocate",
]
