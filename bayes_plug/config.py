"""Configuration dataclasses for BayesPlug (train-time RLVR & test-time CBRR)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


BaselineMode = Literal[
    "cloo",           # Bayes-Optimal Conjugate Leave-One-Out (Ours)
    "lw_cloo",        # Length-Weighted CLOO (Ours, Greensmith-optimal)
    "volt_v1",        # Pure frozen hierarchical posterior mean (no LOO)
    "spo",            # Single-stream Policy Optimization (ICLR 2026)
    "ebpo",           # Empirical Bayes shrinkage to global online mean (2026)
    "james_stein",    # Leave-one-out James-Stein shrinkage toward batch mean
    "grpo",           # Group mean + group std normalization
    "dr_grpo",        # Group mean, no std normalization
    "rloo",           # Leave-one-out within-group mean
    "opo",            # Within-group length-weighted mean
]

AllocatorMode = Literal[
    "bayes_frontier", # Single-call GPU-saturated Posterior Frontier + Water-Filling (v2, 2x faster wall-clock!)
    "bayes_two_wave", # 2-Wave Martingale Variance-Optimal Allocation
    "bayes_single",   # Single-wave posterior Neyman allocation
    "uniform",        # Standard fixed group size k (GRPO / Dr.GRPO / GSPO)
    "dapo_dynamic",   # DAPO dynamic rejection-resampling (discards all-0/all-1)
    "duet",           # DUET-style cost-weighted Neyman with k>=2 group mean
    "vigor",          # VIGOR-style 2-wave progressive variance-guided (pooled mean)
]

HostLossMode = Literal[
    "grpo",           # Clipped surrogate, per-sequence length norm
    "dr_grpo",        # Clipped surrogate, constant length norm, no std
    "dapo",           # Clip-Higher (0.2/0.28), token-level PG loss
    "gspo",           # Sequence-level geometric-mean IS ratio & tight clipping
    "cispo",          # MiniMax-M1: detached clipped IS weight * A * log pi
    "sapo",           # Soft Adaptive Policy Optimization (smooth gate)
    "luspo",          # Length-Unbiased Sequence Policy Optimization (2602.05261)
]


@dataclass
class LengthDualConfig:
    """Success-conditioned Lagrangian length controller with grace length."""
    enabled: bool = False
    target_length: float = 220.0
    grace_length: float = 96.0         # Never penalize crisp correct solutions shorter than grace_length
    max_length: float = 384.0
    initial_multiplier: float = 0.20   # Immediate gentle conciseness preference on verbose correct answers
    max_multiplier: float = 0.35
    step_size: float = 0.04


@dataclass
class BayesPlugConfig:
    """Core configuration for BayesPlug RLVR advantage & allocation plug-in."""

    # --- Advantage & Baseline ---
    baseline_mode: BaselineMode = "cloo"
    prior_strength: float = 2.0
    auto_empirical_bayes_m0: bool = True
    m0_min: float = 0.5
    m0_max: float = 8.0

    # --- 3-Tier Hierarchical + Feature Prior ---
    use_feature_prior: bool = True
    feature_l2: float = 4.0
    feature_lr: float = 0.25
    feature_warmup_obs: int = 16
    use_task_hierarchy: bool = True
    task_prior_strength: float = 4.0

    # --- KL-Adaptive Non-Stationary Forgetting ---
    kl_adaptive_forgetting: bool = True
    kl_beta: float = 8.0
    base_discount: float = 0.96
    min_discount: float = 0.50
    max_discount: float = 0.995
    length_ema_decay: float = 0.90
    default_length: float = 256.0

    # --- Length-Weighted CLOO (when baseline_mode == "lw_cloo") ---
    lw_clip_min: float = 0.4
    lw_clip_max: float = 2.5

    # --- Advantage calibration & multi-regime shaping (BayesPlug v6 SOTA) ---
    global_adv_norm: bool = True
    all_zero_scale: float = 0.65         # Asymmetric trust damping on all-0 groups (prevents negative drift)
    mixed_group_boost: float = 1.50      # Amplify highest-SNR same-prompt mixed counterfactual groups
    all_one_efficiency_weight: float = 0.40  # Turn all-1 easy groups into automatic conciseness compression!
    kl_target: float = 0.0025            # Adaptive KL-targeted LR/step controller (auto-tunes Dr.GRPO/DAPO/GSPO/GRPO!)
    kl_gain_min: float = 0.50
    kl_gain_max: float = 2.50
    adv_clip: float = 5.0

    # --- Allocation ---
    allocator_mode: AllocatorMode = "bayes_frontier"
    frontier_revisit_frac: float = 0.15  # Anti-memorization: at most 15% revisit, strictly cooldown-gated & unsolved-only
    frontier_cooldown_steps: int = 4     # Minimum steps before a frontier prompt can be revisited
    length_cost_exponent: float = 0.25   # 0.0 token-level (VOLT), 0.5 sequence-level (DUET/GSPO)
    wave1_fraction: float = 0.45       # Fraction of rollout budget spent in Wave 1 probes
    wave1_k_default: int = 2           # Default probe count per prompt in Wave 1 (1 or 2)
    wave1_allow_k1: bool = True        # Allow k1=1 for low-uncertainty prompts in Wave 1
    k_min: int = 0
    k_max: int = 8
    floor_fraction: float = 0.15       # Exploration floor for least-recently-sampled prompts
    uncertainty_bonus: float = 0.08    # Epistemic exploration bonus sqrt(Var(p_i))

    # --- Length shaping ---
    length_dual: LengthDualConfig = field(default_factory=LengthDualConfig)

    # --- Token-Level Credit (CDEC: Contrastive Divergence + Asymmetric Entropy Credit) ---
    use_token_credit: bool = True
    contrastive_strength: float = 0.50     # Strength of intra-group contrastive token lift (0 disables)
    shared_prefix_discount: float = 0.35   # Weight multiplier on tokens shared identically across win/loss prefix
    entropy_pos_strength: float = 0.40     # On A > 0: boost high-entropy winning fork tokens
    entropy_neg_strength: float = 0.40     # On A < 0: target overconfident (low-entropy) errors, shield forks
    token_weight_min: float = 0.25         # Stability floor for normalized per-token weights
    token_weight_max: float = 2.50         # Stability ceiling for normalized per-token weights

    # --- Experience-Level Rescue (VFC: Verified Frontier Cache) ---
    # Default: pure on-policy VFC-Anchor (vfc_max_replays_per_step=0) uses cached verified
    # trajectories strictly as zero-cost positive contrastive anchors for CDEC on all-0 regressions
    # (zero off-policy KL spikes; 100% Theorem 1 on-policy unbiasedness!).
    use_frontier_cache: bool = True
    vfc_max_age_steps: int = 25            # Evict stale verified trajectories after N steps
    vfc_replay_weight: float = 0.50        # Weight scaling if off-policy replay is explicitly enabled
    vfc_max_replays_per_step: int = 0      # 0 = pure on-policy contrastive anchor (BayesPlug v3!)

    @classmethod
    def for_host_loss(cls, host_loss: HostLossMode, **overrides) -> "BayesPlugConfig":
        """Loss-aware defaults tailored to GRPO, Dr. GRPO, DAPO, or GSPO."""
        defaults: dict = {}
        if host_loss == "gspo":
            # Sequence-level IS divides out per-token score norm growth -> cost exponent 0.5
            defaults["length_cost_exponent"] = 0.5
        else:
            defaults["length_cost_exponent"] = 0.25
        defaults.update(overrides)
        return cls(**defaults)


@dataclass
class CBRRConfig:
    """Configuration for CBRR-Plug (Conservative Bayesian Risk-Controlled Router)."""

    anchor_name: str = "direct_answer"
    risk_alpha: float = 0.15           # Require P(utility_gain > 0 | cal) >= 1 - risk_alpha
    min_net_wins: int = 1              # Require at least this many paired wins - losses
    token_cost_weight: float = 0.0     # Accuracy-equivalent penalty per 1,000 extra tokens
    prior_strength: float = 2.0        # Hierarchical Dirichlet/Beta prior strength
    use_cluster_routing: bool = True   # Fall back to feature/embedding clustering when task_id absent
    num_clusters: int = 6              # Number of unsupervised clusters when task_id absent
    mc_samples: int = 4000             # Posterior simulation draws for paired utility test
    seed: int = 42
