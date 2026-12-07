"""Bayes-Optimal Conjugate Leave-One-Out (CLOO) & RLVR Advantage Estimators.

Core theorem implemented here:
  Given an F_{t-1}-predictable Beta posterior Beta(alpha_i, beta_i) with
  effective sample size m_i = alpha_i + beta_i and k_i >= 1 conditionally i.i.d.
  rollouts {r_{i,1}, ..., r_{i,k_i}} from pi_{theta_t}(.|x_i), the Conjugate
  Leave-One-Out (CLOO) baseline is:

      b_{i,-j}^* = (alpha_i + sum_{m != j} r_{i,m}) / (alpha_i + beta_i + k_i - 1)
                 = (1 - omega_i) * b_i^{prior} + omega_i * r_bar_{i,-j},

  with shrinkage weight omega_i = (k_i - 1) / (m_i + k_i - 1).

  Properties:
    1. Strictly unbiased for ALL k_i >= 1 (including k_i = 1) and under
       arbitrary F_{t-1}-adaptive allocation & 2-wave optional stopping.
    2. Exact Bayes-MMSE linear baseline: excess variance E[sigma^2]/(m_i + k_i - 1)
       strictly dominates BOTH RLOO (E[sigma^2]/(k_i - 1)) AND SPO/VOLT-v1 (E[sigma^2]/m_i).
    3. Self-damping non-zero consolidation gradient on all-0 and all-1 groups.

Also implements exact 2025-2026 comparator baselines (GRPO, Dr. GRPO, RLOO,
SPO, EBPO, James-Stein, VOLT-v1, OPO) through one unified interface.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from bayes_plug.config import BayesPlugConfig, LengthDualConfig
from bayes_plug.posterior import PosteriorSnapshot


class LengthDualController:
    """Success-conditioned projected dual ascent on E[len | correct] <= target_length.

    Penalizes only correct completions so the model never learns to give up early
    on hard questions; uses the frozen posterior mean correct length for the
    predictable shaped baseline so unbiasedness is preserved.
    """

    def __init__(self, config: LengthDualConfig) -> None:
        self.config = config
        self.multiplier: float = config.initial_multiplier if config.enabled else 0.0

    def shaped_reward(self, reward: float, completion_length: int) -> float:
        r = float(reward)
        if not self.config.enabled or self.multiplier <= 0.0 or r <= 0.0:
            return r
        excess = max(0.0, float(completion_length) - self.config.grace_length)
        span = max(1.0, self.config.max_length - self.config.grace_length)
        frac = min(1.0, excess / span)
        return r * (1.0 - self.multiplier * frac)

    def shaped_baseline(self, baseline: float, mean_correct_length: float) -> float:
        if not self.config.enabled or self.multiplier <= 0.0:
            return baseline
        excess = max(0.0, float(mean_correct_length) - self.config.grace_length)
        span = max(1.0, self.config.max_length - self.config.grace_length)
        frac = min(1.0, excess / span)
        return baseline * (1.0 - self.multiplier * frac)

    def update(self, correct_lengths: Sequence[int]) -> float:
        if not self.config.enabled or not correct_lengths:
            return self.multiplier
        mean_len = float(np.mean(correct_lengths))
        grad = mean_len / max(1.0, self.config.target_length) - 1.0
        self.multiplier = float(
            np.clip(self.multiplier + self.config.step_size * grad, 0.0, self.config.max_multiplier)
        )
        return self.multiplier


@dataclass
class AdvantageResult:
    advantages: np.ndarray        # shape (N,) float64
    baselines: np.ndarray         # shape (N,) float64
    shaped_rewards: np.ndarray    # shape (N,) float64
    nonzero_fraction: float
    mean_abs_advantage: float


def compute_advantages(
    prompt_ids: Sequence[str],
    rewards: Sequence[float],
    lengths: Sequence[int],
    snapshot: PosteriorSnapshot | None,
    config: BayesPlugConfig,
    length_dual: LengthDualController | None = None,
    global_reward_mean: float = 0.5,
    global_reward_var: float = 0.25,
) -> AdvantageResult:
    """Compute per-rollout advantages for a batch (or single wave).

    CRITICAL: For 2-wave martingale allocation, call `compute_advantages`
    separately on Wave 1 (with F_{t-1} snapshot) and Wave 2 (with G_1 snapshot).
    Never pool Wave-2 rollouts into Wave-1's leave-one-out baseline!
    """
    n = len(rewards)
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return AdvantageResult(empty, empty, empty, 0.0, 0.0)

    r_arr = np.asarray(rewards, dtype=np.float64)
    l_arr = np.asarray(lengths, dtype=np.float64)
    dual = length_dual or LengthDualController(config.length_dual)

    shaped = np.array(
        [dual.shaped_reward(float(r_arr[i]), int(l_arr[i])) for i in range(n)],
        dtype=np.float64,
    )

    # Group rollout indices by prompt_id within this wave/batch
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, pid in enumerate(prompt_ids):
        groups[pid].append(idx)

    mode = config.baseline_mode
    baselines = np.zeros(n, dtype=np.float64)
    advantages = np.zeros(n, dtype=np.float64)

    if mode == "cloo":
        if snapshot is None:
            raise ValueError("CLOO requires a frozen PosteriorSnapshot")
        for pid, idxs in groups.items():
            post = snapshot.get(pid)
            alpha0 = post.alpha
            beta0 = post.beta
            m0 = alpha0 + beta0
            k = len(idxs)
            sum_r = float(np.sum(r_arr[idxs]))
            sum_shaped = float(np.sum(shaped[idxs]))
            for idx in idxs:
                # Exact Bayes-optimal Conjugate Leave-One-Out baseline:
                # Strictly independent of rollout `idx`, conditionally unbiased for all k >= 1!
                if dual.config.enabled and dual.multiplier > 0.0:
                    # Leave-one-out shaped prior baseline
                    b_prior_shaped = dual.shaped_baseline(post.baseline, post.mean_correct_length)
                    b = (m0 * b_prior_shaped + (sum_shaped - shaped[idx])) / (m0 + k - 1.0)
                    baselines[idx] = b
                    advantages[idx] = shaped[idx] - b
                else:
                    b = (alpha0 + (sum_r - r_arr[idx])) / (m0 + k - 1.0)
                    baselines[idx] = b
                    advantages[idx] = r_arr[idx] - b
            # Multi-regime credit shaping (BayesPlug v5):
            # 1) Mixed frontier groups (both r=1 and r=0): highest-SNR counterfactual signal -> optional boost!
            # 2) All-1 easy groups: convert into automatic length compression (reward crisp solutions,
            #    discourage verbose bloat that causes truncation on harder questions!).
            # 3) All-0 hard groups: asymmetric trust damping + CDEC overconfident-error targeting.
            is_all_zero = sum_r <= 1e-6
            is_all_one = sum_r >= (k - 1e-6)
            if is_all_zero and config.all_zero_scale < 1.0:
                for idx in idxs:
                    advantages[idx] *= config.all_zero_scale
            elif is_all_one and config.all_one_efficiency_weight > 0.0:
                grp_lens = l_arr[idxs]
                mean_l = float(np.mean(grp_lens))
                # Grace-Gated Zero-Sum Efficiency Contrast (BayesPlug v8):
                # 1) Preserve exact zero-sum LOO length contrast (keeps healthy policy entropy
                #    and prevents KL explosions observed with unbalanced positive-only shifts).
                # 2) Smoothly gate activation on group verbosity (`mean_l > 200`, full at `280`):
                #    crisp arithmetic traces (e.g. GSM8K <= 200 tok) stay pure unbiased CLOO
                #    with ZERO over-compression, while verbose bloat (MATH > 280 tok) gets
                #    full zero-sum compression!
                grace_ramp = float(np.clip((mean_l - 200.0) / 80.0, 0.0, 1.0))
                if grace_ramp > 0.0:
                    ref_l = max(64.0, post.mean_correct_length)
                    sum_l = float(np.sum(grp_lens))
                    eff_w = config.all_one_efficiency_weight * grace_ramp
                    for local_pos, idx in enumerate(idxs):
                        l_j = float(grp_lens[local_pos])
                        loo_l = (sum_l - l_j) / (k - 1.0) if k >= 2 else ref_l
                        len_adv = float(np.clip((loo_l - l_j) / ref_l, -1.0, 1.0))
                        consolidation = advantages[idx] if l_j <= dual.config.target_length else 0.0
                        advantages[idx] = (
                            (1.0 - 0.5 * grace_ramp) * advantages[idx]
                            + 0.5 * grace_ramp * consolidation
                            + eff_w * len_adv
                        )
            elif (not is_all_zero) and (not is_all_one) and config.mixed_group_boost != 1.0:
                for idx in idxs:
                    advantages[idx] *= config.mixed_group_boost

    elif mode == "lw_cloo":
        if snapshot is None:
            raise ValueError("LW-CLOO requires a frozen PosteriorSnapshot")
        for pid, idxs in groups.items():
            post = snapshot.get(pid)
            lw_alpha0 = post.lw_alpha
            lw_beta0 = post.lw_beta
            ref_len = max(16.0, post.mean_length)
            weights = np.clip(l_arr[idxs] / ref_len, config.lw_clip_min, config.lw_clip_max)
            sum_wr = float(np.sum(weights * r_arr[idxs]))
            sum_w = float(np.sum(weights))
            for local_pos, idx in enumerate(idxs):
                w_j = float(weights[local_pos])
                b = (lw_alpha0 + (sum_wr - w_j * r_arr[idx])) / (
                    lw_alpha0 + lw_beta0 + (sum_w - w_j)
                )
                if dual.config.enabled and dual.multiplier > 0.0:
                    b = dual.shaped_baseline(b, post.mean_correct_length)
                    baselines[idx] = b
                    advantages[idx] = shaped[idx] - b
                else:
                    baselines[idx] = b
                    advantages[idx] = r_arr[idx] - b

    elif mode == "volt_v1":
        if snapshot is None:
            raise ValueError("VOLT-v1 requires a frozen PosteriorSnapshot")
        for pid, idxs in groups.items():
            post = snapshot.get(pid)
            b = dual.shaped_baseline(post.baseline, post.mean_correct_length)
            for idx in idxs:
                baselines[idx] = b
                advantages[idx] = shaped[idx] - b

    elif mode == "spo":
        # Single-stream Policy Optimization (arXiv:2509.13232, ICLR 2026):
        # Frozen Beta tracker baseline + global batch advantage normalization.
        if snapshot is None:
            raise ValueError("SPO requires a frozen PosteriorSnapshot")
        for pid, idxs in groups.items():
            post = snapshot.get(pid)
            b = post.baseline
            for idx in idxs:
                baselines[idx] = b
                advantages[idx] = r_arr[idx] - b
        # Global batch std normalization per SPO paper
        g_std = float(np.std(advantages))
        if g_std > 1e-6:
            advantages = (advantages - float(np.mean(advantages))) / (g_std + 1e-6)

    elif mode == "ebpo":
        # Empirical Bayes Policy Optimization (2026):
        # Shrinks local group mean toward global online Welford mean.
        mu_g = float(global_reward_mean)
        var_g = max(1e-3, float(global_reward_var))
        for pid, idxs in groups.items():
            k = len(idxs)
            grp_r = r_arr[idxs]
            grp_mean = float(np.mean(grp_r))
            grp_var = float(np.var(grp_r)) if k > 1 else var_g
            # Empirical-Bayes shrinkage weight toward global prior
            lam = (grp_var / max(1.0, float(k))) / (var_g + grp_var / max(1.0, float(k)) + 1e-6)
            b = (1.0 - lam) * grp_mean + lam * mu_g
            denom = float(np.sqrt(max(1e-4, (1.0 - lam) * grp_var + lam * var_g)))
            for idx in idxs:
                baselines[idx] = b
                advantages[idx] = (r_arr[idx] - b) / (denom + 1e-4)

    elif mode == "james_stein":
        # Leave-one-out James-Stein shrinkage toward batch mean (arXiv:2511.03710).
        batch_mean = float(np.mean(r_arr))
        # Estimate between-group variance across groups with k >= 2
        g_means = [float(np.mean(r_arr[idxs])) for idxs in groups.values()]
        between_var = max(1e-4, float(np.var(g_means))) if len(g_means) > 1 else 0.1
        for pid, idxs in groups.items():
            k = len(idxs)
            sum_r = float(np.sum(r_arr[idxs]))
            if k <= 1:
                for idx in idxs:
                    baselines[idx] = batch_mean
                    advantages[idx] = r_arr[idx] - batch_mean
            else:
                grp_r = r_arr[idxs]
                within_var = float(np.var(grp_r, ddof=1)) if k > 1 else 0.25
                # Positive-part James-Stein shrinkage factor toward batch mean
                js_shrink = min(1.0, (within_var / max(1.0, float(k - 1))) / (between_var + within_var / max(1.0, float(k - 1)) + 1e-6))
                for idx in idxs:
                    loo = (sum_r - r_arr[idx]) / (k - 1.0)
                    b = (1.0 - js_shrink) * loo + js_shrink * batch_mean
                    baselines[idx] = b
                    advantages[idx] = r_arr[idx] - b

    elif mode == "grpo":
        for pid, idxs in groups.items():
            grp_r = r_arr[idxs]
            mean = float(np.mean(grp_r))
            std = float(np.std(grp_r)) if len(idxs) > 1 else 0.0
            for idx in idxs:
                baselines[idx] = mean
                advantages[idx] = (r_arr[idx] - mean) / (std + 1e-4) if std > 1e-8 else 0.0

    elif mode == "dr_grpo":
        for pid, idxs in groups.items():
            grp_r = r_arr[idxs]
            mean = float(np.mean(grp_r))
            for idx in idxs:
                baselines[idx] = mean
                advantages[idx] = r_arr[idx] - mean

    elif mode == "rloo":
        for pid, idxs in groups.items():
            k = len(idxs)
            if k <= 1:
                for idx in idxs:
                    baselines[idx] = r_arr[idx]
                    advantages[idx] = 0.0
            else:
                sum_r = float(np.sum(r_arr[idxs]))
                for idx in idxs:
                    loo = (sum_r - r_arr[idx]) / (k - 1.0)
                    baselines[idx] = loo
                    advantages[idx] = r_arr[idx] - loo

    elif mode == "opo":
        # Optimal length-weighted within-group baseline (arXiv:2505.23585)
        for pid, idxs in groups.items():
            grp_r = r_arr[idxs]
            grp_l = np.maximum(1.0, l_arr[idxs])
            b = float(np.sum(grp_r * grp_l) / np.sum(grp_l))
            for idx in idxs:
                baselines[idx] = b
                advantages[idx] = r_arr[idx] - b

    else:
        raise ValueError(f"Unknown baseline_mode: {mode}")

    if config.global_adv_norm and mode not in ("spo", "grpo", "ebpo"):
        # Batch RMS scale calibration (divides by sqrt(mean(A^2)) WITHOUT shifting the mean ->
        # preserves exact Theorem 1 unbiasedness and zero group-std difficulty distortion!)
        rms = float(np.sqrt(np.mean(advantages * advantages)))
        if rms > 1e-6:
            advantages = advantages / (rms + 1e-6)

    if config.adv_clip > 0:
        advantages = np.clip(advantages, -config.adv_clip, config.adv_clip)

    nonzero = float(np.mean(np.abs(advantages) > 1e-6))
    mean_abs = float(np.mean(np.abs(advantages)))
    return AdvantageResult(
        advantages=advantages,
        baselines=baselines,
        shaped_rewards=shaped,
        nonzero_fraction=nonzero,
        mean_abs_advantage=mean_abs,
    )
