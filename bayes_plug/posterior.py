"""3-Tier Hierarchical KL-Adaptive Beta-Bernoulli Difficulty Tracker.

Maintains a single lightweight Bayesian state across training iterations:
  Tier 1 (Zero-Shot / Cold-Start): Online prompt-feature Empirical-Bayes prior mu_feat(x_i)
  Tier 2 (Task / Cluster Pooling): Partially pooled task mean mu_tau shrinking toward global/feature mean
  Tier 3 (Per-Prompt Non-Stationary History): KL-adaptive discounted Beta posterior (alpha_i, beta_i)

Key martingale guarantee:
  `snapshot()` produces an immutable F_{t-1}-measurable `PosteriorSnapshot`.
  `snapshot_with_wave1(outcomes)` produces an immutable G_1-measurable snapshot
  for 2-wave sequential allocation without leaking Wave-2 outcomes (Corollary 1.1).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from bayes_plug.config import BayesPlugConfig
from bayes_plug.features import OnlineFeaturePrior, extract_prompt_features


@dataclass
class PromptState:
    prompt_id: str
    task_id: str
    wins: float = 0.0
    losses: float = 0.0
    lw_wins: float = 0.0
    lw_losses: float = 0.0
    length_sum: float = 0.0
    length_count: float = 0.0
    correct_length_sum: float = 0.0
    correct_length_count: float = 0.0
    last_sampled_iteration: int = -1


@dataclass(frozen=True)
class PromptPosterior:
    """Frozen F_{t-1} (or G_1) posterior summary for a single prompt."""
    alpha: float
    beta: float
    lw_alpha: float
    lw_beta: float
    baseline: float                 # E[p_i | history]
    lw_baseline: float              # Length-weighted E_lw[p_i | history]
    expected_bern_var: float        # E[p_i (1 - p_i) | history]
    epistemic_std: float            # sqrt(Var(p_i | history))
    allocation_score: float         # Cost-weighted Neyman + epistemic score
    mean_length: float
    mean_correct_length: float
    observation_mass: float         # wins + losses (excluding prior)


@dataclass(frozen=True)
class PosteriorSnapshot:
    iteration: int
    prior_strength: float
    global_mean: float
    prompts: dict[str, PromptPosterior]
    task_means: dict[str, float]

    def get(self, prompt_id: str) -> PromptPosterior:
        return self.prompts[prompt_id]

    def baseline(self, prompt_id: str) -> float:
        return self.prompts[prompt_id].baseline

    def allocation_score(self, prompt_id: str) -> float:
        return self.prompts[prompt_id].allocation_score


def beta_mean(alpha: float, beta: float) -> float:
    return alpha / (alpha + beta)


def expected_bernoulli_variance(alpha: float, beta: float) -> float:
    """E[p(1-p)] under Beta(alpha, beta) = alpha*beta / ((a+b)(a+b+1))."""
    total = alpha + beta
    return (alpha * beta) / (total * (total + 1.0))


def beta_epistemic_variance(alpha: float, beta: float) -> float:
    """Var(p) under Beta(alpha, beta) = alpha*beta / ((a+b)^2 (a+b+1))."""
    total = alpha + beta
    return (alpha * beta) / (total * total * (total + 1.0))


class HierarchicalBayesTracker:
    """Unified 3-tier hierarchical KL-adaptive Beta-Bernoulli tracker."""

    def __init__(self, config: BayesPlugConfig | None = None) -> None:
        self.config = config or BayesPlugConfig()
        self.iteration: int = 0
        self.states: dict[str, PromptState] = {}
        self.features: dict[str, np.ndarray] = {}
        self.feature_prior = OnlineFeaturePrior(
            l2_reg=self.config.feature_l2,
            lr=self.config.feature_lr,
            warmup_obs=self.config.feature_warmup_obs,
            default_m0=self.config.prior_strength,
            m0_min=self.config.m0_min,
            m0_max=self.config.m0_max,
        )
        # Online Welford/EMA global reward stats for EBPO comparator parity
        self.global_reward_mean: float = 0.5
        self.global_reward_var: float = 0.25
        self.global_reward_count: float = 0.0
        self._last_gamma: float = self.config.base_discount

    def register_prompt(
        self,
        prompt_id: str,
        prompt_text: str = "",
        task_id: str = "default",
        embedding: Sequence[float] | None = None,
    ) -> None:
        """Register a prompt (idempotent; supports streaming/unseen prompts)."""
        if prompt_id not in self.states:
            self.states[prompt_id] = PromptState(prompt_id=prompt_id, task_id=task_id)
        if self.config.use_feature_prior and prompt_id not in self.features:
            self.features[prompt_id] = extract_prompt_features(
                prompt_text,
                hash_dim=self.feature_prior.hash_dim,
                extra_embedding=embedding,
            )

    def register_prompts(
        self,
        prompt_ids: Sequence[str],
        prompt_texts: Sequence[str] | None = None,
        task_ids: Sequence[str] | None = None,
    ) -> None:
        for i, pid in enumerate(prompt_ids):
            txt = prompt_texts[i] if prompt_texts is not None else ""
            tid = task_ids[i] if task_ids is not None else "default"
            self.register_prompt(pid, prompt_text=txt, task_id=tid)

    def compute_kl_discount(self, kl_divergence: float | None = None) -> float:
        """Compute KL-adaptive forgetting factor gamma_t = exp(-beta * D_KL)."""
        if not self.config.kl_adaptive_forgetting or kl_divergence is None:
            return self.config.base_discount
        kl = max(0.0, float(kl_divergence))
        gamma = math.exp(-self.config.kl_beta * kl)
        # Also cap by base_discount so very small steps still maintain bounded ESS
        gamma = min(gamma, self.config.max_discount)
        return float(max(self.config.min_discount, min(self.config.base_discount, gamma)))

    def _task_stats(
        self,
        extra_outcomes: Mapping[str, Sequence[tuple[float, int]]] | None = None,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
        """Compute task-level pooled means & lengths, optionally conditioned on Wave-1 outcomes."""
        t_wins: dict[str, float] = {}
        t_losses: dict[str, float] = {}
        t_len_sum: dict[str, float] = {}
        t_len_cnt: dict[str, float] = {}
        t_clen_sum: dict[str, float] = {}
        t_clen_cnt: dict[str, float] = {}

        for pid, st in self.states.items():
            tid = st.task_id
            w = st.wins
            l = st.losses
            ls = st.length_sum
            lc = st.length_count
            cls_ = st.correct_length_sum
            clc = st.correct_length_count
            if extra_outcomes and pid in extra_outcomes:
                for rew, length in extra_outcomes[pid]:
                    r_f = float(np.clip(rew, 0.0, 1.0))
                    w += r_f
                    l += 1.0 - r_f
                    ls += float(length)
                    lc += 1.0
                    if r_f > 0.5:
                        cls_ += float(length)
                        clc += 1.0
            t_wins[tid] = t_wins.get(tid, 0.0) + w
            t_losses[tid] = t_losses.get(tid, 0.0) + l
            t_len_sum[tid] = t_len_sum.get(tid, 0.0) + ls
            t_len_cnt[tid] = t_len_cnt.get(tid, 0.0) + lc
            t_clen_sum[tid] = t_clen_sum.get(tid, 0.0) + cls_
            t_clen_cnt[tid] = t_clen_cnt.get(tid, 0.0) + clc

        g_mean = self.feature_prior.global_mean()
        t_prior = self.config.task_prior_strength
        task_means = {
            tid: (t_wins[tid] + t_prior * g_mean) / (t_wins[tid] + t_losses[tid] + t_prior)
            for tid in t_wins
        }
        task_obs = {tid: t_wins[tid] + t_losses[tid] for tid in t_wins}
        task_lengths = {
            tid: (t_len_sum[tid] / t_len_cnt[tid]) if t_len_cnt[tid] > 0 else self.config.default_length
            for tid in t_wins
        }
        task_correct_lengths = {
            tid: (t_clen_sum[tid] / t_clen_cnt[tid]) if t_clen_cnt[tid] > 0 else task_lengths[tid]
            for tid in t_wins
        }
        return task_means, task_obs, task_lengths, task_correct_lengths

    def _prior_mean_for_prompt(
        self,
        pid: str,
        task_means: Mapping[str, float],
        task_obs: Mapping[str, float],
    ) -> float:
        """Combine Tier-1 feature prior and Tier-2 task hierarchy smoothly."""
        g_mean = self.feature_prior.global_mean()
        st = self.states[pid]

        # Tier 1: Zero-cost feature prior
        if self.config.use_feature_prior and pid in self.features:
            mu_feat = self.feature_prior.predict(self.features[pid])
        else:
            mu_feat = g_mean

        if not self.config.use_task_hierarchy:
            return mu_feat

        # If there is only a single task (e.g., pure MATH/GSM8K), rely cleanly on feature prior
        if len(task_means) <= 1:
            return mu_feat

        # Tier 2: Precision-weighted blend of task mean and feature prior
        tid = st.task_id
        n_task = task_obs.get(tid, 0.0)
        mu_task = task_means.get(tid, g_mean)
        w_task = n_task / (n_task + self.config.task_prior_strength)
        # Preserve feature-level nuance even when task has many observations
        if self.config.use_feature_prior and self.feature_prior.total_obs >= self.config.feature_warmup_obs:
            # Additive log-odds calibration: anchor on task mean, shift by feature residual vs global
            return float(np.clip(0.65 * (w_task * mu_task + (1.0 - w_task) * g_mean) + 0.35 * mu_feat, 0.02, 0.98))
        return float(np.clip(w_task * mu_task + (1.0 - w_task) * mu_feat, 0.02, 0.98))

    def _effective_prior_strength(self) -> float:
        if self.config.auto_empirical_bayes_m0:
            return self.feature_prior.estimated_prior_strength()
        return self.config.prior_strength

    def snapshot(
        self,
        prompt_ids: Sequence[str] | None = None,
        extra_outcomes: Mapping[str, Sequence[tuple[float, int]]] | None = None,
    ) -> PosteriorSnapshot:
        """Freeze F_{t-1} (or G_1 if extra_outcomes supplied) posterior state.

        Never mutates tracker state; safe to call before Wave 1 and Wave 2.
        """
        task_means, task_obs, task_lengths, task_correct_lengths = self._task_stats(extra_outcomes)
        m0 = self._effective_prior_strength()
        target_ids = list(self.states.keys()) if prompt_ids is None else list(prompt_ids)
        prompts: dict[str, PromptPosterior] = {}

        for pid in target_ids:
            if pid not in self.states:
                self.register_prompt(pid)
                task_means.setdefault("default", self.feature_prior.global_mean())
                task_obs.setdefault("default", 0.0)
                task_lengths.setdefault("default", self.config.default_length)
                task_correct_lengths.setdefault("default", self.config.default_length)

            st = self.states[pid]
            mu_prior = self._prior_mean_for_prompt(pid, task_means, task_obs)

            wins = st.wins
            losses = st.losses
            lw_wins = st.lw_wins
            lw_losses = st.lw_losses
            len_sum = st.length_sum
            len_cnt = st.length_count
            clen_sum = st.correct_length_sum
            clen_cnt = st.correct_length_count

            ref_len = max(16.0, task_lengths.get(st.task_id, self.config.default_length))
            if extra_outcomes and pid in extra_outcomes:
                for rew, length in extra_outcomes[pid]:
                    r_f = float(np.clip(rew, 0.0, 1.0))
                    w_l = float(np.clip(length / ref_len, self.config.lw_clip_min, self.config.lw_clip_max))
                    wins += r_f
                    losses += 1.0 - r_f
                    lw_wins += r_f * w_l
                    lw_losses += (1.0 - r_f) * w_l
                    len_sum += float(length)
                    len_cnt += 1.0
                    if r_f > 0.5:
                        clen_sum += float(length)
                        clen_cnt += 1.0

            alpha = max(1e-4, wins + m0 * mu_prior)
            beta = max(1e-4, losses + m0 * (1.0 - mu_prior))
            lw_alpha = max(1e-4, lw_wins + m0 * mu_prior)
            lw_beta = max(1e-4, lw_losses + m0 * (1.0 - mu_prior))

            mean_len = (len_sum / len_cnt) if len_cnt > 0 else task_lengths.get(st.task_id, self.config.default_length)
            mean_clen = (
                (clen_sum / clen_cnt)
                if clen_cnt > 0
                else task_correct_lengths.get(st.task_id, mean_len)
            )
            e_var = expected_bernoulli_variance(alpha, beta)
            epi_std = math.sqrt(beta_epistemic_variance(alpha, beta))

            # Loss-aware Neyman allocation score with epistemic exploration term:
            # s_i = (sqrt(E[p(1-p)]) + c_u * sqrt(Var(p))) / (L_i / L_ref)^(eta / 2)
            raw_sig = math.sqrt(max(1e-8, e_var)) + self.config.uncertainty_bonus * epi_std
            len_ratio = max(0.25, mean_len / max(16.0, self.config.default_length))
            alloc_score = raw_sig / (len_ratio ** (0.5 * self.config.length_cost_exponent))

            prompts[pid] = PromptPosterior(
                alpha=alpha,
                beta=beta,
                lw_alpha=lw_alpha,
                lw_beta=lw_beta,
                baseline=beta_mean(alpha, beta),
                lw_baseline=beta_mean(lw_alpha, lw_beta),
                expected_bern_var=e_var,
                epistemic_std=epi_std,
                allocation_score=alloc_score,
                mean_length=mean_len,
                mean_correct_length=mean_clen,
                observation_mass=wins + losses,
            )

        return PosteriorSnapshot(
            iteration=self.iteration,
            prior_strength=m0,
            global_mean=self.feature_prior.global_mean(),
            prompts=prompts,
            task_means=task_means,
        )

    def snapshot_with_wave1(
        self,
        wave1_outcomes: Mapping[str, Sequence[tuple[float, int]]],
        prompt_ids: Sequence[str] | None = None,
    ) -> PosteriorSnapshot:
        """Construct G_1-measurable frozen posterior conditioning on Wave-1 outcomes."""
        return self.snapshot(prompt_ids=prompt_ids, extra_outcomes=wave1_outcomes)

    def update(
        self,
        outcomes: Mapping[str, Sequence[tuple[float, int]]],
        kl_divergence: float | None = None,
    ) -> dict[str, float]:
        """Advance one iteration after ALL waves and optimizer step complete.

        outcomes: prompt_id -> list of (reward in [0, 1], completion_length) pairs.
        """
        gamma = self.compute_kl_discount(kl_divergence)
        self._last_gamma = gamma
        len_decay = self.config.length_ema_decay

        # Decay feature prior and all prompt states
        self.feature_prior.decay(gamma)
        _, _, task_lengths, _ = self._task_stats()

        batch_feats: list[np.ndarray] = []
        batch_wins: list[float] = []
        batch_totals: list[float] = []
        all_rewards: list[float] = []

        for pid, st in self.states.items():
            st.wins *= gamma
            st.losses *= gamma
            st.lw_wins *= gamma
            st.lw_losses *= gamma

        for pid, rollouts in outcomes.items():
            if not rollouts:
                continue
            if pid not in self.states:
                self.register_prompt(pid)
            st = self.states[pid]
            st.last_sampled_iteration = self.iteration
            ref_len = max(16.0, task_lengths.get(st.task_id, self.config.default_length))

            w_inc = 0.0
            l_inc = 0.0
            lw_w_inc = 0.0
            lw_l_inc = 0.0
            len_inc = 0.0
            clen_inc = 0.0
            clen_n = 0.0

            for rew, length in rollouts:
                r_f = float(np.clip(rew, 0.0, 1.0))
                all_rewards.append(r_f)
                w_l = float(np.clip(length / ref_len, self.config.lw_clip_min, self.config.lw_clip_max))
                w_inc += r_f
                l_inc += 1.0 - r_f
                lw_w_inc += r_f * w_l
                lw_l_inc += (1.0 - r_f) * w_l
                len_inc += float(length)
                if r_f > 0.5:
                    clen_inc += float(length)
                    clen_n += 1.0

            st.wins += w_inc
            st.losses += l_inc
            st.lw_wins += lw_w_inc
            st.lw_losses += lw_l_inc
            st.length_sum = st.length_sum * len_decay + len_inc
            st.length_count = st.length_count * len_decay + len(rollouts)
            if clen_n > 0:
                st.correct_length_sum = st.correct_length_sum * len_decay + clen_inc
                st.correct_length_count = st.correct_length_count * len_decay + clen_n

            if self.config.use_feature_prior and pid in self.features:
                batch_feats.append(self.features[pid])
                batch_wins.append(w_inc)
                batch_totals.append(float(len(rollouts)))

        if batch_feats:
            self.feature_prior.update_batch(batch_feats, batch_wins, batch_totals)
        else:
            # Still update global stats when feature prior is disabled
            self.feature_prior.global_wins += sum(all_rewards)
            self.feature_prior.global_losses += len(all_rewards) - sum(all_rewards)
            self.feature_prior.total_obs += len(all_rewards)

        # Update online Welford/EMA global reward stats (for EBPO comparator)
        if all_rewards:
            arr = np.asarray(all_rewards, dtype=np.float64)
            n_new = float(len(arr))
            n_old = self.global_reward_count * gamma
            new_mean = float(np.mean(arr))
            new_var = float(np.var(arr))
            total = n_old + n_new
            if total > 0:
                delta = new_mean - self.global_reward_mean
                self.global_reward_mean = (n_old * self.global_reward_mean + n_new * new_mean) / total
                self.global_reward_var = max(
                    1e-4,
                    (n_old * self.global_reward_var + n_new * new_var + n_old * n_new * delta * delta / total)
                    / total,
                )
                self.global_reward_count = total

        self.iteration += 1
        return {
            "kl_gamma": gamma,
            "m0_effective": self._effective_prior_strength(),
            "global_mean": self.feature_prior.global_mean(),
        }

    def least_recently_sampled(self, candidate_ids: Sequence[str] | None = None) -> list[str]:
        pool = list(self.states.keys()) if candidate_ids is None else list(candidate_ids)
        return sorted(
            pool,
            key=lambda pid: (
                self.states[pid].last_sampled_iteration if pid in self.states else -1,
                pid,
            ),
        )

    def to_json(self) -> dict:
        return {
            "iteration": self.iteration,
            "global_reward_mean": self.global_reward_mean,
            "global_reward_var": self.global_reward_var,
            "global_reward_count": self.global_reward_count,
            "feature_prior": self.feature_prior.to_dict(),
            "states": {
                pid: {
                    "task_id": st.task_id,
                    "wins": st.wins,
                    "losses": st.losses,
                    "lw_wins": st.lw_wins,
                    "lw_losses": st.lw_losses,
                    "length_sum": st.length_sum,
                    "length_count": st.length_count,
                    "correct_length_sum": st.correct_length_sum,
                    "correct_length_count": st.correct_length_count,
                    "last_sampled_iteration": st.last_sampled_iteration,
                }
                for pid, st in self.states.items()
            },
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_json()) + "\n", encoding="utf-8")
