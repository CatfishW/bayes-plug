"""Native `volcengine/verl` drop-in adapter.

Provides:
  1. `compute_bayes_plug_cloo_advantage(...)` matching `verl.trainer.ppo.core_algos`
     signature (`token_level_rewards`, `response_mask`, `index`) so users register
     it via `@register_adv_est("bayes_plug_cloo")` or `register_with_verl()`.
  2. `VerlRolloutAllocatorHook` for `verl`'s Ray rollout coordinator to plan
     Wave-1 / Wave-2 or single-wave adaptive rollout counts per prompt index.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

from bayes_plug.advantages import LengthDualController, compute_advantages
from bayes_plug.allocator import plan_wave1_allocation, plan_wave2_allocation, waterfill_allocate
from bayes_plug.config import BayesPlugConfig
from bayes_plug.posterior import HierarchicalBayesTracker, PosteriorSnapshot


class VerlBayesPlugState:
    """Process-local coordinator state holding the hierarchical tracker for verl."""

    def __init__(self, config: BayesPlugConfig | None = None) -> None:
        self.config = config or BayesPlugConfig()
        self.tracker = HierarchicalBayesTracker(self.config)
        self.dual = LengthDualController(self.config.length_dual)
        self._active_snapshot: PosteriorSnapshot | None = None

    def freeze_for_step(
        self,
        prompt_ids: Sequence[str],
        prompt_texts: Sequence[str] | None = None,
        task_ids: Sequence[str] | None = None,
    ) -> PosteriorSnapshot:
        self.tracker.register_prompts(prompt_ids, prompt_texts=prompt_texts, task_ids=task_ids)
        self._active_snapshot = self.tracker.snapshot(prompt_ids=list(dict.fromkeys(prompt_ids)))
        return self._active_snapshot

    def plan_rollout_counts(
        self,
        prompt_ids: Sequence[str],
        total_rollout_budget: int,
        prompt_texts: Sequence[str] | None = None,
        task_ids: Sequence[str] | None = None,
    ) -> dict[str, int]:
        """Return adaptive rollout count k_i >= 1 per prompt for verl's rollout worker."""
        snap = self.freeze_for_step(prompt_ids, prompt_texts=prompt_texts, task_ids=task_ids)
        unique_pids = list(dict.fromkeys(prompt_ids))
        if self.config.allocator_mode == "bayes_two_wave":
            return plan_wave1_allocation(
                candidate_pids=unique_pids,
                total_rollout_budget=total_rollout_budget,
                snapshot=snap,
                config=self.config,
                least_recently_sampled=self.tracker.least_recently_sampled(unique_pids),
            )
        scores = {pid: snap.allocation_score(pid) for pid in unique_pids}
        return waterfill_allocate(
            scores=scores,
            budget=total_rollout_budget,
            k_max=self.config.k_max,
            k_min=self.config.k_min,
            floor_fraction=self.config.floor_fraction,
            least_recently_sampled=self.tracker.least_recently_sampled(unique_pids),
        )

    def plan_wave2_counts(
        self,
        wave1_allocation: Mapping[str, int],
        wave1_outcomes: Mapping[str, Sequence[tuple[float, int]]],
        remaining_budget: int,
    ) -> tuple[dict[str, int], PosteriorSnapshot]:
        g1_snap = self.tracker.snapshot_with_wave1(wave1_outcomes, prompt_ids=list(wave1_allocation.keys()))
        rewards_by_p = {pid: [r for r, _ in rs] for pid, rs in wave1_outcomes.items()}
        alloc2 = plan_wave2_allocation(
            wave1_allocation=wave1_allocation,
            remaining_budget=remaining_budget,
            g1_snapshot=g1_snap,
            config=self.config,
            wave1_rewards_by_prompt=rewards_by_p,
        )
        return alloc2, g1_snap


_DEFAULT_VERL_STATE = VerlBayesPlugState()


def compute_bayes_plug_cloo_advantage(
    token_level_rewards,
    response_mask,
    index: np.ndarray,
    epsilon: float = 1e-6,
    config: BayesPlugConfig | None = None,
    state: VerlBayesPlugState | None = None,
    kl_divergence: float | None = None,
    update_tracker: bool = True,
):
    """verl-compatible outcome advantage estimator (`@register_adv_est("bayes_plug_cloo")`).

    Args:
        token_level_rewards: torch.Tensor of shape (bs, response_length)
        response_mask: torch.Tensor of shape (bs, response_length)
        index: np.ndarray of shape (bs,) giving prompt/group identifiers
        epsilon: numerical floor (kept for verl API signature parity)
        config: optional BayesPlugConfig override
        state: optional VerlBayesPlugState (defaults to module singleton)
        kl_divergence: optional scalar policy KL from previous update for adaptive forgetting
        update_tracker: if True, updates posterior tracker AFTER computing frozen advantages

    Returns:
        (advantages, returns) both torch.Tensor of shape (bs, response_length)
    """
    import torch

    st = state or _DEFAULT_VERL_STATE
    cfg = config or st.config

    with torch.no_grad():
        scores = token_level_rewards.sum(dim=-1).detach().float().cpu().numpy()
        lengths = response_mask.sum(dim=-1).detach().long().cpu().numpy()
        pids = [str(x) for x in index]

        for pid in pids:
            if pid not in st.tracker.states:
                st.tracker.register_prompt(pid)

        # Always use frozen F_{t-1} snapshot (never peek at current step outcomes!)
        snap = st.tracker.snapshot(prompt_ids=list(dict.fromkeys(pids)))
        adv_res = compute_advantages(
            prompt_ids=pids,
            rewards=scores.tolist(),
            lengths=lengths.tolist(),
            snapshot=snap,
            config=cfg,
            length_dual=st.dual,
            global_reward_mean=st.tracker.global_reward_mean,
            global_reward_var=st.tracker.global_reward_var,
        )

        if update_tracker:
            outcomes: dict[str, list[tuple[float, int]]] = defaultdict(list)
            correct_lens: list[int] = []
            for pid, r, l in zip(pids, scores.tolist(), lengths.tolist()):
                outcomes[pid].append((float(r), int(l)))
                if float(r) > 0.5:
                    correct_lens.append(int(l))
            st.tracker.update(outcomes, kl_divergence=kl_divergence)
            st.dual.update(correct_lens)

        adv_1d = torch.tensor(
            adv_res.advantages,
            dtype=token_level_rewards.dtype,
            device=token_level_rewards.device,
        )
        advantages = adv_1d.unsqueeze(-1) * response_mask
        return advantages, advantages.clone()


def register_with_verl(name: str = "bayes_plug_cloo") -> bool:
    """Register `bayes_plug_cloo` directly into an installed `verl` registry if present."""
    try:
        from verl.trainer.ppo.core_algos import register_adv_est  # type: ignore
    except ImportError:
        return False
    register_adv_est(name)(compute_bayes_plug_cloo_advantage)
    return True
