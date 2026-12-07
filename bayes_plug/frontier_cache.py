"""Trust-Region Verified Frontier Cache (VFC).

Prevents catastrophic forgetting of rare hard-problem breakthroughs at ZERO
additional generation token cost:
  - Stores at most 1 shortest verified correct rollout per prompt in CPU RAM.
  - Whenever a previously solved prompt suffers an all-0 regression (0/k correct),
    can (a) serve as a positive contrastive anchor for CDEC token attribution, and
    (b) inject a strictly age-bounded, mildly weighted replay sample whose
    off-policy importance ratio is clipped by the host RLVR loss (GRPO/DAPO/GSPO).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from bayes_plug.config import BayesPlugConfig


@dataclass
class VerifiedTrajectory:
    prompt_id: str
    completion_token_ids: list[int]
    completion_text: str
    old_log_probs: list[float] | None
    step_recorded: int
    length: int


class VerifiedFrontierCache:
    """Bounded RAM cache storing the shortest verified trajectory per prompt."""

    def __init__(self, config: BayesPlugConfig) -> None:
        self.config = config
        self._cache: dict[str, VerifiedTrajectory] = {}

    def record(
        self,
        prompt_id: str,
        completion_token_ids: Sequence[int],
        completion_text: str,
        step: int,
        old_log_probs: Sequence[float] | None = None,
    ) -> None:
        """Store verified trajectory if prompt has none, or if this one is fresher/shorter."""
        if not self.config.use_frontier_cache:
            return
        toks = list(completion_token_ids)
        if not toks:
            return
        existing = self._cache.get(prompt_id)
        # Prefer fresher trajectory when old one is stale, otherwise prefer shorter clean solution
        if existing is None or (step - existing.step_recorded) > (self.config.vfc_max_age_steps // 2) or len(toks) <= existing.length:
            self._cache[prompt_id] = VerifiedTrajectory(
                prompt_id=prompt_id,
                completion_token_ids=toks,
                completion_text=completion_text,
                old_log_probs=None if old_log_probs is None else [float(x) for x in old_log_probs],
                step_recorded=step,
                length=len(toks),
            )

    def get_fresh(self, prompt_id: str, current_step: int) -> VerifiedTrajectory | None:
        if not self.config.use_frontier_cache:
            return None
        item = self._cache.get(prompt_id)
        if item is None:
            return None
        if (current_step - item.step_recorded) > self.config.vfc_max_age_steps:
            return None
        return item

    def select_rescues(
        self,
        all_zero_prompt_ids: Sequence[str],
        current_step: int,
    ) -> list[VerifiedTrajectory]:
        """Select up to `vfc_max_replays_per_step` fresh verified trajectories for all-0 prompts."""
        if not self.config.use_frontier_cache or self.config.vfc_max_replays_per_step <= 0:
            return []
        candidates: list[VerifiedTrajectory] = []
        for pid in all_zero_prompt_ids:
            item = self.get_fresh(pid, current_step)
            if item is not None:
                candidates.append(item)
        # Prioritize freshest verified breakthroughs first to minimize off-policy drift
        candidates.sort(key=lambda x: (-x.step_recorded, x.length, x.prompt_id))
        return candidates[: self.config.vfc_max_replays_per_step]

    def positive_anchors_for(
        self,
        prompt_ids: Sequence[str],
        current_step: int,
    ) -> dict[str, list[Sequence[int]]]:
        anchors: dict[str, list[Sequence[int]]] = {}
        for pid in set(prompt_ids):
            item = self.get_fresh(pid, current_step)
            if item is not None:
                anchors[pid] = [item.completion_token_ids]
        return anchors

    def __len__(self) -> int:
        return len(self._cache)
