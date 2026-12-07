"""Loss-Aware 2-Wave Martingale Variance-Optimal Rollout Allocator.

Unifies and generalizes:
  - VOLT (water-filling on sqrt(E[p(1-p)]))
  - DUET (cost-weighted Neyman allocation sqrt(E[p(1-p)] / L^eta))
  - VIGOR (2-wave progressive rollout allocation)

Key innovation:
  2-Wave Martingale Allocation works EVEN ON EPOCH 1 OF SINGLE-PASS DATASETS
  where no prompt has ever been seen before, while preserving EXACT optional-
  stopping unbiasedness (Corollary 1.1) and ZERO discarded rollouts:
    - Wave 1: Probe a broad set of prompts with k1 in {1, 2} rollouts using
      F_{t-1}-frozen Feature-EB prior + Wave-1 CLOO.
    - Condition a temporary G_1 posterior on Wave-1 outcomes.
    - Wave 2: Allocate remaining rollout budget R2 via water-filling on the
      updated G_1 posterior scores — concentrating compute on high-leverage
      frontier prompts and skipping confidently saturated (0/2 or 2/2) prompts —
      scored with G_1-frozen CLOO!
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

from bayes_plug.config import BayesPlugConfig
from bayes_plug.posterior import PosteriorSnapshot


def waterfill_allocate(
    scores: Mapping[str, float],
    budget: int,
    k_max: int,
    k_min: int = 0,
    floor_fraction: float = 0.0,
    least_recently_sampled: Sequence[str] | None = None,
) -> dict[str, int]:
    """Water-fill `budget` integer rollouts proportionally to scores in [k_min, k_max]."""
    if budget <= 0 or not scores:
        return {}
    if k_max <= 0:
        raise ValueError("k_max must be positive")

    pids = list(scores.keys())
    allocation = {pid: 0 for pid in pids}
    remaining = int(budget)

    # Optional hard minimum per prompt (e.g. k_min=2 for DUET/group-mean comparators)
    if k_min > 0:
        for pid in pids:
            grant = min(k_min, k_max, remaining)
            allocation[pid] += grant
            remaining -= grant
            if remaining <= 0:
                return {p: c for p, c in allocation.items() if c > 0}

    # Reserved exploration floor to least-recently-sampled prompts (1 rollout each)
    if floor_fraction > 0.0 and least_recently_sampled:
        floor_budget = min(int(round(floor_fraction * budget)), remaining, len(pids))
        lrs_valid = [p for p in least_recently_sampled if p in allocation and allocation[p] < k_max]
        for pid in lrs_valid[:floor_budget]:
            allocation[pid] += 1
            remaining -= 1
            if remaining <= 0:
                break

    # Proportional water-filling with largest-remainder rounding
    while remaining > 0:
        active = {
            pid: float(scores[pid])
            for pid in pids
            if allocation[pid] < k_max and float(scores[pid]) > 0.0
        }
        if not active:
            # Fallback: distribute remaining evenly to any prompt below k_max
            for pid in sorted(pids):
                if remaining <= 0:
                    break
                headroom = k_max - allocation[pid]
                if headroom > 0:
                    grant = min(headroom, remaining)
                    allocation[pid] += grant
                    remaining -= grant
            break

        total_score = sum(active.values())
        quotas = {pid: remaining * sc / total_score for pid, sc in active.items()}
        granted = 0
        fractional: list[tuple[float, str]] = []
        for pid, q in quotas.items():
            headroom = k_max - allocation[pid]
            base = min(int(q), headroom)
            allocation[pid] += base
            granted += base
            if base < headroom:
                fractional.append((q - int(q), pid))
        remaining -= granted
        if remaining <= 0:
            break

        fractional.sort(key=lambda pair: (-pair[0], pair[1]))
        progressed = False
        for _, pid in fractional:
            if remaining <= 0:
                break
            if allocation[pid] < k_max:
                allocation[pid] += 1
                remaining -= 1
                progressed = True
        if not progressed and granted == 0:
            break

    return {pid: cnt for pid, cnt in allocation.items() if cnt > 0}


def plan_wave1_allocation(
    candidate_pids: Sequence[str],
    total_rollout_budget: int,
    snapshot: PosteriorSnapshot,
    config: BayesPlugConfig,
    least_recently_sampled: Sequence[str] | None = None,
) -> dict[str, int]:
    """Plan Wave-1 probe counts across candidate prompts.

    Uses F_{t-1}-frozen posterior scores:
      - Unlocks k_i = 1 on confident/low-variance prompts when wave1_allow_k1=True
      - Assigns k_i = wave1_k_default (typically 2) to high-uncertainty prompts
        so Wave-1 already gets CLOO variance reduction AND identifies the frontier.
    """
    if not candidate_pids or total_rollout_budget <= 0:
        return {}

    wave1_budget = max(
        len(candidate_pids),
        min(total_rollout_budget, int(round(total_rollout_budget * config.wave1_fraction))),
    )
    if wave1_budget >= total_rollout_budget:
        # Degenerates cleanly to single-wave allocation
        scores = {pid: snapshot.allocation_score(pid) for pid in candidate_pids}
        return waterfill_allocate(
            scores=scores,
            budget=total_rollout_budget,
            k_max=config.k_max,
            k_min=config.k_min,
            floor_fraction=config.floor_fraction,
            least_recently_sampled=least_recently_sampled,
        )

    # Every candidate gets at least 1 probe rollout (unlocking k_i=1 via CLOO!)
    # Remaining Wave-1 budget upgrades highest-score prompts to k1=2 (or wave1_k_default).
    k1_cap = max(1, min(config.k_max, config.wave1_k_default))
    if not config.wave1_allow_k1:
        # Uniform k1_cap up to budget
        n_fit = min(len(candidate_pids), max(1, wave1_budget // k1_cap))
        ranked = sorted(candidate_pids, key=lambda p: (-snapshot.allocation_score(p), p))
        return {pid: k1_cap for pid in ranked[:n_fit]}

    scores = {pid: snapshot.allocation_score(pid) for pid in candidate_pids}
    # Ensure at most wave1_budget prompts are selected if candidate pool exceeds wave1_budget
    if len(candidate_pids) > wave1_budget:
        # Mix top-scoring prompts with exploration floor
        ranked = sorted(candidate_pids, key=lambda p: (-scores[p], p))
        selected = ranked[:wave1_budget]
        return {pid: 1 for pid in selected}

    # Give every candidate 1 rollout, then water-fill remaining Wave-1 budget up to k1_cap
    return waterfill_allocate(
        scores=scores,
        budget=wave1_budget,
        k_max=k1_cap,
        k_min=1,
        floor_fraction=0.0,
    )


def plan_wave2_allocation(
    wave1_allocation: Mapping[str, int],
    remaining_budget: int,
    g1_snapshot: PosteriorSnapshot,
    config: BayesPlugConfig,
    wave1_rewards_by_prompt: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, int]:
    """Plan Wave-2 rollout allocation conditioned strictly on G_1 (Wave-1 outcomes).

    Concentrates remaining compute on prompts whose G_1 posterior variance
    E[p(1-p) | G_1] is highest — i.e., prompts that showed genuine learning
    signal (mixed Wave-1 outcomes or informative surprise against prior) — while
    respecting per-prompt total cap k_max.
    """
    if remaining_budget <= 0 or not wave1_allocation:
        return {}

    # Compute headroom and G_1-measurable priority score per prompt
    scores: dict[str, float] = {}
    headrooms: dict[str, int] = {}
    for pid, k1 in wave1_allocation.items():
        headroom = max(0, config.k_max - k1)
        if headroom <= 0:
            continue
        post = g1_snapshot.get(pid)
        # Sharp frontier focus: use G_1 posterior variance + optional mixed-wave boost
        # Note: wave1_rewards_by_prompt is G_1-measurable, so conditioning on it preserves
        # Corollary 1.1 martingale unbiasedness for Wave-2 rollouts!
        sc = post.allocation_score
        if wave1_rewards_by_prompt and pid in wave1_rewards_by_prompt:
            rs = wave1_rewards_by_prompt[pid]
            if len(rs) >= 2:
                all_same = (max(rs) - min(rs)) < 1e-6
                if not all_same:
                    # Confirmed active learning frontier in Wave 1!
                    sc *= 1.5
                elif (max(rs) > 0.5 and post.baseline > 0.80) or (max(rs) < 0.5 and post.baseline < 0.20):
                    # High-confidence saturation: down-weight sharply to save tokens
                    sc *= 0.25
        scores[pid] = sc
        headrooms[pid] = headroom

    if not scores:
        return {}

    # Water-fill respecting per-prompt headroom (k_max - k1)
    allocation = {pid: 0 for pid in scores}
    rem = int(remaining_budget)
    while rem > 0:
        active = {
            pid: sc for pid, sc in scores.items() if allocation[pid] < headrooms[pid] and sc > 0.0
        }
        if not active:
            break
        total_sc = sum(active.values())
        quotas = {pid: rem * sc / total_sc for pid, sc in active.items()}
        granted = 0
        fractional: list[tuple[float, str]] = []
        for pid, q in quotas.items():
            hr = headrooms[pid] - allocation[pid]
            base = min(int(q), hr)
            allocation[pid] += base
            granted += base
            if base < hr:
                fractional.append((q - int(q), pid))
        rem -= granted
        if rem <= 0:
            break
        fractional.sort(key=lambda pair: (-pair[0], pair[1]))
        progressed = False
        for _, pid in fractional:
            if rem <= 0:
                break
            if allocation[pid] < headrooms[pid]:
                allocation[pid] += 1
                rem -= 1
                progressed = True
        if not progressed and granted == 0:
            break

    return {pid: cnt for pid, cnt in allocation.items() if cnt > 0}


def allocation_entropy(allocation: Mapping[str, int]) -> float:
    total = sum(allocation.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for cnt in allocation.values():
        if cnt > 0:
            p = cnt / total
            ent -= p * math.log(p)
    return ent
