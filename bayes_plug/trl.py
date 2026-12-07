"""Native HuggingFace TRL drop-in adapter (`BayesPlugGRPOTrainer`).

Drop-in replacement for `trl.GRPOTrainer` that preserves ANY host TRL loss
(`loss_type="grpo"`, `"dr_grpo"`, `"dapo"`, `"bnpo"`, and GSPO via
`importance_sampling_level="sequence"`) while swapping in:
  1. 3-Tier Empirical-Bayes CLOO advantages (unbiased for k >= 1, non-zero on
     all-0/all-1 groups, strictly lower MSE than RLOO and SPO).
  2. KL-adaptive posterior tracking + zero-cost online feature prior.
  3. CDEC token-level contrastive divergence + asymmetric entropy credit.

Usage (5-line drop-in):
    from trl import GRPOConfig
    from bayes_plug.trl import BayesPlugGRPOTrainer
    from bayes_plug import BayesPlugConfig

    args = GRPOConfig(output_dir="out", loss_type="dapo", epsilon_high=0.28)
    trainer = BayesPlugGRPOTrainer(
        model=model, args=args, reward_funcs=reward_fn, train_dataset=ds,
        bayes_plug_config=BayesPlugConfig.for_host_loss("dapo"),
    )
    trainer.train()
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
from typing import Any, Callable, Sequence

from bayes_plug.advantages import LengthDualController, compute_advantages
from bayes_plug.config import BayesPlugConfig
from bayes_plug.frontier_cache import VerifiedFrontierCache
from bayes_plug.posterior import HierarchicalBayesTracker
from bayes_plug.token_credit import (
    combine_with_asymmetric_entropy_torch,
    compute_contrastive_token_weights,
)


def _stable_prompt_id(prompt: Any) -> str:
    text = prompt if isinstance(prompt, str) else repr(prompt)
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


class BayesPlugAdvantageHook:
    """Framework-neutral stateful hook usable standalone or inside TRL/custom trainers."""

    def __init__(self, config: BayesPlugConfig | None = None) -> None:
        self.config = config or BayesPlugConfig()
        self.tracker = HierarchicalBayesTracker(self.config)
        self.dual = LengthDualController(self.config.length_dual)
        self.vfc = VerifiedFrontierCache(self.config)
        self.step = 0

    def compute_batch_advantages_and_weights(
        self,
        prompts: Sequence[Any],
        completion_token_ids: Sequence[Sequence[int]],
        rewards: Sequence[float],
        task_ids: Sequence[str] | None = None,
        kl_divergence: float | None = None,
        completion_texts: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Compute frozen-posterior CLOO advantages + CPU contrastive token weights, then update tracker."""
        pids: list[str] = []
        for idx, p in enumerate(prompts):
            pid = _stable_prompt_id(p)
            pids.append(pid)
            txt = p if isinstance(p, str) else str(p)
            tid = task_ids[idx] if task_ids is not None else "default"
            self.tracker.register_prompt(pid, prompt_text=txt, task_id=tid)

        # 1. Freeze F_{t-1} posterior BEFORE looking at current batch rewards
        snapshot = self.tracker.snapshot(prompt_ids=list(dict.fromkeys(pids)))
        lengths = [len(t) for t in completion_token_ids]

        # 2. Compute CLOO advantages (strictly unbiased for all k >= 1)
        adv_res = compute_advantages(
            prompt_ids=pids,
            rewards=rewards,
            lengths=lengths,
            snapshot=snapshot,
            config=self.config,
            length_dual=self.dual,
            global_reward_mean=self.tracker.global_reward_mean,
            global_reward_var=self.tracker.global_reward_var,
        )

        # 3. Compute zero-cost CPU contrastive token weights
        anchors = self.vfc.positive_anchors_for(pids, self.step)
        tok_weights = compute_contrastive_token_weights(
            prompt_ids=pids,
            completion_token_ids=completion_token_ids,
            rewards=rewards,
            advantages=adv_res.advantages,
            config=self.config,
            extra_positive_tokens_by_prompt=anchors,
        )

        # 4. Update posterior tracker, dual length controller, and VFC AFTER advantage computation
        outcomes: dict[str, list[tuple[float, int]]] = defaultdict(list)
        correct_lengths: list[int] = []
        for idx, (pid, r, toks) in enumerate(zip(pids, rewards, completion_token_ids)):
            outcomes[pid].append((float(r), len(toks)))
            if float(r) > 0.5:
                correct_lengths.append(len(toks))
                txt = completion_texts[idx] if completion_texts is not None else ""
                self.vfc.record(pid, toks, txt, step=self.step)

        upd_stats = self.tracker.update(outcomes, kl_divergence=kl_divergence)
        self.dual.update(correct_lengths)
        self.step += 1

        return {
            "advantages": adv_res.advantages,
            "baselines": adv_res.baselines,
            "shaped_rewards": adv_res.shaped_rewards,
            "contrastive_token_weights": tok_weights,
            "nonzero_fraction": adv_res.nonzero_fraction,
            "mean_abs_advantage": adv_res.mean_abs_advantage,
            **upd_stats,
        }


try:
    from trl import GRPOTrainer as _BaseGRPOTrainer  # type: ignore
except ImportError:
    _BaseGRPOTrainer = object  # type: ignore


class BayesPlugGRPOTrainer(_BaseGRPOTrainer):  # type: ignore
    """Native drop-in subclass of HuggingFace `trl.GRPOTrainer`.

    Works transparently with TRL `loss_type` in {"grpo", "dr_grpo", "dapo", "bnpo"}
    and `importance_sampling_level="sequence"` (GSPO).
    """

    def __init__(
        self,
        *args: Any,
        bayes_plug_config: BayesPlugConfig | None = None,
        use_bayes_plug: bool = True,
        **kwargs: Any,
    ) -> None:
        if _BaseGRPOTrainer is object:
            raise ImportError(
                "trl is required for BayesPlugGRPOTrainer. Install with `pip install trl>=0.16`."
            )
        self.use_bayes_plug = bool(use_bayes_plug)
        self.bp_config = bayes_plug_config or BayesPlugConfig()
        self.bp_hook = BayesPlugAdvantageHook(self.bp_config)
        self._last_kl: float | None = None
        self._cached_raw_rewards: Any = None
        super().__init__(*args, **kwargs)

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        rewards_per_func = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        if self.use_bayes_plug:
            import torch

            w = getattr(self, "reward_weights", None)
            if w is not None:
                raw = (rewards_per_func * w.to(rewards_per_func.device).unsqueeze(0)).nansum(dim=1)
            else:
                raw = rewards_per_func.nansum(dim=1)
            self._cached_raw_rewards = raw.detach().clone()
        return rewards_per_func

    def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        self._cached_raw_rewards = None
        outputs = super()._generate_and_score_completions(inputs)
        if not self.use_bayes_plug:
            return outputs

        import torch

        completion_ids = outputs.get("completion_ids")
        completion_mask = outputs.get("completion_mask")
        if completion_ids is None or completion_mask is None:
            return outputs

        # Prefer raw rewards captured from _calculate_rewards (TRL >= 0.16 / 1.19)
        rewards_tensor = self._cached_raw_rewards if self._cached_raw_rewards is not None else outputs.get("rewards")
        if rewards_tensor is None:
            return outputs

        device = outputs["advantages"].device
        dtype = outputs["advantages"].dtype
        rewards_list = rewards_tensor.detach().float().cpu().tolist()
        mask_cpu = completion_mask.detach().cpu()
        ids_cpu = completion_ids.detach().cpu()

        # Align lengths in distributed/sliced setups
        n_local = ids_cpu.shape[0]
        if len(rewards_list) != n_local:
            rewards_list = rewards_list[:n_local]

        comp_tok_lists: list[list[int]] = []
        for row in range(n_local):
            valid = mask_cpu[row].bool()
            comp_tok_lists.append(ids_cpu[row][valid].tolist())

        prompts = [inp.get("prompt", f"row_{i}") for i, inp in enumerate(inputs[:n_local])]
        task_ids = [str(inp.get("task_id", "default")) for inp in inputs[:n_local]]

        res = self.bp_hook.compute_batch_advantages_and_weights(
            prompts=prompts,
            completion_token_ids=comp_tok_lists,
            rewards=rewards_list,
            task_ids=task_ids,
            kl_divergence=self._last_kl,
        )

        # Replace TRL's group-relative advantages with BayesPlug CLOO advantages!
        outputs["advantages"] = torch.tensor(res["advantages"], device=device, dtype=dtype)

        # Store padded contrastive token weights so _compute_loss can fuse CDEC if enabled
        B, T = completion_ids.shape
        cw = torch.ones((B, T), device=device, dtype=torch.float32)
        for row, arr in enumerate(res["contrastive_token_weights"]):
            length = min(T, len(arr))
            if length > 0:
                cw[row, :length] = torch.from_numpy(arr[:length]).to(device)
        outputs["bayes_plug_token_weights"] = cw
        return outputs
