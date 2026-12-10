#!/usr/bin/env python3
"""Unified, matched-compute RLVR training & evaluation runner for BayesPlug.

Supports every host loss (GRPO, Dr. GRPO, DAPO, GSPO) standalone OR wrapped with
BayesPlug (and 2026 SOTA comparators: SPO, EBPO, James-Stein, DUET, VIGOR,
VOLT-v1, EAPO) through ONE identical generation, LoRA, optimizer, and verifier
stack — guaranteeing zero cross-stack confounds and exact token/wall-clock matching.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bayes_plug.advantages import LengthDualController, compute_advantages
from bayes_plug.allocator import (
    allocation_entropy,
    plan_wave1_allocation,
    plan_wave2_allocation,
    waterfill_allocate,
)
from bayes_plug.benchmarks.datasets import (
    BenchmarkExample,
    format_prompt,
    load_suite1_math,
    load_suite2_bbh,
    load_suite3_code,
)
from bayes_plug.benchmarks.grader import grade_answer
from bayes_plug.config import BayesPlugConfig, HostLossMode, LengthDualConfig
from bayes_plug.frontier_cache import VerifiedFrontierCache
from bayes_plug.posterior import HierarchicalBayesTracker
from bayes_plug.token_credit import (
    combine_with_asymmetric_entropy_torch,
    compute_contrastive_token_weights,
)


@dataclass
class RolloutRecord:
    prompt_id: str
    example: BenchmarkExample
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    completion_text: str
    reward: float
    advantage: float = 0.0
    baseline: float = 0.0
    old_log_probs: list[float] | None = None
    contrastive_weights: np.ndarray | None = None
    sample_weight: float = 1.0
    wave: int = 1


def build_chat_prompt_ids(
    tokenizer,
    question: str,
    prompt_template: str,
    enable_thinking: bool = False,
) -> list[int]:
    user_text = format_prompt(question, prompt_template)
    messages = [{"role": "user", "content": user_text}]
    try:
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


@torch.no_grad()
def batched_generate(
    model,
    tokenizer,
    prompt_ids_list: Sequence[list[int]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    batch_size: int,
    device: str,
    seed: int,
) -> list[tuple[list[int], str]]:
    """Fast length-sorted batched generation with left-padding."""
    model.eval()
    n = len(prompt_ids_list)
    if n == 0:
        return []

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    order = sorted(range(n), key=lambda i: len(prompt_ids_list[i]))
    outputs: list[tuple[list[int], str] | None] = [None] * n

    do_sample = temperature > 1e-5
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": pad_id,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
    if tokenizer.eos_token_id is not None:
        gen_kwargs["eos_token_id"] = tokenizer.eos_token_id

    for start in range(0, n, batch_size):
        chunk_idx = order[start : start + batch_size]
        chunk_prompts = [prompt_ids_list[i] for i in chunk_idx]
        max_len = max(len(p) for p in chunk_prompts)

        input_ids = torch.full((len(chunk_idx), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(chunk_idx), max_len), dtype=torch.long, device=device)
        for row, p in enumerate(chunk_prompts):
            L = len(p)
            input_ids[row, max_len - L :] = torch.tensor(p, dtype=torch.long, device=device)
            attn_mask[row, max_len - L :] = 1

        torch.manual_seed(seed + start)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + start)

        gen = model.generate(input_ids=input_ids, attention_mask=attn_mask, **gen_kwargs)
        comp_part = gen[:, max_len:].detach().cpu()

        eos_ids = set()
        if isinstance(tokenizer.eos_token_id, int):
            eos_ids.add(tokenizer.eos_token_id)
        elif isinstance(tokenizer.eos_token_id, (list, tuple)):
            eos_ids.update(tokenizer.eos_token_id)

        for row, orig_i in enumerate(chunk_idx):
            raw_toks = comp_part[row].tolist()
            # Strip trailing padding and truncate right after first EOS
            trimmed: list[int] = []
            for tok in raw_toks:
                if tok == pad_id and tok not in eos_ids:
                    break
                trimmed.append(int(tok))
                if tok in eos_ids:
                    break
            text = tokenizer.decode(trimmed, skip_special_tokens=True)
            outputs[orig_i] = (trimmed, text)

    return [o if o is not None else ([], "") for o in outputs]


def forward_logprobs_and_entropy(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_mask: torch.Tensor,
    need_entropy: bool = True,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Memory-efficient per-token completion log-probs and detached entropies in ONE forward pass.

    Chunks log_softmax along sequence length so 150k-vocab models (Qwen3/Gemma 4) never spike VRAM!
    """
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[:, :-1, :]          # (B, S-1, V) in bf16
    targets = input_ids[:, 1:]              # (B, S-1)
    comp_m = completion_mask[:, 1:].float() # (B, S-1)

    B, T, _ = logits.shape
    lp_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []

    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        c_logits = logits[:, start:end, :].float()
        c_targets = targets[:, start:end]
        c_mask = comp_m[:, start:end]
        c_lse = torch.logsumexp(c_logits, dim=-1)
        c_tgt_logit = c_logits.gather(-1, c_targets.unsqueeze(-1)).squeeze(-1)
        c_lp = (c_tgt_logit - c_lse) * c_mask
        lp_chunks.append(c_lp)

        if need_entropy:
            with torch.no_grad():
                c_logp = c_logits - c_lse.unsqueeze(-1)
                c_ent = -(torch.exp(c_logp) * c_logp).sum(dim=-1) * c_mask
                ent_chunks.append(c_ent)

    tok_log_probs = torch.cat(lp_chunks, dim=1)
    entropies = torch.cat(ent_chunks, dim=1) if need_entropy else None
    return tok_log_probs, entropies


def _pad_rollout_microbatch(
    batch: Sequence[RolloutRecord],
    pad_id: int,
    device: str,
) -> dict[str, torch.Tensor]:
    longest = max(len(r.prompt_token_ids) + len(r.completion_token_ids) for r in batch)
    B = len(batch)
    input_ids = torch.full((B, longest), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, longest), dtype=torch.long)
    completion_mask = torch.zeros((B, longest), dtype=torch.float32)
    contrastive_w = torch.ones((B, longest - 1), dtype=torch.float32)
    old_lp = torch.zeros((B, longest - 1), dtype=torch.float32)
    has_old_lp = torch.zeros(B, dtype=torch.bool)
    advantages = torch.zeros(B, dtype=torch.float32)
    sample_weights = torch.ones(B, dtype=torch.float32)

    for row, rec in enumerate(batch):
        p = rec.prompt_token_ids
        c = rec.completion_token_ids
        seq = p + c
        L_p = len(p)
        L_s = len(seq)
        input_ids[row, :L_s] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row, :L_s] = 1
        completion_mask[row, L_p:L_s] = 1.0
        advantages[row] = float(rec.advantage)
        sample_weights[row] = float(rec.sample_weight)
        # Shifted indices in logits[:, :-1] correspond to positions [L_p - 1 : L_s - 1]
        c_start = max(0, L_p - 1)
        c_end = max(c_start, L_s - 1)
        c_len = c_end - c_start
        if rec.contrastive_weights is not None and c_len > 0:
            arr = rec.contrastive_weights[:c_len]
            contrastive_w[row, c_start : c_start + len(arr)] = torch.from_numpy(arr.astype(np.float32))
        if rec.old_log_probs is not None and c_len > 0:
            lp_slice = rec.old_log_probs[:c_len]
            old_lp[row, c_start : c_start + len(lp_slice)] = torch.tensor(lp_slice, dtype=torch.float32)
            has_old_lp[row] = True

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "completion_mask": completion_mask.to(device),
        "contrastive_w": contrastive_w.to(device),
        "old_lp": old_lp.to(device),
        "has_old_lp": has_old_lp.to(device),
        "advantages": advantages.to(device),
        "sample_weights": sample_weights.to(device),
    }


def compute_host_rlvr_loss(
    host_loss: HostLossMode,
    curr_lp: torch.Tensor,
    old_lp: torch.Tensor,
    comp_mask: torch.Tensor,
    advantages: torch.Tensor,
    token_weights: torch.Tensor,
    sample_weights: torch.Tensor,
    const_length_norm: float,
    total_batch_rollouts: int,
    total_batch_tokens: int,
) -> tuple[torch.Tensor, float]:
    """Compute exact surrogate loss for GRPO, Dr. GRPO, DAPO, or GSPO (all loss-agnostic to advantages & token weights!)."""
    log_ratio = (curr_lp - old_lp).clamp(-10.0, 10.0)
    adv_tok = advantages.unsqueeze(1)              # (B, 1)
    sw = sample_weights.unsqueeze(1)               # (B, 1)
    eff_mask = comp_mask * token_weights           # (B, T)

    if host_loss in ("gspo", "luspo"):
        # GSPO (Qwen3, arXiv:2507.18071) & LUSPO (arXiv:2602.05261):
        # Sequence-level geometric-mean IS ratio s_i = exp(mean_t log_ratio_t).
        denom_len = comp_mask.sum(dim=1).clamp_min(1.0)
        seq_log_ratio = (log_ratio * eff_mask).sum(dim=1) / denom_len
        s_i = torch.exp(seq_log_ratio.clamp(-5.0, 5.0))
        eps_lo_eff, eps_hi_eff = 0.015, 0.020
        s_clipped = torch.clamp(s_i, 1.0 - eps_lo_eff, 1.0 + eps_hi_eff)
        surr1 = s_i * advantages
        surr2 = s_clipped * advantages
        seq_obj = torch.minimum(surr1, surr2) * sample_weights
        if host_loss == "luspo":
            # LUSPO scales each sequence objective by its length to remove sequence-length bias
            loss = -(seq_obj * denom_len).sum() / max(1.0, float(total_batch_tokens))
        else:
            loss = -seq_obj.sum() / max(1.0, float(total_batch_rollouts))
        with torch.no_grad():
            approx_kl = float(
                ((torch.exp(-log_ratio) - 1.0 + log_ratio) * comp_mask).sum().item()
                / max(1.0, comp_mask.sum().item())
            )
        return loss, approx_kl

    # Token-level importance ratio (GRPO, Dr. GRPO, DAPO, CISPO, SAPO)
    ratio = torch.exp(log_ratio)
    if host_loss == "cispo":
        # MiniMax-M1 CISPO (arXiv:2506.13585): detach clipped IS weight, multiply by A * log_pi
        w_is = torch.clamp(ratio, 1.0 - 0.20, 1.0 + 0.28).detach()
        tok_obj = w_is * adv_tok * curr_lp * eff_mask * sw
        loss = -tok_obj.sum() / max(1.0, float(total_batch_tokens))
    elif host_loss == "sapo":
        # Soft Adaptive Policy Optimization (arXiv:2511.20347): smooth sigmoid trust gate
        tau_pos, tau_neg = 1.0, 1.05
        tau = torch.where(adv_tok > 0.0, tau_pos, tau_neg)
        gate = torch.sigmoid(tau * (ratio - 1.0)) * (4.0 / tau)
        tok_obj = gate * adv_tok * eff_mask * sw
        loss = -tok_obj.sum() / max(1.0, float(total_batch_tokens))
    else:
        if host_loss == "dapo":
            eps_lo, eps_hi = 0.20, 0.28  # DAPO Clip-Higher!
        else:
            eps_lo, eps_hi = 0.20, 0.20

        clipped = torch.clamp(ratio, 1.0 - eps_lo, 1.0 + eps_hi)
        tok_obj = torch.minimum(ratio * adv_tok, clipped * adv_tok) * eff_mask * sw

        if host_loss == "grpo":
            seq_lens = comp_mask.sum(dim=1).clamp_min(1.0)
            seq_obj = tok_obj.sum(dim=1) / seq_lens
            loss = -seq_obj.sum() / max(1.0, float(total_batch_rollouts))
        elif host_loss == "dr_grpo":
            loss = -tok_obj.sum() / max(1.0, float(total_batch_rollouts) * const_length_norm)
        elif host_loss == "dapo":
            loss = -tok_obj.sum() / max(1.0, float(total_batch_tokens))
        else:
            raise ValueError(f"Unknown host_loss: {host_loss}")

    with torch.no_grad():
        # Schulman k3 unbiased KL estimator: exp(-log_r) - 1 + log_r >= 0
        approx_kl = float(
            ((torch.exp(-log_ratio) - 1.0 + log_ratio) * comp_mask).sum().item()
            / max(1.0, comp_mask.sum().item())
        )
    return loss, approx_kl


@torch.no_grad()
def evaluate_split(
    model,
    tokenizer,
    examples: Sequence[BenchmarkExample],
    prompt_template: str,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    seed: int,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Deterministic greedy evaluation returning accuracy, tokens, wall-clock, and per-example correctness."""
    t0 = time.perf_counter()
    prompt_ids = [
        build_chat_prompt_ids(tokenizer, ex.question, prompt_template, enable_thinking=enable_thinking)
        for ex in examples
    ]
    gens = batched_generate(
        model=model,
        tokenizer=tokenizer,
        prompt_ids_list=prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        batch_size=batch_size,
        device=device,
        seed=seed,
    )
    elapsed = time.perf_counter() - t0
    rows = []
    correct_n = 0
    tok_sum = 0
    for ex, (toks, text) in zip(examples, gens):
        ok = grade_answer(text, ex.target, domain=ex.domain)
        correct_n += int(ok)
        tok_sum += len(toks)
        rows.append(
            {
                "example_id": ex.example_id,
                "benchmark": ex.benchmark,
                "task_id": ex.task_id,
                "correct": bool(ok),
                "completion_tokens": len(toks),
                "prediction": text[:1000],
                "target": ex.target,
            }
        )
    n = len(examples)
    return {
        "n": n,
        "correct": correct_n,
        "accuracy": correct_n / n if n > 0 else 0.0,
        "mean_tokens": tok_sum / n if n > 0 else 0.0,
        "total_tokens": tok_sum,
        "wall_seconds": elapsed,
        "rows": rows,
    }


def build_preset_config(
    preset: str,
    host_loss: HostLossMode,
    k_max: int,
    args: argparse.Namespace,
) -> tuple[HostLossMode, BayesPlugConfig]:
    """Resolve named method preset into (host_loss, BayesPlugConfig)."""
    if preset == "standalone":
        # Pure upstream host algorithm!
        if host_loss == "grpo":
            cfg = BayesPlugConfig(
                baseline_mode="grpo",
                allocator_mode="uniform",
                use_token_credit=False,
                use_frontier_cache=False,
                k_max=k_max,
            )
        elif host_loss == "dr_grpo":
            cfg = BayesPlugConfig(
                baseline_mode="dr_grpo",
                allocator_mode="uniform",
                use_token_credit=False,
                use_frontier_cache=False,
                k_max=k_max,
            )
        elif host_loss == "dapo":
            cfg = BayesPlugConfig(
                baseline_mode="dr_grpo",  # DAPO uses group-mean advantages + Clip-Higher + Dynamic Sampling
                allocator_mode="dapo_dynamic",
                use_token_credit=False,
                use_frontier_cache=False,
                k_max=k_max,
            )
        elif host_loss in ("gspo", "cispo", "sapo", "luspo"):
            cfg = BayesPlugConfig(
                baseline_mode="grpo" if host_loss in ("gspo", "luspo") else "dr_grpo",
                allocator_mode="uniform",
                use_token_credit=False,
                use_frontier_cache=False,
                k_max=k_max,
            )
        else:
            raise ValueError(host_loss)
        return host_loss, cfg

    if preset == "spo":
        cfg = BayesPlugConfig(
            baseline_mode="spo",
            allocator_mode="uniform",
            use_feature_prior=False,
            use_task_hierarchy=False,
            auto_empirical_bayes_m0=False,
            prior_strength=2.0,
            use_token_credit=False,
            use_frontier_cache=False,
            k_max=k_max,
        )
        return host_loss, cfg

    if preset == "ebpo":
        cfg = BayesPlugConfig(
            baseline_mode="ebpo",
            allocator_mode="uniform",
            use_token_credit=False,
            use_frontier_cache=False,
            k_max=k_max,
        )
        return host_loss, cfg

    if preset == "james_stein":
        cfg = BayesPlugConfig(
            baseline_mode="james_stein",
            allocator_mode="uniform",
            use_token_credit=False,
            use_frontier_cache=False,
            k_max=k_max,
        )
        return host_loss, cfg

    if preset == "duet":
        cfg = BayesPlugConfig(
            baseline_mode="dr_grpo",
            allocator_mode="duet",
            length_cost_exponent=0.5,
            use_token_credit=False,
            use_frontier_cache=False,
            k_min=2,
            k_max=k_max,
        )
        return host_loss, cfg

    if preset == "vigor":
        cfg = BayesPlugConfig(
            baseline_mode="dr_grpo",
            allocator_mode="vigor",
            use_token_credit=False,
            use_frontier_cache=False,
            k_max=k_max,
        )
        return host_loss, cfg

    if preset in ("fork8020", "clip_cov"):
        # Wang et al. (NeurIPS 2025) 80/20 Forking Tokens / Cui et al. (2025) Clip-Cov
        cfg = BayesPlugConfig(
            baseline_mode="dr_grpo",
            allocator_mode="uniform",
            use_token_credit=False,
            use_frontier_cache=False,
            k_max=k_max,
        )
        return host_loss, cfg

    if preset == "duet_bayesplug":
        # Plug BayesPlug (CLOO + Grace-Gated v8 + CDEC + VFC-Anchor + KL-LR) directly into DUET's allocator
        cfg = BayesPlugConfig.for_host_loss(
            host_loss,
            baseline_mode=args.baseline_mode,
            allocator_mode="duet",
            length_cost_exponent=0.5,
            k_min=2,
            global_adv_norm=args.rms_adv_norm,
            all_zero_scale=args.all_zero_scale,
            mixed_group_boost=args.mixed_group_boost,
            all_one_efficiency_weight=args.all_one_eff_weight,
            kl_target=args.kl_target,
            use_token_credit=True,
            contrastive_strength=args.contrastive_strength,
            shared_prefix_discount=args.shared_prefix_discount,
            entropy_pos_strength=args.entropy_pos,
            entropy_neg_strength=args.entropy_neg,
            use_frontier_cache=args.use_vfc,
            vfc_replay_weight=args.vfc_weight,
            vfc_max_replays_per_step=args.vfc_max_replays,
            prior_strength=args.prior_strength,
            k_max=k_max,
        )
        return host_loss, cfg

    if preset == "volt_v1":
        cfg = BayesPlugConfig(
            baseline_mode="volt_v1",
            allocator_mode="bayes_single",
            use_feature_prior=False,
            kl_adaptive_forgetting=False,
            auto_empirical_bayes_m0=False,
            prior_strength=4.0,
            base_discount=0.92,
            use_token_credit=False,
            use_frontier_cache=False,
            k_max=k_max,
        )
        return host_loss, cfg

    if preset == "eapo":
        cfg = BayesPlugConfig(
            baseline_mode="dr_grpo",
            allocator_mode="uniform",
            use_token_credit=True,
            contrastive_strength=0.0,
            shared_prefix_discount=1.0,
            entropy_pos_strength=args.entropy_pos,
            entropy_neg_strength=args.entropy_neg,
            use_frontier_cache=False,
            k_max=k_max,
        )
        return host_loss, cfg

    if preset == "cloo_only":
        cfg = BayesPlugConfig.for_host_loss(
            host_loss,
            baseline_mode=args.baseline_mode,
            allocator_mode="uniform",
            use_token_credit=False,
            use_frontier_cache=False,
            prior_strength=args.prior_strength,
            k_max=k_max,
        )
        return host_loss, cfg

    if preset == "cloo_alloc":
        cfg = BayesPlugConfig.for_host_loss(
            host_loss,
            baseline_mode=args.baseline_mode,
            allocator_mode=args.allocator_mode,
            use_token_credit=False,
            use_frontier_cache=False,
            prior_strength=args.prior_strength,
            length_cost_exponent=args.length_cost_exponent,
            wave1_fraction=args.wave1_fraction,
            k_max=k_max,
        )
        return host_loss, cfg

    if preset == "cloo_cdec":
        cfg = BayesPlugConfig.for_host_loss(
            host_loss,
            baseline_mode=args.baseline_mode,
            allocator_mode="uniform",
            use_token_credit=True,
            contrastive_strength=args.contrastive_strength,
            shared_prefix_discount=args.shared_prefix_discount,
            entropy_pos_strength=args.entropy_pos,
            entropy_neg_strength=args.entropy_neg,
            use_frontier_cache=False,
            prior_strength=args.prior_strength,
            k_max=k_max,
        )
        return host_loss, cfg

    if preset == "bayes_plug":
        # Full multi-scale BayesPlug v5: CLOO + Efficiency-Contrastive All-1 + Mixed Frontier Boost +
        # All-Zero Trust Damping + KL-Targeted Gain + Anti-Memorization Frontier Allocation + CDEC + VFC-Anchor!
        cfg = BayesPlugConfig.for_host_loss(
            host_loss,
            baseline_mode=args.baseline_mode,
            allocator_mode=args.allocator_mode,
            frontier_revisit_frac=args.frontier_revisit_frac,
            frontier_cooldown_steps=args.frontier_cooldown,
            global_adv_norm=args.rms_adv_norm,
            all_zero_scale=args.all_zero_scale,
            mixed_group_boost=args.mixed_group_boost,
            all_one_efficiency_weight=args.all_one_eff_weight,
            kl_target=args.kl_target,
            use_token_credit=True,
            contrastive_strength=args.contrastive_strength,
            shared_prefix_discount=args.shared_prefix_discount,
            entropy_pos_strength=args.entropy_pos,
            entropy_neg_strength=args.entropy_neg,
            use_frontier_cache=args.use_vfc,
            vfc_replay_weight=args.vfc_weight,
            vfc_max_replays_per_step=args.vfc_max_replays,
            prior_strength=args.prior_strength,
            length_cost_exponent=args.length_cost_exponent,
            wave1_fraction=args.wave1_fraction,
            k_max=k_max,
            length_dual=LengthDualConfig(
                enabled=args.length_dual,
                target_length=args.target_length,
                max_length=float(args.max_new_tokens),
            ),
        )
        return host_loss, cfg

    raise ValueError(f"Unknown preset: {preset}")


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 1. Load leakage-free dataset
    if args.suite == "math":
        splits = load_suite1_math(
            max_train=args.max_train,
            max_dev=args.max_dev,
            seed=42,  # frozen split seed across ALL methods!
        )
        train_examples = splits["train"]
        dev_examples = splits["dev"]
        test_suites = {
            "math500": splits["test_math500"],
            "gsm8k": splits["test_gsm8k"],
        }
        if splits["test_aime24"]:
            test_suites["aime24"] = splits["test_aime24"]
        prompt_template = args.prompt_template or "concise_cot"
    elif args.suite == "bbh":
        splits = load_suite2_bbh()
        train_examples = splits["train"]
        val_all = splits["val_seen"] + splits["val_unseen"]
        if args.max_dev > 0 and len(val_all) > args.max_dev:
            # Stratified deterministic subsample across all 27 BBH tasks (seen + unseen)
            by_t: dict[str, list[BenchmarkExample]] = defaultdict(list)
            for ex in val_all:
                by_t[ex.task_id].append(ex)
            per_t = max(1, args.max_dev // max(1, len(by_t)))
            dev_examples = []
            for tid in sorted(by_t):
                dev_examples.extend(by_t[tid][:per_t])
            dev_examples = dev_examples[: args.max_dev]
        else:
            dev_examples = val_all
        test_suites = {
            "bbh_seen": splits["test_seen"],
            "bbh_unseen": splits["test_unseen"],
        }
        prompt_template = args.prompt_template or "bbh_concise_cot"
    elif args.suite == "code":
        splits = load_suite3_code(seed=args.seed)
        train_examples = splits["train"][: args.max_train] if args.max_train > 0 else splits["train"]
        dev_examples = splits["dev"][: args.max_dev] if args.max_dev > 0 else splits["dev"]
        test_suites = {
            "mbpp_test": splits["test_mbpp"],
            "humaneval": splits["test_humaneval"],
        }
        prompt_template = args.prompt_template or "code_python"
    else:
        raise ValueError(f"Unknown suite: {args.suite}")

    if args.prompt_file:
        prompt_template = Path(args.prompt_file).read_text(encoding="utf-8").strip()

    print(
        f"[BayesPlug] Suite={args.suite} | Model={args.model} | Host={args.host_loss} | "
        f"Preset={args.preset} | Seed={args.seed} | Train={len(train_examples)} | Dev={len(dev_examples)}",
        flush=True,
    )

    # 2. Load model + tokenizer + LoRA
    use_remote = False
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=use_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    use_eager = ("gemma-4" in args.model.lower()) or ("gemma4" in args.model.lower())
    attn_impl = "eager" if (use_eager or not torch.cuda.is_available()) else "sdpa"
    load_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "device_map": device if not args.load_in_4bit else {"": 0},
        "attn_implementation": attn_impl,
        "trust_remote_code": use_remote,
    }
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig  # type: ignore

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.config.use_cache = True
    if args.load_in_4bit:
        from peft import prepare_model_for_kbit_training  # type: ignore

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.grad_checkpointing
        )
    elif args.grad_checkpointing:
        model.gradient_checkpointing_enable()

    base_targets = {"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "gate_proj", "up_proj", "gate_up_proj", "down_proj"}
    matched_linear_names = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and name.split(".")[-1] in base_targets
        and ("vision_tower" not in name)
        and ("audio_tower" not in name)
    ]
    lora_targets = matched_linear_names if matched_linear_names else sorted(base_targets)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=lora_targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    host_loss, bp_cfg = build_preset_config(args.preset, args.host_loss, args.k_max, args)
    tracker = HierarchicalBayesTracker(bp_cfg)
    dual = LengthDualController(bp_cfg.length_dual)
    vfc = VerifiedFrontierCache(bp_cfg)

    # Pre-tokenize training pool & register prompts with zero-cost features
    ex_by_pid: dict[str, BenchmarkExample] = {}
    prompt_toks_by_pid: dict[str, list[int]] = {}
    all_pids: list[str] = []
    for ex in train_examples:
        toks = build_chat_prompt_ids(
            tokenizer, ex.question, prompt_template, enable_thinking=args.enable_thinking
        )
        if len(toks) > args.max_prompt_tokens:
            continue
        ex_by_pid[ex.example_id] = ex
        prompt_toks_by_pid[ex.example_id] = toks
        all_pids.append(ex.example_id)
        tracker.register_prompt(ex.example_id, prompt_text=ex.question, task_id=ex.task_id)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.99),
        weight_decay=0.01,
    )

    # Optional Base (Step 0) dev evaluation
    metrics_log: list[dict[str, Any]] = []
    best_dev_acc = -1.0
    best_step = 0
    best_adapter_dir = out_dir / "best_adapter"
    milestone_targets = sorted(
        int(x.strip()) for x in args.save_milestones.split(",") if x.strip()
    )
    saved_milestones: set[int] = set()

    if not args.skip_base_eval:
        base_dev = evaluate_split(
            model,
            tokenizer,
            dev_examples,
            prompt_template,
            max_new_tokens=args.eval_max_new_tokens,
            batch_size=args.eval_batch_size,
            device=device,
            seed=args.seed,
            enable_thinking=args.enable_thinking,
        )
        print(
            f"[Step 0 / Base] Dev acc={100*base_dev['accuracy']:.2f}% "
            f"({base_dev['correct']}/{base_dev['n']}) | mean_tok={base_dev['mean_tokens']:.1f}",
            flush=True,
        )
        best_dev_acc = base_dev["accuracy"]
        model.save_pretrained(best_adapter_dir)
        metrics_log.append(
            {
                "step": 0,
                "cum_gen_tokens": 0,
                "wall_seconds": 0.0,
                "dev_accuracy": base_dev["accuracy"],
                "dev_mean_tokens": base_dev["mean_tokens"],
            }
        )

    rng = random.Random(args.seed)
    cursor: list[str] = []

    def draw_prompts(count: int) -> list[str]:
        nonlocal cursor
        chosen: list[str] = []
        seen: set[str] = set()
        while len(chosen) < count and len(seen) < len(all_pids):
            if not cursor:
                cursor = list(all_pids)
                rng.shuffle(cursor)
            pid = cursor.pop()
            if pid not in seen:
                seen.add(pid)
                chosen.append(pid)
        return chosen

    def run_generation_map(alloc: dict[str, int], step_seed: int, wave: int) -> list[RolloutRecord]:
        reqs: list[tuple[str, list[int]]] = []
        for pid, k in sorted(alloc.items()):
            pt = prompt_toks_by_pid[pid]
            for _ in range(k):
                reqs.append((pid, pt))
        if not reqs:
            return []
        gens = batched_generate(
            model=model,
            tokenizer=tokenizer,
            prompt_ids_list=[p for _, p in reqs],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            batch_size=args.gen_batch_size,
            device=device,
            seed=step_seed,
        )
        recs: list[RolloutRecord] = []
        for (pid, pt), (ctoks, ctext) in zip(reqs, gens):
            ex = ex_by_pid[pid]
            rew = 1.0 if grade_answer(ctext, ex.target, domain=ex.domain) else 0.0
            recs.append(
                RolloutRecord(
                    prompt_id=pid,
                    example=ex,
                    prompt_token_ids=pt,
                    completion_token_ids=ctoks,
                    completion_text=ctext,
                    reward=rew,
                    wave=wave,
                )
            )
        return recs

    cum_gen_tokens = 0
    cum_discarded_tokens = 0
    t_train_start = time.perf_counter()
    last_kl: float | None = None
    kl_gain: float = 1.0
    step = 0

    while step < args.max_steps and cum_gen_tokens < args.max_train_tokens:
        step_t0 = time.perf_counter()
        step += 1

        # Determine rollout budget for this step
        rollout_budget = args.rollout_budget
        g_size = args.group_size

        # ------------------------------------------------------------------
        # STAGE A: Rollout Allocation & Generation + Advantage Computation
        # ------------------------------------------------------------------
        train_records: list[RolloutRecord] = []
        all_observed_records: list[RolloutRecord] = []
        step_alloc_total: dict[str, int] = defaultdict(int)
        nonzero_frac = 0.0

        if bp_cfg.allocator_mode == "bayes_two_wave":
            # Candidate pool is broader than uniform (rollout_budget / 2 prompts probed in Wave 1!)
            n_cand = min(len(all_pids), max(4, int(round(rollout_budget * bp_cfg.wave1_fraction))))
            cand_pids = draw_prompts(n_cand)
            snap1 = tracker.snapshot(prompt_ids=cand_pids)

            alloc1 = plan_wave1_allocation(
                candidate_pids=cand_pids,
                total_rollout_budget=rollout_budget,
                snapshot=snap1,
                config=bp_cfg,
                least_recently_sampled=tracker.least_recently_sampled(cand_pids),
            )
            recs1 = run_generation_map(alloc1, step_seed=args.seed * 10000 + step * 10 + 1, wave=1)
            all_observed_records.extend(recs1)
            for pid, k in alloc1.items():
                step_alloc_total[pid] += k

            # Wave-1 advantages strictly under F_{t-1} snapshot (Theorem 1!)
            adv1 = compute_advantages(
                prompt_ids=[r.prompt_id for r in recs1],
                rewards=[r.reward for r in recs1],
                lengths=[len(r.completion_token_ids) for r in recs1],
                snapshot=snap1,
                config=bp_cfg,
                length_dual=dual,
                global_reward_mean=tracker.global_reward_mean,
                global_reward_var=tracker.global_reward_var,
            )
            for r, a, b in zip(recs1, adv1.advantages, adv1.baselines):
                r.advantage = float(a)
                r.baseline = float(b)

            # Wave 2: conditioned strictly on G_1 (Wave-1 outcomes)!
            rem_budget = max(0, rollout_budget - len(recs1))
            recs2: list[RolloutRecord] = []
            if rem_budget > 0 and recs1:
                w1_outcomes: dict[str, list[tuple[float, int]]] = defaultdict(list)
                w1_rewards_map: dict[str, list[float]] = defaultdict(list)
                for r in recs1:
                    w1_outcomes[r.prompt_id].append((r.reward, len(r.completion_token_ids)))
                    w1_rewards_map[r.prompt_id].append(r.reward)
                snap2 = tracker.snapshot_with_wave1(w1_outcomes, prompt_ids=list(alloc1.keys()))
                alloc2 = plan_wave2_allocation(
                    wave1_allocation=alloc1,
                    remaining_budget=rem_budget,
                    g1_snapshot=snap2,
                    config=bp_cfg,
                    wave1_rewards_by_prompt=w1_rewards_map,
                )
                recs2 = run_generation_map(alloc2, step_seed=args.seed * 10000 + step * 10 + 2, wave=2)
                all_observed_records.extend(recs2)
                for pid, k in alloc2.items():
                    step_alloc_total[pid] += k
                if recs2:
                    # Wave-2 advantages strictly under G_1 snapshot (Corollary 1.1!)
                    adv2 = compute_advantages(
                        prompt_ids=[r.prompt_id for r in recs2],
                        rewards=[r.reward for r in recs2],
                        lengths=[len(r.completion_token_ids) for r in recs2],
                        snapshot=snap2,
                        config=bp_cfg,
                        length_dual=dual,
                        global_reward_mean=tracker.global_reward_mean,
                        global_reward_var=tracker.global_reward_var,
                    )
                    for r, a, b in zip(recs2, adv2.advantages, adv2.baselines):
                        r.advantage = float(a)
                        r.baseline = float(b)

            train_records = recs1 + recs2

        elif bp_cfg.allocator_mode in ("bayes_single", "bayes_frontier"):
            n_cand = min(len(all_pids), max(6, rollout_budget // 2))
            if bp_cfg.allocator_mode == "bayes_frontier" and bp_cfg.frontier_revisit_frac > 0.0:
                # Select up to `frontier_revisit_frac` from previously-observed high-uncertainty frontier prompts
                # (strictly F_{t-1}-measurable -> Theorem 1 exact unbiasedness preserved!).
                n_rev = int(round(n_cand * bp_cfg.frontier_revisit_frac))
                seen_eligible = [
                    pid
                    for pid in all_pids
                    if (tracker.states[pid].wins + tracker.states[pid].losses) > 0.0
                    and tracker.states[pid].last_sampled_iteration <= tracker.iteration - bp_cfg.frontier_cooldown_steps
                    # Anti-memorization: never revisit already-mastered (>=75% empirical) prompts!
                    and (
                        tracker.states[pid].wins
                        / max(1e-6, tracker.states[pid].wins + tracker.states[pid].losses)
                    )
                    < 0.75
                ]
                revisit_pids: list[str] = []
                if seen_eligible and n_rev > 0:
                    seen_snap = tracker.snapshot(prompt_ids=seen_eligible)
                    seen_eligible.sort(key=lambda p: (-seen_snap.allocation_score(p), p))
                    revisit_pids = seen_eligible[:n_rev]
                fresh_needed = max(1, n_cand - len(revisit_pids))
                fresh_pids = [p for p in draw_prompts(fresh_needed + len(revisit_pids)) if p not in set(revisit_pids)][:fresh_needed]
                cand_pids = revisit_pids + fresh_pids
            else:
                cand_pids = draw_prompts(n_cand)

            snap = tracker.snapshot(prompt_ids=cand_pids)
            scores = {pid: snap.allocation_score(pid) for pid in cand_pids}
            alloc = waterfill_allocate(
                scores=scores,
                budget=rollout_budget,
                k_max=bp_cfg.k_max,
                k_min=bp_cfg.k_min,
                floor_fraction=bp_cfg.floor_fraction,
                least_recently_sampled=tracker.least_recently_sampled(cand_pids),
            )
            # ONE single GPU-saturated batched_generate call -> ~2x faster wall-clock than split waves!
            recs = run_generation_map(alloc, step_seed=args.seed * 10000 + step * 10, wave=1)
            all_observed_records.extend(recs)
            step_alloc_total.update(alloc)
            adv = compute_advantages(
                prompt_ids=[r.prompt_id for r in recs],
                rewards=[r.reward for r in recs],
                lengths=[len(r.completion_token_ids) for r in recs],
                snapshot=snap,
                config=bp_cfg,
                length_dual=dual,
                global_reward_mean=tracker.global_reward_mean,
                global_reward_var=tracker.global_reward_var,
            )
            for r, a, b in zip(recs, adv.advantages, adv.baselines):
                r.advantage = float(a)
                r.baseline = float(b)
            train_records = recs

        elif bp_cfg.allocator_mode == "dapo_dynamic":
            # Faithful DAPO Dynamic Sampling: sample groups of g_size, discard all-0/all-1 groups,
            # resample up to max_waves until target_groups non-degenerate groups collected.
            # ALL discarded tokens are faithfully counted in cum_gen_tokens!
            target_groups = max(1, rollout_budget // g_size)
            kept: list[RolloutRecord] = []
            kept_groups = 0
            for wave_i in range(4):
                missing = target_groups - kept_groups
                if missing <= 0:
                    break
                pids = draw_prompts(missing)
                alloc = {pid: g_size for pid in pids}
                recs = run_generation_map(alloc, step_seed=args.seed * 10000 + step * 10 + wave_i, wave=wave_i + 1)
                all_observed_records.extend(recs)
                by_p: dict[str, list[RolloutRecord]] = defaultdict(list)
                for r in recs:
                    by_p[r.prompt_id].append(r)
                for pid, grp in by_p.items():
                    rset = {int(r.reward > 0.5) for r in grp}
                    if len(rset) > 1:
                        kept.extend(grp)
                        step_alloc_total[pid] += len(grp)
                        kept_groups += 1
                    else:
                        cum_discarded_tokens += sum(len(r.completion_token_ids) for r in grp)
            if kept:
                adv = compute_advantages(
                    prompt_ids=[r.prompt_id for r in kept],
                    rewards=[r.reward for r in kept],
                    lengths=[len(r.completion_token_ids) for r in kept],
                    snapshot=None,
                    config=bp_cfg,
                    length_dual=dual,
                )
                for r, a, b in zip(kept, adv.advantages, adv.baselines):
                    r.advantage = float(a)
                    r.baseline = float(b)
            train_records = kept

        elif bp_cfg.allocator_mode == "duet":
            # DUET-style cost-weighted Neyman allocation with k_min=2 and within-group mean
            n_cand = min(len(all_pids), max(2, rollout_budget // 3))
            cand_pids = draw_prompts(n_cand)
            snap = tracker.snapshot(prompt_ids=cand_pids)
            scores = {pid: snap.allocation_score(pid) for pid in cand_pids}
            alloc = waterfill_allocate(scores=scores, budget=rollout_budget, k_max=bp_cfg.k_max, k_min=2)
            recs = run_generation_map(alloc, step_seed=args.seed * 10000 + step * 10, wave=1)
            all_observed_records.extend(recs)
            step_alloc_total.update(alloc)
            adv = compute_advantages(
                prompt_ids=[r.prompt_id for r in recs],
                rewards=[r.reward for r in recs],
                lengths=[len(r.completion_token_ids) for r in recs],
                snapshot=snap,
                config=bp_cfg,
                length_dual=dual,
            )
            for r, a, b in zip(recs, adv.advantages, adv.baselines):
                r.advantage = float(a)
                r.baseline = float(b)
            train_records = recs

        elif bp_cfg.allocator_mode == "vigor":
            # VIGOR-style 2-wave progressive variance-guided allocation with pooled empirical group mean
            n_cand = min(len(all_pids), max(2, rollout_budget // 4))
            cand_pids = draw_prompts(n_cand)
            alloc1 = {pid: 2 for pid in cand_pids}
            recs1 = run_generation_map(alloc1, step_seed=args.seed * 10000 + step * 10 + 1, wave=1)
            all_observed_records.extend(recs1)
            for pid, k in alloc1.items():
                step_alloc_total[pid] += k
            rem = max(0, rollout_budget - len(recs1))
            recs2 = []
            if rem > 0:
                by_p1: dict[str, list[float]] = defaultdict(list)
                for r in recs1:
                    by_p1[r.prompt_id].append(r.reward)
                var_scores = {
                    pid: (1.0 if len(set(rs)) > 1 else 0.15) for pid, rs in by_p1.items()
                }
                alloc2 = waterfill_allocate(var_scores, budget=rem, k_max=max(1, bp_cfg.k_max - 2))
                recs2 = run_generation_map(alloc2, step_seed=args.seed * 10000 + step * 10 + 2, wave=2)
                all_observed_records.extend(recs2)
                for pid, k in alloc2.items():
                    step_alloc_total[pid] += k
            pooled = recs1 + recs2
            adv = compute_advantages(
                prompt_ids=[r.prompt_id for r in pooled],
                rewards=[r.reward for r in pooled],
                lengths=[len(r.completion_token_ids) for r in pooled],
                snapshot=None,
                config=bp_cfg,
                length_dual=dual,
            )
            for r, a, b in zip(pooled, adv.advantages, adv.baselines):
                r.advantage = float(a)
                r.baseline = float(b)
            train_records = pooled

        else:
            # Uniform group allocation (GRPO, Dr. GRPO, GSPO, SPO, EBPO, James-Stein, EAPO, CLOO-only)
            n_groups = max(1, rollout_budget // g_size)
            pids = draw_prompts(n_groups)
            alloc = {pid: g_size for pid in pids}
            snap = tracker.snapshot(prompt_ids=pids)
            recs = run_generation_map(alloc, step_seed=args.seed * 10000 + step * 10, wave=1)
            all_observed_records.extend(recs)
            step_alloc_total.update(alloc)
            adv = compute_advantages(
                prompt_ids=[r.prompt_id for r in recs],
                rewards=[r.reward for r in recs],
                lengths=[len(r.completion_token_ids) for r in recs],
                snapshot=snap,
                config=bp_cfg,
                length_dual=dual,
                global_reward_mean=tracker.global_reward_mean,
                global_reward_var=tracker.global_reward_var,
            )
            for r, a, b in zip(recs, adv.advantages, adv.baselines):
                r.advantage = float(a)
                r.baseline = float(b)
            train_records = recs

        step_gen_tokens = sum(len(r.completion_token_ids) for r in all_observed_records)
        cum_gen_tokens += step_gen_tokens

        # ------------------------------------------------------------------
        # STAGE B: Verified Frontier Cache (VFC) All-0 Rescue + CDEC Token Credit
        # ------------------------------------------------------------------
        rescued_n = 0
        if bp_cfg.use_frontier_cache and train_records:
            by_p_rew: dict[str, list[float]] = defaultdict(list)
            for r in train_records:
                by_p_rew[r.prompt_id].append(r.reward)
            all_zero_pids = [pid for pid, rs in by_p_rew.items() if max(rs) <= 0.5]
            rescues = vfc.select_rescues(all_zero_pids, current_step=step)
            snap_rescue = tracker.snapshot(prompt_ids=[vt.prompt_id for vt in rescues]) if rescues else None
            for vt in rescues:
                post = snap_rescue.get(vt.prompt_id) if snap_rescue else None
                b_val = post.baseline if post is not None else 0.5
                train_records.append(
                    RolloutRecord(
                        prompt_id=vt.prompt_id,
                        example=ex_by_pid[vt.prompt_id],
                        prompt_token_ids=prompt_toks_by_pid[vt.prompt_id],
                        completion_token_ids=vt.completion_token_ids,
                        completion_text=vt.completion_text,
                        reward=1.0,
                        advantage=max(0.15, 1.0 - b_val),
                        baseline=b_val,
                        old_log_probs=vt.old_log_probs,
                        sample_weight=bp_cfg.vfc_replay_weight,
                        wave=0,
                    )
                )
                rescued_n += 1

        if train_records:
            anchors = vfc.positive_anchors_for([r.prompt_id for r in train_records], current_step=step)
            c_weights = compute_contrastive_token_weights(
                prompt_ids=[r.prompt_id for r in train_records],
                completion_token_ids=[r.completion_token_ids for r in train_records],
                rewards=[r.reward for r in train_records],
                advantages=[r.advantage for r in train_records],
                config=bp_cfg,
                extra_positive_tokens_by_prompt=anchors,
            )
            for rec, cw in zip(train_records, c_weights):
                rec.contrastive_weights = cw

        # ------------------------------------------------------------------
        # STAGE C: Multi-Epoch Clipped Policy Gradient Update (mu_epochs >= 2)
        # ------------------------------------------------------------------
        informative = [r for r in train_records if abs(r.advantage) > 1e-6 and len(r.completion_token_ids) > 0]
        nonzero_frac = len(informative) / max(1, len(train_records))

        # Precompute detached old_log_probs once under pi_{theta_old} so clipping & KL are exact!
        pad_id = tokenizer.pad_token_id
        if informative:
            model.eval()
            with torch.no_grad():
                for start in range(0, len(informative), args.train_microbatch):
                    mb = informative[start : start + args.train_microbatch]
                    need_old = [r for r in mb if r.old_log_probs is None]
                    if not need_old:
                        continue
                    pack = _pad_rollout_microbatch(need_old, pad_id, device)
                    lp, _ = forward_logprobs_and_entropy(
                        model,
                        pack["input_ids"],
                        pack["attention_mask"],
                        pack["completion_mask"],
                        need_entropy=False,
                    )
                    lp_cpu = lp.detach().cpu()
                    for row, rec in enumerate(need_old):
                        c_start = max(0, len(rec.prompt_token_ids) - 1)
                        c_len = len(rec.completion_token_ids)
                        rec.old_log_probs = lp_cpu[row, c_start : c_start + c_len].tolist()

        # Perform `args.ppo_epochs` gradient updates (default 2) so DAPO/GSPO/GRPO clipping genuinely engages!
        loss_val = 0.0
        kl_vals: list[float] = []
        kl_guard_aborted = False
        grad_norm_val = 0.0
        mean_entropy_val = 0.0
        if informative:
            total_rollouts_norm = len(train_records)
            total_tokens_norm = sum(len(r.completion_token_ids) for r in informative)
            batch_mean_adv = float(np.mean([r.advantage for r in informative]))
            # True AdamW-aware KL-targeted LR controller (unlike advantage scaling, which AdamW cancels!)
            lr_mult = kl_gain if (args.preset in ("bayes_plug", "duet_bayesplug") and bp_cfg.kl_target > 0.0) else 1.0
            lr_now = args.lr * min(1.0, step / max(1, args.warmup_steps)) * lr_mult
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            model.train()
            for ppo_ep in range(args.ppo_epochs):
                optimizer.zero_grad(set_to_none=True)
                ep_loss = 0.0
                ent_acc = []
                ep_kl_vals: list[float] = []
                for start in range(0, len(informative), args.train_microbatch):
                    mb = informative[start : start + args.train_microbatch]
                    pack = _pad_rollout_microbatch(mb, pad_id, device)
                    curr_lp, tok_ent = forward_logprobs_and_entropy(
                        model,
                        pack["input_ids"],
                        pack["attention_mask"],
                        pack["completion_mask"],
                        need_entropy=True,
                    )
                    comp_m_shift = pack["completion_mask"][:, 1:]
                    if tok_ent is not None:
                        ent_acc.append(
                            float((tok_ent * comp_m_shift).sum().item() / max(1.0, comp_m_shift.sum().item()))
                        )
                    if args.preset == "fork8020":
                        # Wang et al. (NeurIPS 2025) Beyond the 80/20 Rule: top-20% high-entropy forking tokens
                        with torch.no_grad():
                            ent_ref = tok_ent.detach() if tok_ent is not None else torch.zeros_like(curr_lp)
                            tok_w = torch.zeros_like(curr_lp)
                            for r_idx in range(curr_lp.size(0)):
                                valid = comp_m_shift[r_idx] > 0.5
                                nv = int(valid.sum().item())
                                if nv <= 0:
                                    continue
                                k_top = max(1, int(math.ceil(0.20 * nv)))
                                thresh = torch.topk(ent_ref[r_idx, valid], k_top).values[-1]
                                keep = valid & (ent_ref[r_idx] >= thresh)
                                n_keep = max(1.0, float(keep.sum().item()))
                                tok_w[r_idx, keep] = float(nv) / n_keep
                    elif args.preset == "clip_cov":
                        # Cui et al. (2025) Entropy Mechanism Clip-Cov: mask top-2% positive covariance tokens
                        with torch.no_grad():
                            valid_all = comp_m_shift > 0.5
                            nv_all = int(valid_all.sum().item())
                            tok_w = torch.ones_like(curr_lp) * comp_m_shift
                            if nv_all >= 10:
                                lp_v = curr_lp.detach()[valid_all]
                                adv_v = pack["advantages"].unsqueeze(1).expand_as(curr_lp).detach()[valid_all]
                                cov = (lp_v - lp_v.mean()) * (adv_v - batch_mean_adv)
                                pos_idx = torch.nonzero(cov > 0.0, as_tuple=False).squeeze(-1)
                                k_clip = max(1, int(math.ceil(0.02 * nv_all)))
                                if pos_idx.numel() > 0:
                                    k_eff = min(k_clip, int(pos_idx.numel()))
                                    top_local = torch.topk(cov[pos_idx], k_eff).indices
                                    clip_rc = torch.nonzero(valid_all, as_tuple=False)[pos_idx[top_local]]
                                    tok_w[clip_rc[:, 0], clip_rc[:, 1]] = 0.0
                                for r_idx in range(curr_lp.size(0)):
                                    v_r = comp_m_shift[r_idx] > 0.5
                                    s_r = float(tok_w[r_idx, v_r].sum().item())
                                    if s_r > 0.0:
                                        tok_w[r_idx, v_r] *= float(v_r.sum().item()) / s_r
                    else:
                        tok_w = combine_with_asymmetric_entropy_torch(
                            token_entropies=tok_ent if tok_ent is not None else torch.zeros_like(curr_lp),
                            completion_mask=comp_m_shift,
                            advantages=pack["advantages"],
                            contrastive_weights=pack["contrastive_w"],
                            config=bp_cfg,
                        )
                    mb_loss, mb_kl = compute_host_rlvr_loss(
                        host_loss=host_loss,
                        curr_lp=curr_lp,
                        old_lp=pack["old_lp"],
                        comp_mask=comp_m_shift,
                        advantages=pack["advantages"],
                        token_weights=tok_w,
                        sample_weights=pack["sample_weights"],
                        const_length_norm=float(args.max_new_tokens),
                        total_batch_rollouts=total_rollouts_norm,
                        total_batch_tokens=total_tokens_norm,
                    )
                    mb_loss.backward()
                    ep_loss += float(mb_loss.item())
                    kl_vals.append(mb_kl)
                    ep_kl_vals.append(mb_kl)

                step_ep_kl = float(np.mean(ep_kl_vals)) if ep_kl_vals else 0.0
                kl_abort_thresh = float(args.kl_hard_cap) if (bp_cfg.kl_target > 0.0 and args.kl_hard_cap > 0.0) else 0.0
                kl_floor = float(args.kl_gain_floor)
                if (
                    args.preset in ("bayes_plug", "duet_bayesplug")
                    and kl_abort_thresh > 0.0
                    and step_ep_kl > kl_abort_thresh
                ):
                    # Hard KL epoch guard: abort catastrophic off-policy step before it corrupts policy manifold
                    optimizer.zero_grad(set_to_none=True)
                    kl_gain = max(kl_floor, kl_gain * 0.65)
                    kl_guard_aborted = True
                    print(
                        f"  [KL-Guard @step {step} ep {ppo_ep}] Aborted step (kl={step_ep_kl:.4f} > {kl_abort_thresh:.4f}), "
                        f"new kl_gain={kl_gain:.3f}",
                        flush=True,
                    )
                    break

                gn = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.max_grad_norm,
                )
                grad_norm_val = float(gn.item() if isinstance(gn, torch.Tensor) else gn)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                loss_val = ep_loss
                if ent_acc:
                    mean_entropy_val = float(np.mean(ent_acc))

        last_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
        if (
            args.preset in ("bayes_plug", "duet_bayesplug")
            and bp_cfg.kl_target > 0.0
            and last_kl > 0.0
            and not kl_guard_aborted
        ):
            kl_floor = float(args.kl_gain_floor)
            if last_kl < 0.5 * bp_cfg.kl_target:
                kl_gain = min(bp_cfg.kl_gain_max, kl_gain * 1.25)
            elif last_kl > 2.0 * bp_cfg.kl_target:
                kl_gain = max(kl_floor, kl_gain * 0.75)

        # ------------------------------------------------------------------
        # STAGE D: Update Posterior Tracker, Dual Controller, and VFC AFTER Step!
        # ------------------------------------------------------------------
        outcomes_for_tracker: dict[str, list[tuple[float, int]]] = defaultdict(list)
        correct_lens: list[int] = []
        for r in all_observed_records:
            outcomes_for_tracker[r.prompt_id].append((r.reward, len(r.completion_token_ids)))
            if r.reward > 0.5:
                correct_lens.append(len(r.completion_token_ids))
                vfc.record(
                    r.prompt_id,
                    r.completion_token_ids,
                    r.completion_text,
                    step=step,
                    old_log_probs=r.old_log_probs,
                )

        upd_info = tracker.update(outcomes_for_tracker, kl_divergence=last_kl)
        dual.update(correct_lens)

        mean_rew = float(np.mean([r.reward for r in all_observed_records])) if all_observed_records else 0.0
        mean_comp_len = (
            float(np.mean([len(r.completion_token_ids) for r in all_observed_records]))
            if all_observed_records
            else 0.0
        )
        wall_now = time.perf_counter() - t_train_start

        row_metric: dict[str, Any] = {
            "step": step,
            "mean_reward": mean_rew,
            "nonzero_adv_frac": nonzero_frac,
            "alloc_entropy": allocation_entropy(step_alloc_total),
            "distinct_prompts": len(step_alloc_total),
            "step_gen_tokens": step_gen_tokens,
            "cum_gen_tokens": cum_gen_tokens,
            "cum_discarded_tokens": cum_discarded_tokens,
            "mean_comp_len": mean_comp_len,
            "loss": loss_val,
            "grad_norm": grad_norm_val,
            "approx_kl": last_kl,
            "kl_lr_mult": kl_gain,
            "token_entropy": mean_entropy_val,
            "vfc_rescued": rescued_n,
            "vfc_size": len(vfc),
            "wall_seconds": wall_now,
            "step_seconds": time.perf_counter() - step_t0,
            **upd_info,
        }

        # Periodic held-out Dev evaluation
        should_eval = (
            (step % args.eval_every == 0)
            or (step >= args.max_steps)
            or (cum_gen_tokens >= args.max_train_tokens)
        )
        if should_eval:
            dev_res = evaluate_split(
                model,
                tokenizer,
                dev_examples,
                prompt_template,
                max_new_tokens=args.eval_max_new_tokens,
                batch_size=args.eval_batch_size,
                device=device,
                seed=args.seed,
                enable_thinking=args.enable_thinking,
            )
            row_metric["dev_accuracy"] = dev_res["accuracy"]
            row_metric["dev_correct"] = dev_res["correct"]
            row_metric["dev_mean_tokens"] = dev_res["mean_tokens"]
            if dev_res["accuracy"] > best_dev_acc:
                best_dev_acc = dev_res["accuracy"]
                best_step = step
                model.save_pretrained(best_adapter_dir)
            print(
                f"[Step {step:03d}] tok={cum_gen_tokens/1e3:6.1f}k (disc={cum_discarded_tokens/1e3:4.1f}k) | "
                f"tr_rew={mean_rew:.3f} | nz={nonzero_frac:.2f} | ent={mean_entropy_val:.3f} | "
                f"DEV={100*dev_res['accuracy']:.2f}% (best={100*best_dev_acc:.2f}% @{best_step}) | "
                f"dev_tok={dev_res['mean_tokens']:.1f} | t={wall_now:.0f}s",
                flush=True,
            )
        else:
            print(
                f"[Step {step:03d}] tok={cum_gen_tokens/1e3:6.1f}k | tr_rew={mean_rew:.3f} | "
                f"nz={nonzero_frac:.2f} | kl={last_kl:.4f} | ent={mean_entropy_val:.3f} | "
                f"m0={upd_info['m0_effective']:.2f} | vfc={rescued_n} | dt={row_metric['step_seconds']:.1f}s",
                flush=True,
            )

        for m_tok in milestone_targets:
            if m_tok not in saved_milestones and cum_gen_tokens >= m_tok:
                m_dir = out_dir / f"milestone_{m_tok // 1000}k"
                model.save_pretrained(m_dir)
                saved_milestones.add(m_tok)
                print(
                    f"[Milestone {m_tok // 1000}k] Saved {m_dir} at step {step} "
                    f"(cum_tok={cum_gen_tokens})",
                    flush=True,
                )

        metrics_log.append(row_metric)
        (out_dir / "metrics.jsonl").write_text(
            "\n".join(json.dumps(m) for m in metrics_log) + "\n",
            encoding="utf-8",
        )

    # Always persist final LoRA adapter for horizon / drift diagnostics
    model.save_pretrained(out_dir / "final_adapter")

    # ------------------------------------------------------------------
    # STAGE E: Single-Shot Frozen Test Evaluation on Best Dev Checkpoint
    # ------------------------------------------------------------------
    test_summary: dict[str, Any] = {}
    if args.run_test and best_adapter_dir.exists():
        from peft import set_peft_model_state_dict  # type: ignore
        from safetensors.torch import load_file  # type: ignore

        st_path = best_adapter_dir / "adapter_model.safetensors"
        if st_path.exists():
            set_peft_model_state_dict(model, load_file(str(st_path), device="cpu"))

        for t_name, t_examples in test_suites.items():
            if args.max_test_per_suite > 0:
                t_examples = t_examples[: args.max_test_per_suite]
            res = evaluate_split(
                model,
                tokenizer,
                t_examples,
                prompt_template,
                max_new_tokens=args.eval_max_new_tokens,
                batch_size=args.eval_batch_size,
                device=device,
                seed=args.seed,
                enable_thinking=args.enable_thinking,
            )
            (out_dir / f"test_{t_name}_predictions.jsonl").write_text(
                "\n".join(json.dumps(r) for r in res["rows"]) + "\n",
                encoding="utf-8",
            )
            test_summary[t_name] = {
                "n": res["n"],
                "correct": res["correct"],
                "accuracy": res["accuracy"],
                "mean_tokens": res["mean_tokens"],
                "wall_seconds": res["wall_seconds"],
            }
            print(
                f"[FROZEN TEST {t_name}] acc={100*res['accuracy']:.2f}% ({res['correct']}/{res['n']}) | "
                f"mean_tok={res['mean_tokens']:.1f} | t={res['wall_seconds']:.1f}s",
                flush=True,
            )

    summary = {
        "model": args.model,
        "suite": args.suite,
        "host_loss": host_loss,
        "preset": args.preset,
        "seed": args.seed,
        "prompt_template": prompt_template,
        "best_dev_accuracy": best_dev_acc,
        "best_step": best_step,
        "total_steps": step,
        "cum_gen_tokens": cum_gen_tokens,
        "cum_discarded_tokens": cum_discarded_tokens,
        "train_wall_seconds": time.perf_counter() - t_train_start,
        "test": test_summary,
        "bayes_plug_config": asdict(bp_cfg),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Matched-Compute RLVR Runner for BayesPlug")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--suite", choices=["math", "bbh", "code"], default="math")
    p.add_argument("--host-loss", choices=["grpo", "dr_grpo", "dapo", "gspo", "cispo", "sapo", "luspo"], default="dr_grpo")
    p.add_argument(
        "--preset",
        choices=[
            "standalone",
            "spo",
            "ebpo",
            "james_stein",
            "duet",
            "vigor",
            "fork8020",
            "clip_cov",
            "duet_bayesplug",
            "volt_v1",
            "eapo",
            "cloo_only",
            "cloo_alloc",
            "cloo_cdec",
            "bayes_plug",
        ],
        default="bayes_plug",
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt-template", default="")
    p.add_argument("--prompt-file", default="", help="Optional path to custom prompt template file (e.g., GEPA evolved prompt)")
    p.add_argument("--enable-thinking", action="store_true")

    # Compute budget (matched identically across methods!)
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--max-train-tokens", type=int, default=350000)
    p.add_argument("--rollout-budget", type=int, default=32)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--k-max", type=int, default=8)
    p.add_argument("--max-train", type=int, default=1200)
    p.add_argument("--max-dev", type=int, default=200)
    p.add_argument("--max-prompt-tokens", type=int, default=768)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--eval-max-new-tokens", type=int, default=512)

    # Optimization & batching
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup-steps", type=int, default=4)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--gen-batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=48)
    p.add_argument("--train-microbatch", type=int, default=4)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--load-in-4bit", action="store_true", help="Load base model in 4-bit NF4 QLoRA (for 32B+ on 40GB GPUs)")
    p.add_argument("--save-milestones", default="", help="Comma-separated token thresholds to save LoRA milestone adapters (e.g. 125000,250000,375000,500000)")
    p.add_argument("--kl-hard-cap", type=float, default=0.50, help="Hard KL epoch guard abort threshold (0 disables)")
    p.add_argument("--kl-gain-floor", type=float, default=0.50, help="Minimum adaptive KL LR multiplier (prevents late-horizon LR starvation)")

    # Evaluation cadence
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--skip-base-eval", action="store_true")
    p.add_argument("--run-test", action="store_true")
    p.add_argument("--max-test-per-suite", type=int, default=0)

    # BayesPlug tunable knobs for iterative re-optimization
    p.add_argument("--baseline-mode", choices=["cloo", "lw_cloo"], default="cloo")
    p.add_argument("--allocator-mode", choices=["bayes_frontier", "bayes_two_wave", "bayes_single", "uniform"], default="bayes_frontier")
    p.add_argument("--frontier-revisit-frac", type=float, default=0.15)
    p.add_argument("--frontier-cooldown", type=int, default=4)
    p.add_argument("--all-zero-scale", type=float, default=0.65)
    p.add_argument("--mixed-group-boost", type=float, default=1.50)
    p.add_argument("--all-one-eff-weight", type=float, default=0.40)
    p.add_argument("--kl-target", type=float, default=0.0025)
    p.add_argument("--rms-adv-norm", action="store_true", default=True)
    p.add_argument("--no-rms-adv-norm", dest="rms_adv_norm", action="store_false")
    p.add_argument("--prior-strength", type=float, default=2.0)
    p.add_argument("--length-cost-exponent", type=float, default=0.25)
    p.add_argument("--wave1-fraction", type=float, default=0.45)
    p.add_argument("--contrastive-strength", type=float, default=0.50)
    p.add_argument("--shared-prefix-discount", type=float, default=0.35)
    p.add_argument("--entropy-pos", type=float, default=0.40)
    p.add_argument("--entropy-neg", type=float, default=0.40)
    p.add_argument("--use-vfc", action="store_true", default=True)
    p.add_argument("--no-vfc", dest="use_vfc", action="store_false")
    p.add_argument("--vfc-weight", type=float, default=0.50)
    p.add_argument("--vfc-max-replays", type=int, default=0)
    p.add_argument("--length-dual", action="store_true")
    p.add_argument("--target-length", type=float, default=220.0)
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
