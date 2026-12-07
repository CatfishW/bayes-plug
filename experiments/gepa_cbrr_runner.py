#!/usr/bin/env python3
"""GEPA Reflective Pareto Evolution + CBRR-Plug Routing + Full Unifying Bridge Runner.

Runs ALL prompt-optimization & routing comparisons through the EXACT SAME local
BF16 batched generation engine (zero cross-stack confounds):
  1. Direct Answer anchor (low-token floor)
  2. Universal Concise CoT & Self-Ranking (k=3)
  3. GEPA Reflective Prompt Evolution (maintaining a diverse Pareto frontier
     using local LLM reflection over failure traces + diagnostic feedback!)
  4. GEPA Global Best (single winner deployed everywhere — standard GEPA)
  5. GEPA + CBRR-Plug (Ours: preserves full GEPA Pareto frontier + direct_answer
     anchor + risk-controlled paired Dirichlet-Multinomial routing!)
  6. Unifying Bridge (`GEPA -> RLVR+BayesPlug -> CBRR-Plug`): optionally loads
     a BayesPlug-trained LoRA adapter and routes between cheap direct answer,
     GEPA specialists, and the RLVR-trained policy!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bayes_plug.benchmarks.datasets import (
    BenchmarkExample,
    PROMPT_TEMPLATES,
    load_suite1_math,
    load_suite2_bbh,
)
from bayes_plug.benchmarks.grader import extract_final_answer, grade_answer
from bayes_plug.cbrr import CBRRRouter, CandidateCalibrationRow
from bayes_plug.config import CBRRConfig
from bayes_plug.dspy_router import GEPACandidate, extract_pareto_frontier
from bayes_plug.stats import mcnemar_exact, paired_bootstrap_ci
from experiments.rlvr_runner import batched_generate, build_chat_prompt_ids


SEED_PROMPT_POOL_MATH: dict[str, str] = {
    "direct_answer": PROMPT_TEMPLATES["direct_answer"],
    "concise_cot": PROMPT_TEMPLATES["concise_cot"],
    "structured_verify": PROMPT_TEMPLATES["structured_verify"],
    "equation_first": (
        "{question}\n\n"
        "Translate the problem into clean algebraic equations first, solve systematically, "
        "and put the final answer in \\boxed{{...}}."
    ),
}

SEED_PROMPT_POOL_BBH: dict[str, str] = {
    "direct_answer": PROMPT_TEMPLATES["bbh_direct"],
    "concise_cot": PROMPT_TEMPLATES["bbh_concise_cot"],
    "eliminate_and_verify": (
        "{question}\n\n"
        "Analyze constraints carefully, eliminate wrong options or edge cases briefly, "
        "and end with: The final answer is: <answer>"
    ),
    "canonical_short": (
        "{question}\n\n"
        "Match the exact answer format expected by the question (e.g. Yes/No, (A), number, or word) "
        "after 2-3 brief verification steps. End with: The final answer is: <answer>"
    ),
}


def reflect_and_mutate_prompt(
    model,
    tokenizer,
    parent: GEPACandidate,
    failure_traces: Sequence[dict[str, str]],
    domain: str,
    device: str,
    seed: int,
) -> str:
    """GEPA-style natural language reflection: diagnose failure traces and propose a concise specialist prompt."""
    trace_lines = []
    for i, tr in enumerate(failure_traces[:4]):
        trace_lines.append(
            f"Example {i+1}:\n"
            f"Question: {tr['question'][:280]}\n"
            f"Model output: {tr['prediction'][:280]}\n"
            f"Extracted: {tr['extracted']} | Expected: {tr['target']}\n"
            f"Diagnostic feedback: {tr['feedback']}"
        )
    answer_fmt = (
        "putting the final answer inside \\boxed{...}"
        if domain == "math"
        else "ending with 'The final answer is: <answer>'"
    )
    meta_prompt = (
        "You are an expert prompt engineer performing GEPA reflective prompt evolution.\n"
        f"Current prompt instruction:\n{parent.instruction}\n\n"
        "Here are recent failure traces with diagnostic feedback:\n"
        + "\n---\n".join(trace_lines)
        + "\n\nWrite ONE improved, concise instruction (2-4 sentences max) that fixes the observed "
        f"failure patterns while keeping responses compact and {answer_fmt}. "
        "Include `{question}` where the question goes, or write only the suffix instruction. "
        "Output ONLY the new prompt instruction with no preamble."
    )
    prompt_ids = build_chat_prompt_ids(tokenizer, meta_prompt, "{question}", enable_thinking=False)
    gens = batched_generate(
        model=model,
        tokenizer=tokenizer,
        prompt_ids_list=[prompt_ids],
        max_new_tokens=160,
        temperature=0.7,
        top_p=0.9,
        batch_size=1,
        device=device,
        seed=seed,
    )
    cand = gens[0][1].strip().strip("`").strip()
    if len(cand) < 20 or len(cand) > 900:
        return parent.instruction
    if "{question}" not in cand:
        cand = "{question}\n\n" + cand
    return cand


def eval_prompt_on_examples(
    model,
    tokenizer,
    examples: Sequence[BenchmarkExample],
    instruction: str,
    max_new_tokens: int,
    batch_size: int,
    device: str,
    seed: int,
) -> tuple[list[CandidateCalibrationRow], list[dict[str, str]], float, float, float]:
    t0 = time.perf_counter()
    pids = [
        build_chat_prompt_ids(tokenizer, ex.question, instruction, enable_thinking=False)
        for ex in examples
    ]
    gens = batched_generate(
        model=model,
        tokenizer=tokenizer,
        prompt_ids_list=pids,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        batch_size=batch_size,
        device=device,
        seed=seed,
    )
    wall = time.perf_counter() - t0
    rows: list[CandidateCalibrationRow] = []
    failures: list[dict[str, str]] = []
    ok_sum = 0
    tok_sum = 0
    for ex, (toks, text) in zip(examples, gens):
        ok = grade_answer(text, ex.target, domain=ex.domain)
        ok_sum += int(ok)
        tok_sum += len(toks)
        rows.append(
            CandidateCalibrationRow(
                example_id=ex.example_id,
                prompt_text=ex.question,
                correct=bool(ok),
                completion_tokens=len(toks),
                task_id=ex.task_id,
            )
        )
        if not ok:
            ext = extract_final_answer(text, domain=ex.domain)
            if len(toks) >= max_new_tokens - 2:
                fb = "Hit max token cap before finalizing the answer; enforce much tighter reasoning steps."
            elif not ext:
                fb = "Failed to produce a clearly formatted final answer."
            else:
                fb = f"Logic or calculation error produced '{ext}' instead of '{ex.target}'; add quick self-check."
            failures.append(
                {
                    "question": ex.question,
                    "prediction": text,
                    "extracted": ext,
                    "target": ex.target,
                    "feedback": fb,
                }
            )
    n = max(1, len(examples))
    return rows, failures, ok_sum / n, tok_sum / n, wall


def run_gepa_cbrr(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    unseen_test_examples: list[BenchmarkExample] = []
    if args.suite == "math":
        splits = load_suite1_math(max_train=400, max_dev=args.cal_size, seed=42)
        cal_examples = splits["dev"]
        test_examples = splits["test_math500"][: args.test_limit] if args.test_limit > 0 else splits["test_math500"]
        seed_pool = dict(SEED_PROMPT_POOL_MATH)
        domain = "math"
        direct_cap = 192
    else:
        splits = load_suite2_bbh()
        cal_examples = splits["train"]
        if args.cal_size > 0 and len(cal_examples) > args.cal_size:
            by_t: dict[str, list[BenchmarkExample]] = defaultdict(list)
            for ex in cal_examples:
                by_t[ex.task_id].append(ex)
            per_t = max(1, args.cal_size // max(1, len(by_t)))
            cal_examples = [ex for tid in sorted(by_t) for ex in by_t[tid][:per_t]][: args.cal_size]
        test_examples = splits["test_seen"][: args.test_limit] if args.test_limit > 0 else splits["test_seen"]
        unseen_test_examples = splits["test_unseen"][: args.test_limit] if args.test_limit > 0 else splits["test_unseen"]
        seed_pool = dict(SEED_PROMPT_POOL_BBH)
        domain = "reasoning"
        direct_cap = 64

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    use_eager = ("gemma-4" in args.model.lower()) or ("gemma4" in args.model.lower())
    attn_impl = "eager" if (use_eager or not torch.cuda.is_available()) else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=device,
        attn_implementation=attn_impl,
        trust_remote_code=True,
    )
    if args.adapter_dir:
        from peft import PeftModel  # type: ignore

        model = PeftModel.from_pretrained(model, args.adapter_dir)
        model = model.merge_and_unload()
        print(f"[GEPA+CBRR] Loaded and merged RLVR adapter from {args.adapter_dir}", flush=True)

    # 1. Evaluate seed pool on calibration split
    candidates: list[GEPACandidate] = []
    cal_rows_by_arm: dict[str, list[CandidateCalibrationRow]] = {}
    failures_by_arm: dict[str, list[dict[str, str]]] = {}

    for name, instr in seed_pool.items():
        cap = direct_cap if name == "direct_answer" else args.max_new_tokens
        rows, fails, acc, mtok, wall = eval_prompt_on_examples(
            model, tokenizer, cal_examples, instr, cap, args.batch_size, device, args.seed
        )
        cal_rows_by_arm[name] = rows
        failures_by_arm[name] = fails
        candidates.append(
            GEPACandidate(
                name=name,
                instruction=instr,
                generation=0,
                val_score=acc,
                mean_tokens=mtok,
                per_example_correct={r.example_id: r.correct for r in rows},
            )
        )
        print(f"[Cal Seed] {name:20s} | acc={100*acc:.2f}% | tok={mtok:.1f} | t={wall:.1f}s", flush=True)

    # 2. GEPA Reflective Pareto Evolution rounds
    rng = random.Random(args.seed)
    for gen_idx in range(1, args.gepa_rounds + 1):
        frontier = extract_pareto_frontier(candidates)
        # Pick parent with failure traces (preferring high-performing frontier members)
        eligible = [c for c in frontier if failures_by_arm.get(c.name)]
        if not eligible:
            break
        parent = rng.choice(eligible)
        fails = list(failures_by_arm[parent.name])
        rng.shuffle(fails)
        new_instr = reflect_and_mutate_prompt(
            model, tokenizer, parent, fails, domain, device, seed=args.seed + gen_idx * 17
        )
        cname = f"gepa_r{gen_idx}_{parent.name[:8]}"
        rows, new_fails, acc, mtok, wall = eval_prompt_on_examples(
            model, tokenizer, cal_examples, new_instr, args.max_new_tokens, args.batch_size, device, args.seed + gen_idx
        )
        cal_rows_by_arm[cname] = rows
        failures_by_arm[cname] = new_fails
        candidates.append(
            GEPACandidate(
                name=cname,
                instruction=new_instr,
                parent=parent.name,
                generation=gen_idx,
                val_score=acc,
                mean_tokens=mtok,
                per_example_correct={r.example_id: r.correct for r in rows},
            )
        )
        print(
            f"[GEPA Round {gen_idx}] {cname:22s} (from {parent.name}) | acc={100*acc:.2f}% | tok={mtok:.1f}",
            flush=True,
        )

    frontier = extract_pareto_frontier(candidates)
    gepa_global_best = max(candidates, key=lambda c: (c.val_score, -c.mean_tokens))
    print(
        f"[GEPA Frontier] {len(frontier)}/{len(candidates)} Pareto candidates | "
        f"Global Best: {gepa_global_best.name} ({100*gepa_global_best.val_score:.2f}%)",
        flush=True,
    )

    # 3. Fit CBRR-Plug over the FULL GEPA Pareto frontier + direct_answer anchor!
    frontier_arms = {"direct_answer": cal_rows_by_arm["direct_answer"]}
    frontier_instr = {"direct_answer": seed_pool["direct_answer"]}
    for c in frontier:
        frontier_arms[c.name] = cal_rows_by_arm[c.name]
        frontier_instr[c.name] = c.instruction

    cbrr_cfg = CBRRConfig(
        anchor_name="direct_answer",
        risk_alpha=args.risk_alpha,
        min_net_wins=args.min_net_wins,
        token_cost_weight=args.token_cost_weight,
        num_clusters=args.num_clusters,
        seed=args.seed,
    )
    router = CBRRRouter(cbrr_cfg).fit(frontier_arms, arm_payloads=frontier_instr)
    router.save(out_dir / "cbrr_router.json")
    print(f"[CBRR-Plug Policy] {json.dumps(router.summary())}", flush=True)

    # 4. Evaluate on UNTOUCHED Frozen Test Split (exact matched serving!)
    # Evaluate: direct_answer, concise_cot, GEPA Global Best, and every arm routed by CBRR-Plug
    routed_arms_needed = sorted(set(router.context_policy.values()) | {"direct_answer", "concise_cot", gepa_global_best.name})
    test_rows_by_arm: dict[str, list[CandidateCalibrationRow]] = {}
    test_extracted_ok_by_arm: dict[str, list[bool]] = {}
    test_metrics: dict[str, dict[str, Any]] = {}

    for arm in routed_arms_needed:
        instr = frontier_instr.get(arm) or next(c.instruction for c in candidates if c.name == arm)
        cap = direct_cap if arm == "direct_answer" else args.max_new_tokens
        rows, fails, acc, mtok, wall = eval_prompt_on_examples(
            model, tokenizer, test_examples, instr, cap, args.batch_size, device, args.seed
        )
        missing_q = {f["question"] for f in fails if not f.get("extracted")}
        test_rows_by_arm[arm] = rows
        test_extracted_ok_by_arm[arm] = [ex.question not in missing_q for ex in test_examples]
        test_metrics[arm] = {"accuracy": acc, "mean_tokens": mtok, "wall_seconds": wall}
        print(f"[TEST {arm:22s}] acc={100*acc:.2f}% | tok={mtok:.1f} | t={wall:.1f}s", flush=True)

    # Assemble CBRR-Plug test predictions (1 call per question!)
    cbrr_correct: list[bool] = []
    cbrr_tokens: list[int] = []
    arm_usage: dict[str, int] = defaultdict(int)
    for idx, ex in enumerate(test_examples):
        chosen_arm = router.route(ex.question, task_id=ex.task_id)
        arm_usage[chosen_arm] += 1
        row = test_rows_by_arm[chosen_arm][idx]
        cbrr_correct.append(row.correct)
        cbrr_tokens.append(row.completion_tokens)

    direct_correct = [r.correct for r in test_rows_by_arm["direct_answer"]]
    cot_correct = [r.correct for r in test_rows_by_arm["concise_cot"]]
    gepa_best_correct = [r.correct for r in test_rows_by_arm[gepa_global_best.name]]

    cbrr_acc = float(np.mean(cbrr_correct))
    cbrr_tok = float(np.mean(cbrr_tokens))
    summary = {
        "model": args.model,
        "adapter_dir": args.adapter_dir,
        "suite": args.suite,
        "n_test": len(test_examples),
        "gepa_global_best": gepa_global_best.name,
        "gepa_global_best_instruction": gepa_global_best.instruction,
        "frontier_names": [c.name for c in frontier],
        "arms": test_metrics,
        "cbrr_plug": {
            "accuracy": cbrr_acc,
            "mean_tokens": cbrr_tok,
            "arm_usage": dict(arm_usage),
            "vs_direct": {
                **mcnemar_exact(direct_correct, cbrr_correct),
                **paired_bootstrap_ci(direct_correct, cbrr_correct),
            },
            "vs_concise_cot": {
                **mcnemar_exact(cot_correct, cbrr_correct),
                **paired_bootstrap_ci(cot_correct, cbrr_correct),
            },
            "vs_gepa_global": {
                **mcnemar_exact(gepa_best_correct, cbrr_correct),
                **paired_bootstrap_ci(gepa_best_correct, cbrr_correct),
                "token_reduction_pct": 100.0 * (1.0 - cbrr_tok / max(1.0, test_metrics[gepa_global_best.name]["mean_tokens"])),
            },
        },
        "candidates": [
            {"name": c.name, "instruction": c.instruction, "val_score": c.val_score, "mean_tokens": c.mean_tokens}
            for c in candidates
        ],
    }
    # 5. Confidence-Gated Test-Time Escalation (CBRR-Escalate) vs Universal Self-Rank (k=3)
    # Only escalates truncated or unboxed/low-confidence CBRR outputs to 2 sampled GEPA specialist passes + majority vote!
    escalate_correct: list[bool] = []
    escalate_tokens: list[int] = []
    sr_correct: list[bool] = []
    sr_tokens: list[int] = []

    if args.run_escalation:
        # Run 3 stochastic GEPA-best samples on test split to benchmark universal Self-Consistency (k=3)
        # AND selective CBRR-Escalate (only triggers when 1st pass truncated or missing boxed/explicit answer!)
        from collections import Counter

        sc_samples: list[list[tuple[list[int], str]]] = []
        best_instr = gepa_global_best.instruction
        test_pids_best = [
            build_chat_prompt_ids(tokenizer, ex.question, best_instr, enable_thinking=False)
            for ex in test_examples
        ]
        for s_i in range(3):
            sc_samples.append(
                batched_generate(
                    model=model,
                    tokenizer=tokenizer,
                    prompt_ids_list=test_pids_best,
                    max_new_tokens=args.max_new_tokens,
                    temperature=0.7,
                    top_p=0.9,
                    batch_size=args.batch_size,
                    device=device,
                    seed=args.seed + 500 + s_i * 31,
                )
            )

        n_escalated = 0
        for idx, ex in enumerate(test_examples):
            # Universal Self-Consistency (k=3)
            cand_ans = [extract_final_answer(sc_samples[s][idx][1], domain=ex.domain) for s in range(3)]
            cand_toks = sum(len(sc_samples[s][idx][0]) for s in range(3))
            vote = Counter(a for a in cand_ans if a).most_common(1)
            sr_pick = vote[0][0] if vote else cand_ans[0]
            sr_ok = grade_answer(sr_pick, ex.target, domain=ex.domain)
            sr_correct.append(bool(sr_ok))
            sr_tokens.append(cand_toks)

            # Selective CBRR-Escalate: keep Pass-1 CBRR answer unless truncated or missing clean extraction!
            chosen_arm = router.route(ex.question, task_id=ex.task_id)
            row1 = test_rows_by_arm[chosen_arm][idx]
            cap1 = direct_cap if chosen_arm == "direct_answer" else args.max_new_tokens
            ext_ok1 = test_extracted_ok_by_arm[chosen_arm][idx]
            needs_escalate = (row1.completion_tokens >= cap1 - 4) or (not ext_ok1)
            if not needs_escalate:
                escalate_correct.append(row1.correct)
                escalate_tokens.append(row1.completion_tokens)
            else:
                n_escalated += 1
                # Escalate with 3-sample majority vote on GEPA specialist!
                escalate_correct.append(bool(sr_ok))
                escalate_tokens.append(row1.completion_tokens + cand_toks)

        summary["self_consistency_k3"] = {
            "accuracy": float(np.mean(sr_correct)),
            "mean_tokens": float(np.mean(sr_tokens)),
        }
        summary["cbrr_escalate"] = {
            "accuracy": float(np.mean(escalate_correct)),
            "mean_tokens": float(np.mean(escalate_tokens)),
            "escalation_rate": n_escalated / max(1, len(test_examples)),
            "vs_self_consistency_k3": {
                **mcnemar_exact(sr_correct, escalate_correct),
                "token_reduction_pct": 100.0 * (1.0 - float(np.mean(escalate_tokens)) / max(1.0, float(np.mean(sr_tokens)))),
            },
        }
        print(
            f"[TEST SC@3] acc={100*summary['self_consistency_k3']['accuracy']:.2f}% | tok={summary['self_consistency_k3']['mean_tokens']:.1f} | "
            f"[CBRR-Escalate] acc={100*summary['cbrr_escalate']['accuracy']:.2f}% | tok={summary['cbrr_escalate']['mean_tokens']:.1f} "
            f"(escalated {100*summary['cbrr_escalate']['escalation_rate']:.1f}%)",
            flush=True,
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[TEST CBRR-PLUG] acc={100*cbrr_acc:.2f}% | tok={cbrr_tok:.1f} | "
        f"vs GEPA Global: {summary['cbrr_plug']['vs_gepa_global']['delta_pp']:+.2f} pp "
        f"(p={summary['cbrr_plug']['vs_gepa_global']['mcnemar_p']:.4g}, "
        f"tok {summary['cbrr_plug']['vs_gepa_global']['token_reduction_pct']:+.1f}%)",
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GEPA + CBRR-Plug + Unifying Bridge Runner")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--adapter-dir", default="")
    p.add_argument("--suite", choices=["math", "bbh"], default="bbh")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--cal-size", type=int, default=200)
    p.add_argument("--test-limit", type=int, default=0)
    p.add_argument("--gepa-rounds", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--risk-alpha", type=float, default=0.15)
    p.add_argument("--min-net-wins", type=int, default=1)
    p.add_argument("--token-cost-weight", type=float, default=0.05)
    p.add_argument("--num-clusters", type=int, default=6)
    p.add_argument("--run-escalation", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_gepa_cbrr(parse_args())
