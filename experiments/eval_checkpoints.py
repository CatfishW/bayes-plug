#!/usr/bin/env python3
"""Evaluate multiple saved LoRA checkpoints + Base on untouched frozen test suites through ONE identical engine.

Computes exact accuracy, mean tokens, wall-clock seconds, paired McNemar p-values,
and 95% bootstrap confidence intervals against Base and paired standalone hosts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bayes_plug.benchmarks.datasets import (
    load_suite1_math,
    load_suite2_bbh,
    load_suite3_code,
    load_suite4_ood,
)
from bayes_plug.stats import mcnemar_exact, paired_bootstrap_ci
from experiments.rlvr_runner import evaluate_split


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--suite", choices=["math", "bbh", "code", "ood"], default="math")
    p.add_argument("--checkpoints", nargs="+", required=True, help="Pairs of name=adapter_dir (use name=BASE for base model)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--gsm8k-limit", type=int, default=500)
    p.add_argument("--bbh-limit", type=int, default=500)
    p.add_argument("--mmlu-per-cat", type=int, default=30)
    p.add_argument("--arc-limit", type=int, default=500)
    p.add_argument("--aime25-tokens", type=int, default=2048)
    p.add_argument("--prompt-template", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--load-in-4bit", action="store_true", help="Load base model in 4-bit NF4 for 32B+ evaluation")
    args = p.parse_args()

    from peft import PeftModel  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    suite_templates: dict[str, str] = {}
    suite_max_toks: dict[str, int] = {}
    suite_batch_sizes: dict[str, int] = {}
    if args.suite == "math":
        splits = load_suite1_math(max_train=100, max_dev=100, seed=42)
        test_suites = {
            "math500": splits["test_math500"],
            "gsm8k": splits["test_gsm8k"][: args.gsm8k_limit] if args.gsm8k_limit > 0 else splits["test_gsm8k"],
        }
        if splits["test_aime24"]:
            test_suites["aime24"] = splits["test_aime24"]
        prompt_template = args.prompt_template or "concise_cot"
    elif args.suite == "bbh":
        splits = load_suite2_bbh()
        test_suites = {
            "bbh_seen": splits["test_seen"][: args.bbh_limit] if args.bbh_limit > 0 else splits["test_seen"],
            "bbh_unseen": splits["test_unseen"][: args.bbh_limit] if args.bbh_limit > 0 else splits["test_unseen"],
        }
        prompt_template = args.prompt_template or "bbh_concise_cot"
    elif args.suite == "code":
        splits = load_suite3_code(seed=args.seed)
        test_suites = {
            "mbpp_test": splits["test_mbpp"],
            "humaneval": splits["test_humaneval"],
        }
        prompt_template = args.prompt_template or "code_python"
    else:
        splits = load_suite4_ood(mmlu_per_cat=args.mmlu_per_cat, arc_limit=args.arc_limit, seed=args.seed)
        test_suites = {
            "gpqa_diamond": splits["gpqa_diamond"],
            "mmlu_pro": splits["mmlu_pro"],
            "arc_challenge": splits["arc_challenge"],
            "aime25": splits["aime25"],
        }
        prompt_template = args.prompt_template or "concise_mcq"
        suite_templates = {
            "gpqa_diamond": "concise_mcq",
            "mmlu_pro": "concise_mcq",
            "arc_challenge": "concise_mcq",
            "aime25": "concise_cot",
        }
        suite_max_toks = {
            "gpqa_diamond": args.max_new_tokens,
            "mmlu_pro": args.max_new_tokens,
            "arc_challenge": min(384, args.max_new_tokens),
            "aime25": args.aime25_tokens,
        }
        suite_batch_sizes = {
            "aime25": min(30, args.batch_size),
        }

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    all_results: dict[str, Any] = {"model": args.model, "suite": args.suite, "arms": {}}
    preds_by_arm_suite: dict[str, dict[str, list[bool]]] = {}

    for spec in args.checkpoints:
        name, path_str = spec.split("=", 1)
        print(f"\n=== FROZEN TEST EVAL: {name} ({path_str}) ===", flush=True)
        use_eager = ("gemma-4" in args.model.lower()) or ("gemma4" in args.model.lower())
        attn_impl = "eager" if (use_eager or not torch.cuda.is_available()) else "sdpa"
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        load_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "device_map": device if not args.load_in_4bit else {"": 0},
            "attn_implementation": attn_impl,
            "trust_remote_code": False,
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
        if path_str != "BASE":
            model = PeftModel.from_pretrained(model, path_str)
            if not args.load_in_4bit:
                model = model.merge_and_unload()

        arm_out: dict[str, Any] = {}
        preds_by_arm_suite[name] = {}
        for s_name, exs in test_suites.items():
            res = evaluate_split(
                model=model,
                tokenizer=tokenizer,
                examples=exs,
                prompt_template=suite_templates.get(s_name, prompt_template),
                max_new_tokens=suite_max_toks.get(s_name, args.max_new_tokens),
                batch_size=suite_batch_sizes.get(s_name, args.batch_size),
                device=device,
                seed=args.seed,
                enable_thinking=False,
            )
            (args.output_dir / f"{name}_{s_name}_preds.jsonl").write_text(
                "\n".join(json.dumps(r) for r in res["rows"]) + "\n", encoding="utf-8"
            )
            preds_by_arm_suite[name][s_name] = [bool(r["correct"]) for r in res["rows"]]
            arm_out[s_name] = {
                "n": res["n"],
                "correct": res["correct"],
                "accuracy": res["accuracy"],
                "mean_tokens": res["mean_tokens"],
                "wall_seconds": res["wall_seconds"],
            }
            print(
                f"  [{name} | {s_name}] acc={100*res['accuracy']:.2f}% ({res['correct']}/{res['n']}) "
                f"| tok={res['mean_tokens']:.1f} | t={res['wall_seconds']:.1f}s",
                flush=True,
            )

        # Combined micro accuracy across suites
        all_ok = [ok for s_name in test_suites for ok in preds_by_arm_suite[name][s_name]]
        all_tok_sum = sum(arm_out[s]["mean_tokens"] * arm_out[s]["n"] for s in test_suites)
        arm_out["combined"] = {
            "n": len(all_ok),
            "correct": sum(all_ok),
            "accuracy": sum(all_ok) / max(1, len(all_ok)),
            "mean_tokens": all_tok_sum / max(1, len(all_ok)),
        }
        preds_by_arm_suite[name]["combined"] = all_ok
        all_results["arms"][name] = arm_out
        # Incremental checkpoint save after every arm
        (args.output_dir / "frozen_test_summary.json").write_text(
            json.dumps(all_results, indent=2) + "\n", encoding="utf-8"
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Paired significance tests across arms vs first arm (typically base) and pairwise
    names = list(all_results["arms"].keys())
    paired_stats: dict[str, Any] = {}
    for i, base_n in enumerate(names):
        for j, meth_n in enumerate(names):
            if i == j:
                continue
            key = f"{meth_n}_vs_{base_n}"
            paired_stats[key] = {}
            for s_name in [*test_suites.keys(), "combined"]:
                mc = mcnemar_exact(preds_by_arm_suite[base_n][s_name], preds_by_arm_suite[meth_n][s_name])
                ci = paired_bootstrap_ci(preds_by_arm_suite[base_n][s_name], preds_by_arm_suite[meth_n][s_name])
                paired_stats[key][s_name] = {**mc, **ci}
    all_results["paired_stats"] = paired_stats
    (args.output_dir / "frozen_test_summary.json").write_text(
        json.dumps(all_results, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nSaved full frozen test report to {args.output_dir / 'frozen_test_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
