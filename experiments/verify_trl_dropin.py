#!/usr/bin/env python3
"""Live end-to-end verification of native `BayesPlugGRPOTrainer` on HuggingFace `trl`.

Runs 2 real RLVR steps directly through `trl.GRPOTrainer` + `BayesPlugGRPOTrainer`
with `loss_type="dapo"` on GPU to verify exact compatibility with TRL >= 0.16 / 1.19.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bayes_plug import BayesPlugConfig
from bayes_plug.benchmarks.datasets import format_prompt, load_suite1_math
from bayes_plug.benchmarks.grader import grade_answer
from bayes_plug.trl import BayesPlugGRPOTrainer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--loss-type", default="dapo")
    p.add_argument("--max-steps", type=int, default=2)
    p.add_argument("--output-dir", default="/content/runs/trl_dropin_smoke")
    args = p.parse_args()

    from datasets import Dataset  # type: ignore
    from peft import LoraConfig  # type: ignore
    from trl import GRPOConfig  # type: ignore

    splits = load_suite1_math(max_train=32, max_dev=16, seed=42)
    rows = []
    answer_by_prompt: dict[str, str] = {}
    for ex in splits["train"][:16]:
        p_txt = format_prompt(ex.question, "concise_cot")
        rows.append({"prompt": p_txt, "task_id": ex.task_id, "answer": ex.target})
        answer_by_prompt[p_txt] = ex.target
    ds = Dataset.from_list(rows)

    def math_reward_fn(prompts, completions, answer=None, **kwargs):
        targets = answer if answer is not None else [answer_by_prompt.get(pr, "") for pr in prompts]
        rewards = []
        for comp, tgt in zip(completions, targets):
            txt = comp if isinstance(comp, str) else str(comp)
            rewards.append(1.0 if grade_answer(txt, str(tgt), domain="math") else 0.0)
        return rewards

    grpo_args = GRPOConfig(
        output_dir=args.output_dir,
        loss_type=args.loss_type,
        epsilon_high=0.28,
        learning_rate=5e-5,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        num_generations=4,
        max_completion_length=128,
        max_steps=args.max_steps,
        logging_steps=1,
        save_strategy="no",
        bf16=torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=False,
    )
    peft_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )

    t0 = time.perf_counter()
    trainer = BayesPlugGRPOTrainer(
        model=args.model,
        reward_funcs=math_reward_fn,
        args=grpo_args,
        train_dataset=ds,
        peft_config=peft_cfg,
        bayes_plug_config=BayesPlugConfig.for_host_loss("dapo"),
    )
    train_out = trainer.train()
    wall = time.perf_counter() - t0
    report = {
        "status": "PASSED",
        "model": args.model,
        "loss_type": args.loss_type,
        "global_step": int(train_out.global_step),
        "hook_steps": int(trainer.bp_hook.step),
        "tracker_observations": int(trainer.bp_hook.tracker.global_reward_count),
        "tracked_prompts": len(trainer.bp_hook.tracker.states),
        "wall_seconds": wall,
    }
    out_path = Path(args.output_dir) / "trl_smoke_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[TRL DROP-IN VERIFIED] {json.dumps(report)}", flush=True)


if __name__ == "__main__":
    main()
