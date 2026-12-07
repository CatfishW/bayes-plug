"""Leakage-free loaders for Suite 1 (Math RLVR) and Suite 2 (BBH/BBEH Sparse Reasoning)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Literal


@dataclass(frozen=True)
class BenchmarkExample:
    example_id: str
    benchmark: str
    task_id: str
    question: str
    target: str
    domain: Literal["math", "reasoning"] = "math"
    level: int | None = None


PROMPT_TEMPLATES: dict[str, str] = {
    "direct_answer": (
        "{question}\n\n"
        "Solve briefly in 2-3 concise lines and immediately put the final answer inside \\boxed{{...}}."
    ),
    "concise_cot": (
        "{question}\n\n"
        "Solve step by step concisely. Put your final answer inside \\boxed{{...}}."
    ),
    "structured_verify": (
        "{question}\n\n"
        "Identify the key quantities, compute carefully step by step, quickly verify your result, "
        "and put only the final answer inside \\boxed{{...}}."
    ),
    "bbh_direct": (
        "{question}\n\n"
        "Give only the final answer with no explanation. End with: The final answer is: <answer>"
    ),
    "bbh_concise_cot": (
        "{question}\n\n"
        "Think briefly and solve the problem concisely. "
        "End with: The final answer is: <answer>"
    ),
}


def format_prompt(question: str, template_or_instruction: str = "concise_cot") -> str:
    if template_or_instruction in PROMPT_TEMPLATES:
        return PROMPT_TEMPLATES[template_or_instruction].format(question=question)
    if "{question}" in template_or_instruction:
        return (
            template_or_instruction.replace("{{", "{")
            .replace("}}", "}")
            .replace("{question}", question)
        )
    return f"{question}\n\n{template_or_instruction}"


def _norm_q_hash(q: str) -> str:
    return hashlib.sha1(" ".join(q.lower().split()).encode("utf-8")).hexdigest()


def load_suite1_math(
    max_train: int = 1200,
    max_dev: int = 200,
    math_levels: tuple[int, ...] = (3, 4, 5),
    include_gsm8k_train: bool = True,
    seed: int = 42,
) -> dict[str, list[BenchmarkExample]]:
    """Load strictly leakage-free Suite 1 (MATH L3-5 + GSM8K train/dev -> MATH-500 + GSM8K test + AIME24).

    Guarantees ZERO question overlap between train/dev and MATH-500 / GSM8K-test / AIME-24.
    """
    from datasets import load_dataset  # type: ignore

    # 1. Load untouched test benchmarks first so we can hash-exclude every test question!
    test_math500: list[BenchmarkExample] = []
    ds_m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    for idx, row in enumerate(ds_m500):
        lvl = int(row.get("level", 3))
        subj = str(row.get("subject", "math")).lower().replace(" ", "_")
        test_math500.append(
            BenchmarkExample(
                example_id=f"math500_{idx:04d}",
                benchmark="math500",
                task_id=f"math/{subj}/L{lvl}",
                question=str(row["problem"]).strip(),
                target=str(row["answer"]).strip(),
                domain="math",
                level=lvl,
            )
        )

    test_gsm8k: list[BenchmarkExample] = []
    ds_gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    for idx, row in enumerate(ds_gsm_test):
        ans = str(row["answer"]).split("####")[-1].strip()
        test_gsm8k.append(
            BenchmarkExample(
                example_id=f"gsm8k_test_{idx:04d}",
                benchmark="gsm8k",
                task_id="gsm8k/arithmetic",
                question=str(row["question"]).strip(),
                target=ans,
                domain="math",
                level=1,
            )
        )

    test_aime24: list[BenchmarkExample] = []
    try:
        ds_aime = load_dataset("HuggingFaceH4/aime_2024", split="train")
        for idx, row in enumerate(ds_aime):
            test_aime24.append(
                BenchmarkExample(
                    example_id=f"aime24_{idx:03d}",
                    benchmark="aime2024",
                    task_id="aime/competition",
                    question=str(row["problem"]).strip(),
                    target=str(row["answer"]).strip(),
                    domain="math",
                    level=6,
                )
            )
    except Exception:
        pass

    forbidden_hashes = {
        _norm_q_hash(ex.question) for ex in (*test_math500, *test_gsm8k, *test_aime24)
    }

    # 2. Load MATH train (Levels 3-5) with clean fallback across public mirrors
    math_pool: list[BenchmarkExample] = []
    math_loaded = False
    for ds_id, cfg_list in [
        ("DigitalLearningGmbH/MATH-lighteval", ["default"]),
        ("EleutherAI/hendrycks_math", [
            "algebra",
            "counting_and_probability",
            "geometry",
            "intermediate_algebra",
            "number_theory",
            "prealgebra",
            "precalculus",
        ]),
    ]:
        try:
            idx_counter = 0
            for cfg in cfg_list:
                ds_tr = load_dataset(ds_id, cfg, split="train") if cfg != "default" else load_dataset(ds_id, split="train")
                for row in ds_tr:
                    q = str(row["problem"]).strip()
                    if _norm_q_hash(q) in forbidden_hashes:
                        continue
                    lvl_raw = str(row.get("level", "Level 3"))
                    lvl = int("".join(ch for ch in lvl_raw if ch.isdigit()) or "3")
                    if lvl not in math_levels:
                        continue
                    subj = str(row.get("type", cfg)).lower().replace(" ", "_")
                    sol = str(row.get("solution", row.get("answer", "")))
                    from bayes_plug.benchmarks.grader import extract_boxed
                    ans = extract_boxed(sol) or str(row.get("answer", "")).strip()
                    if not ans:
                        continue
                    math_pool.append(
                        BenchmarkExample(
                            example_id=f"math_tr_{idx_counter:05d}",
                            benchmark="math_train",
                            task_id=f"math/{subj}/L{lvl}",
                            question=q,
                            target=ans,
                            domain="math",
                            level=lvl,
                        )
                    )
                    idx_counter += 1
            if math_pool:
                math_loaded = True
                break
        except Exception:
            math_pool = []

    # 3. Load GSM8K train (excluding any test hash match)
    gsm_pool: list[BenchmarkExample] = []
    if include_gsm8k_train:
        ds_gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
        for idx, row in enumerate(ds_gsm_tr):
            q = str(row["question"]).strip()
            if _norm_q_hash(q) in forbidden_hashes:
                continue
            ans = str(row["answer"]).split("####")[-1].strip()
            gsm_pool.append(
                BenchmarkExample(
                    example_id=f"gsm8k_tr_{idx:05d}",
                    benchmark="gsm8k_train",
                    task_id="gsm8k/arithmetic",
                    question=q,
                    target=ans,
                    domain="math",
                    level=1,
                )
            )

    rng = random.Random(seed)
    rng.shuffle(math_pool)
    rng.shuffle(gsm_pool)

    # Split disjoint dev & train (75% MATH L3-5 + 25% GSM8K if both loaded -> rich difficulty spectrum!)
    n_math_dev = min(len(math_pool) // 5, int(round(max_dev * 0.7))) if math_loaded else 0
    n_gsm_dev = min(len(gsm_pool) // 5, max_dev - n_math_dev)
    dev_examples = math_pool[:n_math_dev] + gsm_pool[:n_gsm_dev]
    rem_math = math_pool[n_math_dev:]
    rem_gsm = gsm_pool[n_gsm_dev:]

    n_math_tr = min(len(rem_math), int(round(max_train * 0.75))) if math_loaded else 0
    n_gsm_tr = min(len(rem_gsm), max_train - n_math_tr)
    train_examples = rem_math[:n_math_tr] + rem_gsm[:n_gsm_tr]
    rng.shuffle(train_examples)
    rng.shuffle(dev_examples)

    return {
        "train": train_examples,
        "dev": dev_examples,
        "test_math500": test_math500,
        "test_gsm8k": test_gsm8k,
        "test_aime24": test_aime24,
    }


def load_suite2_bbh(
    cal_per_task: int = 25,
    val_per_task: int = 25,
    heldout_every_n: int = 4,
) -> dict[str, list[BenchmarkExample]]:
    """Load Suite 2 (BBH 27 tasks) with strict index-based cal/val/test & seen/unseen task splits.

    Tries Parquet-native mirrors first (`Joschka/big_bench_hard`, `maveriq/bigbenchhard`)
    before falling back to `lukaemon/bbh` so it works cleanly on `datasets >= 3.x`.
    """
    from datasets import get_dataset_config_names, load_dataset  # type: ignore

    train_seen: list[BenchmarkExample] = []
    val_seen: list[BenchmarkExample] = []
    val_unseen: list[BenchmarkExample] = []
    test_seen: list[BenchmarkExample] = []
    test_unseen: list[BenchmarkExample] = []

    mirrors = [
        ("Joschka/big_bench_hard", ("train", "test")),
        ("maveriq/bigbenchhard", ("train", "test")),
        ("lukaemon/bbh", ("test", "train")),
    ]
    last_err: Exception | None = None
    for ds_name, split_candidates in mirrors:
        try:
            raw_configs = sorted(get_dataset_config_names(ds_name))
            configs = [c for c in raw_configs if c not in {"few_shot_prompts", "default"}]
            if not configs:
                continue
            tmp_train: list[BenchmarkExample] = []
            tmp_val_s: list[BenchmarkExample] = []
            tmp_val_u: list[BenchmarkExample] = []
            tmp_test_s: list[BenchmarkExample] = []
            tmp_test_u: list[BenchmarkExample] = []

            for t_idx, task in enumerate(configs):
                is_heldout = (heldout_every_n > 0) and (t_idx % heldout_every_n == 0)
                ds = None
                for sp in split_candidates:
                    try:
                        ds = load_dataset(ds_name, task, split=sp)
                        break
                    except Exception:
                        continue
                if ds is None:
                    continue
                for idx, row in enumerate(ds):
                    q_text = str(row.get("input", row.get("question", ""))).strip()
                    t_text = str(row.get("target", row.get("answer", ""))).strip()
                    if not q_text or not t_text:
                        continue
                    ex = BenchmarkExample(
                        example_id=f"bbh/{task}/{idx:04d}",
                        benchmark="bbh",
                        task_id=f"bbh/{task}",
                        question=q_text,
                        target=t_text,
                        domain="reasoning",
                    )
                    if idx < cal_per_task:
                        if not is_heldout:
                            tmp_train.append(ex)
                    elif idx < cal_per_task + val_per_task:
                        if is_heldout:
                            tmp_val_u.append(ex)
                        else:
                            tmp_val_s.append(ex)
                    else:
                        if is_heldout:
                            tmp_test_u.append(ex)
                        else:
                            tmp_test_s.append(ex)
            if tmp_train and tmp_test_s:
                train_seen = tmp_train
                val_seen = tmp_val_s
                val_unseen = tmp_val_u
                test_seen = tmp_test_s
                test_unseen = tmp_test_u
                break
        except Exception as exc:
            last_err = exc
            continue

    if not train_seen:
        raise RuntimeError(f"Failed to load Suite 2 BBH from any mirror; last error: {last_err}")

    return {
        "train": train_seen,
        "val_seen": val_seen,
        "val_unseen": val_unseen,
        "test_seen": test_seen,
        "test_unseen": test_unseen,
    }
