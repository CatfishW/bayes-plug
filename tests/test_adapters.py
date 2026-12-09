"""Unit & integration tests for TRL/verl/DSPy adapters, CDEC token credit, VFC, and math/reasoning graders."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from bayes_plug.allocator import plan_wave1_allocation, plan_wave2_allocation
import json
from bayes_plug.benchmarks.grader import grade_code_answer, grade_math_answer, grade_mcq_answer, grade_reasoning_answer
from bayes_plug.cbrr import CBRRRouter, CandidateCalibrationRow
from bayes_plug.config import BayesPlugConfig, CBRRConfig
from bayes_plug.dspy_router import CBRRModule, GEPACandidate, extract_pareto_frontier
from bayes_plug.frontier_cache import VerifiedFrontierCache
from bayes_plug.posterior import HierarchicalBayesTracker
from bayes_plug.token_credit import (
    combine_with_asymmetric_entropy_torch,
    compute_contrastive_token_weights,
)
from bayes_plug.trl import BayesPlugAdvantageHook
from bayes_plug.verl import VerlBayesPlugState, compute_bayes_plug_cloo_advantage


def test_verl_advantage_estimator_signature_and_k1():
    """Verify verl drop-in handles mixed k_i including k_i=1 and all-0 groups cleanly."""
    state = VerlBayesPlugState(BayesPlugConfig(baseline_mode="cloo"))
    # 5 rollouts across 3 prompts: p0 has k=1 (fail), p1 has k=2 (all-0), p2 has k=2 (mixed)
    rewards = torch.zeros((5, 6), dtype=torch.float32)
    rewards[4, 5] = 1.0  # only last rollout succeeds
    mask = torch.ones((5, 6), dtype=torch.float32)
    index = np.array(["p0", "p1", "p1", "p2", "p2"])

    adv, ret = compute_bayes_plug_cloo_advantage(rewards, mask, index, state=state, kl_divergence=0.02)
    assert adv.shape == (5, 6)
    assert ret.shape == (5, 6)
    # p0 (k=1) has strictly non-zero unbiased negative advantage!
    assert float(adv[0, 0]) < -0.1
    # p1 (k=2, all-0) has self-damped non-zero negative advantage!
    assert float(adv[1, 0]) < -0.05
    assert abs(float(adv[1, 0])) < abs(float(adv[0, 0]))
    # p2 (mixed): success > 0, failure < 0
    assert float(adv[4, 0]) > 0.2
    assert float(adv[3, 0]) < -0.2


def test_trl_hook_and_cdec_mean_one_normalization():
    """Verify TRL hook + CDEC contrastive & asymmetric entropy weights preserve mean=1.0 per sequence."""
    cfg = BayesPlugConfig(baseline_mode="cloo", use_token_credit=True, contrastive_strength=0.6)
    hook = BayesPlugAdvantageHook(cfg)

    prompts = ["Solve x^2=9", "Solve x^2=9", "Solve x^2=9", "Solve x^2=9"]
    # Shared prefix [10, 11, 12], then diverging winning [20, 21] vs losing [30, 31]
    comp_ids = [
        [10, 11, 12, 20, 21, 22],
        [10, 11, 12, 30, 31, 32],
        [10, 11, 12, 30, 31, 33],
        [10, 11, 12, 30, 34, 35],
    ]
    rewards = [1.0, 0.0, 0.0, 0.0]

    res = hook.compute_batch_advantages_and_weights(prompts, comp_ids, rewards, kl_divergence=0.01)
    assert res["nonzero_fraction"] == 1.0
    assert res["advantages"][0] > 0.5
    assert res["advantages"][1] < -0.1

    w_pos = res["contrastive_token_weights"][0]
    w_neg = res["contrastive_token_weights"][1]
    # Mean 1.0 invariant!
    assert abs(float(np.mean(w_pos)) - 1.0) < 1e-5
    assert abs(float(np.mean(w_neg)) - 1.0) < 1e-5
    # Diverging winning tokens [20,21,22] get STRICTLY higher credit than shared prefix [10,11,12]!
    assert float(np.mean(w_pos[3:])) > float(np.mean(w_pos[:3])) * 1.3
    # Diverging losing tokens [30,31,32] get STRICTLY higher penalty focus than shared prefix!
    assert float(np.mean(w_neg[3:])) > float(np.mean(w_neg[:3])) * 1.3

    # Fuse with GPU/torch asymmetric entropy gating
    ent = torch.tensor([[0.1, 0.1, 0.2, 1.5, 1.8, 0.2], [0.1, 0.1, 0.2, 0.05, 1.8, 0.05]])
    mask = torch.ones((2, 6))
    adv = torch.tensor([0.7, -0.3])
    cw = torch.tensor(np.stack([w_pos, w_neg], axis=0))
    fused = combine_with_asymmetric_entropy_torch(ent, mask, adv, cw, cfg)
    assert torch.allclose(fused.mean(dim=1), torch.ones(2), atol=1e-4)
    # On negative rollout, low-entropy token 3 (H=0.05) should get higher penalty weight than high-entropy token 4 (H=1.8)
    assert float(fused[1, 3]) > float(fused[1, 4])


def test_two_wave_allocator_focuses_budget_on_frontier():
    """Verify Wave 2 focuses extra rollouts on 1/2 split frontier prompts and skips confident 2/2 or 0/2."""
    cfg = BayesPlugConfig(allocator_mode="bayes_two_wave", k_max=8, wave1_fraction=0.5)
    tracker = HierarchicalBayesTracker(cfg)
    for pid in ["easy", "frontier", "impossible"]:
        tracker.register_prompt(pid, f"Problem {pid}", task_id="math")
    tracker.states["easy"].wins = 8.0
    tracker.states["impossible"].losses = 8.0
    snap1 = tracker.snapshot(["easy", "frontier", "impossible"])

    alloc1 = {"easy": 2, "frontier": 2, "impossible": 2}
    w1_outcomes = {
        "easy": [(1.0, 80), (1.0, 90)],
        "frontier": [(1.0, 150), (0.0, 160)],
        "impossible": [(0.0, 200), (0.0, 210)],
    }
    snap2 = tracker.snapshot_with_wave1(w1_outcomes, ["easy", "frontier", "impossible"])
    alloc2 = plan_wave2_allocation(
        alloc1,
        remaining_budget=6,
        g1_snapshot=snap2,
        config=cfg,
        wave1_rewards_by_prompt={k: [r for r, _ in v] for k, v in w1_outcomes.items()},
    )
    assert alloc2.get("frontier", 0) > alloc2.get("easy", 0)
    assert alloc2.get("frontier", 0) > alloc2.get("impossible", 0)


def test_vfc_records_and_rescues_all_zero():
    cfg = BayesPlugConfig(use_frontier_cache=True, vfc_max_age_steps=10, vfc_max_replays_per_step=4)
    vfc = VerifiedFrontierCache(cfg)
    vfc.record("p1", [1, 2, 3, 4], "short ok", step=2)
    vfc.record("p1", [1, 2, 3, 4, 5, 6], "longer ok", step=3)
    # Keeps shorter fresh solution
    assert vfc.get_fresh("p1", current_step=5).length == 4
    rescues = vfc.select_rescues(["p1", "p2"], current_step=5)
    assert len(rescues) == 1 and rescues[0].prompt_id == "p1"
    # Evicts when stale
    assert vfc.get_fresh("p1", current_step=20) is None


def test_dspy_gepa_cbrr_cluster_routing_without_task_ids():
    """Verify CBRR-Plug works cleanly even WITHOUT task_ids via unsupervised feature clustering."""
    cands = [
        GEPACandidate("direct_answer", "{question}", val_score=0.50, mean_tokens=15, per_example_correct={"e1": True, "e2": False}),
        GEPACandidate("gepa_alg", "{question} algebra", val_score=0.75, mean_tokens=120, per_example_correct={"e1": True, "e2": True}),
    ]
    frontier = extract_pareto_frontier(cands)
    assert {c.name for c in frontier} == {"direct_answer", "gepa_alg"}

    # 20 short easy prompts (anchor works) + 20 long complex LaTeX prompts (specialist works)
    cal_a, cal_s = [], []
    for i in range(20):
        q = f"What is {i} + 2?"
        cal_a.append(CandidateCalibrationRow(f"e_{i}", q, True, 12, task_id=None))
        cal_s.append(CandidateCalibrationRow(f"e_{i}", q, True, 140, task_id=None))
    for i in range(20):
        q = f"Prove and compute \\frac{{x^2 + {i}x}}{{x - 1}} = \\sqrt{{{i+5}}} for all integer solutions in probability?"
        cal_a.append(CandidateCalibrationRow(f"h_{i}", q, False, 15, task_id=None))
        cal_s.append(CandidateCalibrationRow(f"h_{i}", q, True, 160, task_id=None))

    mod = CBRRModule.from_dspy_gepa_pool(
        anchor_program=lambda q: f"direct:{q}",
        gepa_pareto_programs={"gepa_alg": lambda q: f"alg:{q}"},
        calibration_by_arm={"direct_answer": cal_a, "gepa_alg": cal_s},
        config=CBRRConfig(num_clusters=2, risk_alpha=0.10, min_net_wins=2),
    )
    arm_easy, _ = mod.select("What is 9 + 4?")
    arm_hard, _ = mod.select("Prove and compute \\frac{x^2 + 7x}{x - 1} = \\sqrt{19} for all integer solutions in probability?")
    assert arm_easy == "direct_answer"
    assert arm_hard == "gepa_alg"


def test_graders():
    assert grade_math_answer("Therefore the answer is \\boxed{\\frac{1}{2}}.", "0.5")
    assert grade_math_answer("<think>wait 2+2=4</think>The final answer is: 4", "4")
    assert grade_math_answer("#### 1,250", "1250")
    assert not grade_math_answer("\\boxed{41}", "42")
    assert grade_reasoning_answer("After elimination, The final answer is: (B)", "(B)")
    assert grade_reasoning_answer("The final answer is: B", "(B)")
    assert grade_reasoning_answer("The final answer is: Yes.", "Yes")
    # MCQ grader (GPQA-Diamond, MMLU-Pro, ARC-Challenge)
    assert grade_mcq_answer("Thus option D follows. \\boxed{D}", "D")
    assert grade_mcq_answer("The final answer is: (I).", "I")
    assert grade_mcq_answer("Therefore, Answer: C", "C")
    assert not grade_mcq_answer("\\boxed{A}", "B")
    # Sandboxed Python code execution grader (MBPP & HumanEval)
    mbpp_target = json.dumps({"kind": "mbpp", "test_imports": [], "test_setup_code": "", "test_list": ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]})
    assert grade_code_answer("```python\ndef add(a, b):\n    return a + b\n```", mbpp_target)
    assert not grade_code_answer("```python\ndef add(a, b):\n    return a - b\n```", mbpp_target)
    he_target = json.dumps({"kind": "humaneval", "prompt": "def sq(x: int) -> int:\n", "entry_point": "sq", "test_code": "def check(candidate):\n    assert candidate(4) == 16"})
    assert grade_code_answer("```python\ndef sq(x: int) -> int:\n    return x * x\n```", he_target)
    assert not grade_code_answer("```python\nwhile True: pass\n```", mbpp_target, timeout_sec=0.3)
