"""Exact numerical verification of Theorems 1-4 via high-sample Monte Carlo tests."""
from __future__ import annotations

import math
import numpy as np
import pytest

from bayes_plug.advantages import compute_advantages
from bayes_plug.allocator import plan_wave1_allocation, plan_wave2_allocation, waterfill_allocate
from bayes_plug.cbrr import CBRRRouter, CandidateCalibrationRow
from bayes_plug.config import BayesPlugConfig, CBRRConfig
from bayes_plug.posterior import HierarchicalBayesTracker


def test_theorem1_cloo_unbiasedness_single_and_multi_rollout():
    """Verify E[(r - b_{i,-j}^*) S(y) | F_{t-1}] == g_i for k=1, 2, 4, 8 (exact unbiasedness)."""
    rng = np.random.default_rng(123)
    # 1D Bernoulli policy: pi_theta(y=1) = sigmoid(theta) -> score S(1)=1-p, S(0)=-p, true grad g = p(1-p)
    p_true = 0.35
    g_true = p_true * (1.0 - p_true)

    for k in (1, 2, 4, 8):
        tracker = HierarchicalBayesTracker(BayesPlugConfig(baseline_mode="cloo", auto_empirical_bayes_m0=False, prior_strength=3.0, global_adv_norm=False, all_zero_scale=1.0, mixed_group_boost=1.0, all_one_efficiency_weight=0.0))
        tracker.register_prompt("p0", "Solve 2x + 3 = 7", task_id="alg")
        # Deliberately misspecified prior (b_prior ~ 0.72 != 0.35) to verify ZERO bias even under misspecification!
        tracker.states["p0"].wins = 5.0
        tracker.states["p0"].losses = 1.0
        snap = tracker.snapshot(["p0"])
        assert abs(snap.baseline("p0") - p_true) > 0.25

        n_trials = 25000
        est_grads = []
        for _ in range(n_trials):
            rewards = (rng.random(k) < p_true).astype(np.float64)
            scores = rewards - p_true  # exact score function d/dtheta log pi(y) for Bernoulli-sigmoid
            res = compute_advantages(
                prompt_ids=["p0"] * k,
                rewards=rewards.tolist(),
                lengths=[100] * k,
                snapshot=snap,
                config=tracker.config,
            )
            est_grads.append(float(np.mean(res.advantages * scores)))

        mean_est = float(np.mean(est_grads))
        se = float(np.std(est_grads) / math.sqrt(n_trials))
        assert abs(mean_est - g_true) < 4.0 * se, f"k={k}: mean={mean_est}, true={g_true}, se={se}"


def test_theorem1_two_wave_martingale_unbiasedness():
    """Verify 2-Wave Martingale Allocation has ZERO optional-stopping bias!"""
    rng = np.random.default_rng(999)
    p_true = 0.42
    g_true = p_true * (1.0 - p_true)

    cfg = BayesPlugConfig(
        baseline_mode="cloo",
        allocator_mode="bayes_two_wave",
        auto_empirical_bayes_m0=False,
        prior_strength=2.0,
        global_adv_norm=False,
        all_zero_scale=1.0,
        mixed_group_boost=1.0,
        all_one_efficiency_weight=0.0,
    )
    tracker = HierarchicalBayesTracker(cfg)
    tracker.register_prompt("p0", "Hard math problem", task_id="math")
    snap1 = tracker.snapshot(["p0"])

    n_trials = 30000
    weighted_sum = 0.0
    total_k = 0
    for _ in range(n_trials):
        # Wave 1: k1 = 2
        r1 = (rng.random(2) < p_true).astype(np.float64)
        s1 = r1 - p_true
        adv1 = compute_advantages(["p0", "p0"], r1.tolist(), [100, 100], snap1, cfg)
        weighted_sum += float(np.sum(adv1.advantages * s1))
        total_k += 2

        # Adaptive G_1-measurable Wave-2 count: k2 = 6 if Wave 1 was split (1/2), else k2 = 1!
        k2 = 6 if (r1[0] != r1[1]) else 1
        snap2 = tracker.snapshot_with_wave1({"p0": [(float(r1[0]), 100), (float(r1[1]), 100)]}, ["p0"])
        r2 = (rng.random(k2) < p_true).astype(np.float64)
        s2 = r2 - p_true
        adv2 = compute_advantages(["p0"] * k2, r2.tolist(), [100] * k2, snap2, cfg)
        weighted_sum += float(np.sum(adv2.advantages * s2))
        total_k += k2

    # E[Delta] / E[K] MUST equal g_true!
    est = weighted_sum / total_k
    assert abs(est - g_true) < 0.004, f"Two-wave martingale bias detected: est={est:.5f} vs true={g_true:.5f}"


def test_theorem2_cloo_strictly_dominates_rloo_and_spo_in_bayes_mse():
    """Verify CLOO excess baseline MSE strictly beats BOTH RLOO AND pure prior (SPO/VOLT-v1)."""
    rng = np.random.default_rng(7)
    alpha, beta = 2.0, 3.0  # m = 5.0
    m = alpha + beta
    k = 4
    n_trials = 40000

    p_draws = rng.beta(alpha, beta, size=n_trials)
    r_draws = (rng.random((n_trials, k)) < p_draws[:, None]).astype(np.float64)

    b_prior = alpha / m
    # Leave-one-out for j=0
    r_other = r_draws[:, 1:]
    b_rloo = np.mean(r_other, axis=1)
    b_cloo = (alpha + np.sum(r_other, axis=1)) / (m + k - 1.0)

    mse_spo = float(np.mean((b_prior - p_draws) ** 2))
    mse_rloo = float(np.mean((b_rloo - p_draws) ** 2))
    mse_cloo = float(np.mean((b_cloo - p_draws) ** 2))

    # Closed-form theoretical values from Theorem 2:
    e_bern_var = (alpha * beta) / (m * (m + 1.0))
    theo_spo = e_bern_var / m
    theo_rloo = e_bern_var / (k - 1.0)
    theo_cloo = e_bern_var / (m + k - 1.0)

    assert abs(mse_spo - theo_spo) < 0.002
    assert abs(mse_rloo - theo_rloo) < 0.002
    assert abs(mse_cloo - theo_cloo) < 0.002
    assert mse_cloo < mse_spo * 0.75
    assert mse_cloo < mse_rloo * 0.50


def test_theorem3_self_damping_degenerate_groups():
    """Verify CLOO gives non-zero, self-damping signal on all-0 and all-1 groups where GRPO/RLOO die."""
    cfg = BayesPlugConfig(baseline_mode="cloo", auto_empirical_bayes_m0=False, prior_strength=2.0, global_adv_norm=False, all_zero_scale=1.0, mixed_group_boost=1.0, all_one_efficiency_weight=0.0)
    tracker = HierarchicalBayesTracker(cfg)
    tracker.register_prompt("hard", "Prove Riemann hypothesis", task_id="math")
    snap = tracker.snapshot(["hard"])  # prior mean = 0.5, m = 2.0

    # All-0 group of k=4
    res_cloo = compute_advantages(["hard"] * 4, [0, 0, 0, 0], [120] * 4, snap, cfg)
    res_grpo = compute_advantages(["hard"] * 4, [0, 0, 0, 0], [120] * 4, snap, BayesPlugConfig(baseline_mode="grpo", global_adv_norm=False))
    res_volt = compute_advantages(["hard"] * 4, [0, 0, 0, 0], [120] * 4, snap, BayesPlugConfig(baseline_mode="volt_v1", global_adv_norm=False))

    # GRPO collapses to 0
    assert np.allclose(res_grpo.advantages, 0.0)
    # VOLT-v1 gives un-damped -0.5
    assert np.allclose(res_volt.advantages, -0.5)
    # CLOO gives self-damped -(2 / (2+3)) * 0.5 = -0.20!
    assert np.allclose(res_cloo.advantages, -0.20, atol=1e-6)
    assert res_cloo.nonzero_fraction == 1.0


def test_theorem4_cbrr_risk_control_prevents_regression():
    """Verify CBRR specializes on genuine gains and safely falls back to cheap anchor on noisy/worse tasks."""
    rng = np.random.default_rng(42)
    cal_anchor, cal_spec = [], []
    # Task A: specialist genuinely dominates (+40pp)
    for i in range(30):
        a_ok = i < 9
        s_ok = i < 21
        cal_anchor.append(CandidateCalibrationRow(f"A_{i}", f"Algebra task A item {i}", a_ok, 15, task_id="task_A"))
        cal_spec.append(CandidateCalibrationRow(f"A_{i}", f"Algebra task A item {i}", s_ok, 180, task_id="task_A"))
    # Task B: specialist is identical/noisy (+0pp, 10x tokens!)
    for i in range(30):
        a_ok = i < 18
        s_ok = i < 18
        cal_anchor.append(CandidateCalibrationRow(f"B_{i}", f"Simple lookup B item {i}", a_ok, 12, task_id="task_B"))
        cal_spec.append(CandidateCalibrationRow(f"B_{i}", f"Simple lookup B item {i}", s_ok, 190, task_id="task_B"))
    # Task C: specialist hurts (-20pp)
    for i in range(30):
        a_ok = i < 22
        s_ok = i < 16
        cal_anchor.append(CandidateCalibrationRow(f"C_{i}", f"Direct fact C item {i}", a_ok, 10, task_id="task_C"))
        cal_spec.append(CandidateCalibrationRow(f"C_{i}", f"Direct fact C item {i}", s_ok, 200, task_id="task_C"))

    router = CBRRRouter(CBRRConfig(anchor_name="direct_answer", risk_alpha=0.10, min_net_wins=2)).fit(
        {"direct_answer": cal_anchor, "gepa_specialist": cal_spec}
    )
    assert router.route("new query", task_id="task_A") == "gepa_specialist"
    assert router.route("new query", task_id="task_B") == "direct_answer"
    assert router.route("new query", task_id="task_C") == "direct_answer"
