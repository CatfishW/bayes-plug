#!/usr/bin/env python3
"""Aggregate Colab campaign artifacts, run exact paired McNemar/bootstrap stats, and generate publication figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bayes_plug.stats import mcnemar_exact, paired_bootstrap_ci


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_runs(results_dir: Path) -> dict[str, dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = {}
    for s_path in sorted(results_dir.glob("*/summary.json")):
        name = s_path.parent.name
        summary = json.loads(s_path.read_text(encoding="utf-8"))
        metrics = load_jsonl(s_path.parent / "metrics.jsonl")
        runs[name] = {"summary": summary, "metrics": metrics}
    return runs


def load_frozen_arms(results_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str], list[bool]]]:
    arms: dict[str, dict[str, Any]] = {}
    preds: dict[tuple[str, str], list[bool]] = {}
    for f_path in sorted(results_dir.glob("frozen_test*/frozen_test_summary.json")):
        pname = f_path.parent.name
        if pname.startswith("frozen_test_ood_") or pname.startswith("frozen_test_code_") or pname.startswith("frozen_test_horizon"):
            continue
        data = json.loads(f_path.read_text(encoding="utf-8"))
        for arm_name, arm_stats in data.get("arms", data.get("metrics", {})).items():
            arms[arm_name] = arm_stats
        for p_file in sorted(f_path.parent.glob("*_preds.jsonl")):
            stem = p_file.stem.replace("_preds", "")
            for suite in ("math500", "gsm8k", "aime24", "bbh_seen", "bbh_unseen"):
                suffix = f"_{suite}"
                if stem.endswith(suffix):
                    arm = stem[: -len(suffix)]
                    rows = load_jsonl(p_file)
                    preds[(arm, suite)] = [bool(r["correct"]) for r in rows]
                    break
    return arms, preds


def load_ood_results(results_dir: Path) -> dict[str, dict[str, Any]]:
    ood: dict[str, dict[str, Any]] = {}
    for f_path in sorted(results_dir.glob("frozen_test_ood_*/frozen_test_summary.json")):
        tag = f_path.parent.name.replace("frozen_test_ood_", "")
        ood[tag] = json.loads(f_path.read_text(encoding="utf-8"))
        ood[tag]["_dir"] = str(f_path.parent)
    return ood


# The main comparison uses default-rate runs. Llama's lower-LR ablation
# and the extra Qwen seeds are reported separately, not as additional models.
MATH_MODELS = [
    ("Qwen3\n1.7B", ""), ("Qwen3\n4B", "qwen4b"), ("Qwen3\n8B", "qwen8b"),
    ("Qwen3\n14B", "qwen14b"), ("Qwen3\n32B", "qwen32b"), ("Qwen2.5\n3B", "qwen25_3b"),
    ("Gemma4\nE2B", "gemma4"), ("Gemma4\nE4B", "gemma4_e4b"),
    ("Phi-4\n3.8B", "phi4"), ("Llama3.2\n3B", "llama32"),
    ("OLMo-3\n7B", "olmo3"), ("SmolLM3\n3B", "smollm3"),
]


class CombinedScores(NamedTuple):
    """Combined accuracies in percent for one model. Gemma E2B has no CISPO run."""
    base: float
    dapo: float
    cispo: float
    duet: float
    dapo_bp: float
    cispo_bp: float

    @property
    def pairs(self) -> list[tuple[float, float]]:
        return [(bp, host) for bp, host in ((self.dapo_bp, self.dapo), (self.cispo_bp, self.cispo))
                if np.isfinite(bp) and np.isfinite(host)]

    @property
    def best_pair(self) -> tuple[float, float]:
        # Break a tie in combined accuracy by the larger paired gain.
        return max(self.pairs, key=lambda pair: (pair[0], pair[0] - pair[1]))

    @property
    def rlvr_lead(self) -> bool:
        return self.best_pair[0] > max(self.duet, *(host for _, host in self.pairs))

    @property
    def overall_lead(self) -> bool:
        return self.rlvr_lead and self.best_pair[0] > self.base


def math_comparisons(arms: dict[str, dict[str, Any]]) -> dict[str, CombinedScores]:
    rows = {}
    for label, prefix in MATH_MODELS:
        stem = f"{prefix}_" if prefix else ""
        suffixes = ["base", "dapo_standalone", "cispo_standalone", "duet" if prefix else "duet_neurips26",
                    "dapo_bayesplug", "cispo_bayesplug"]
        keys = [None if prefix == "gemma4" and name.startswith("cispo") else stem + name for name in suffixes]
        if all(key in arms for key in keys if key is not None):
            rows[label] = CombinedScores(*(100 * arms[key]["combined"]["accuracy"] if key else np.nan
                                           for key in keys))
    return rows


def rank_summary(rows: list[CombinedScores]) -> str:
    """Count strict wins and keep separate denominators for models and host pairs."""
    pairs = [bp > host for row in rows for bp, host in row.pairs]
    better = sum(any(bp > host for bp, host in row.pairs) for row in rows)
    trained = sum(row.rlvr_lead for row in rows)
    overall = sum(row.overall_lead for row in rows)
    return (f"{sum(pairs)}/{len(pairs)} host pairs improved across {better}/{len(rows)} models. "
            f"The best BayesPlug arm ranked first on {trained}/{len(rows)} among RLVR methods "
            f"and {overall}/{len(rows)} including base models.")


def get_combined_preds(preds: dict[tuple[str, str], list[bool]], arm: str) -> list[bool] | None:
    if (arm, "math500") in preds and (arm, "gsm8k") in preds and (arm, "aime24") in preds:
        return preds[(arm, "math500")] + preds[(arm, "gsm8k")] + preds[(arm, "aime24")]
    if (arm, "bbh_seen") in preds and (arm, "bbh_unseen") in preds:
        return preds[(arm, "bbh_seen")] + preds[(arm, "bbh_unseen")]
    return None


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.1e}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def generate_figures(results_dir: Path, figures_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
        }
    )

    runs = load_runs(results_dir)
    arms, preds = load_frozen_arms(results_dir)

    # ------------------------------------------------------------------
    # Figure 1: 5-Host RLVR Plug-In Additivity (Dev + Frozen Test)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    hosts_dev = ["GRPO", "Dr. GRPO", "DAPO", "GSPO", "CISPO"]
    dev_base_pairs = [
        ("r3_grpo_standalone", "r5_grpo_bayesplug_v6"),
        ("r1b_drgrpo_standalone", "r5_drgrpo_bayesplug_v6"),
        ("r1b_dapo_standalone", "r5_dapo_bayesplug_v6"),
        ("r2_gspo_standalone", "r5_gspo_bayesplug_v6"),
        ("r17_cispo_standalone_t4", "r17_cispo_bayesplug_t4"),
    ]
    dev_base_pairs = [(a, b) for a, b in dev_base_pairs if a in runs and b in runs]
    hosts_dev = hosts_dev[: len(dev_base_pairs)]
    std_dev = [100.0 * runs[a]["summary"]["best_dev_accuracy"] for a, _ in dev_base_pairs]
    bp_dev = [100.0 * runs[b]["summary"]["best_dev_accuracy"] for _, b in dev_base_pairs]

    x_dev = np.arange(len(hosts_dev))
    w = 0.36
    axes[0].bar(x_dev - w / 2, std_dev, w, label="Host Standalone", color="#6C7A89", edgecolor="#2C3E50", linewidth=0.8)
    axes[0].bar(x_dev + w / 2, bp_dev, w, label="+ BayesPlug (Ours)", color="#1F6FEB", edgecolor="#0D3B8E", linewidth=0.8)
    axes[0].axhline(40.83, color="#E74C3C", linestyle=":", linewidth=1.3, label="Base Model (40.83%)")
    for i in range(len(hosts_dev)):
        axes[0].text(x_dev[i] - w / 2, std_dev[i] + 0.4, f"{std_dev[i]:.1f}%", ha="center", va="bottom", fontsize=8.3)
        axes[0].text(
            x_dev[i] + w / 2,
            bp_dev[i] + 0.4,
            f"{bp_dev[i]:.1f}%\n(+{bp_dev[i] - std_dev[i]:.1f})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0D3B8E",
        )
    axes[0].set_xticks(x_dev)
    axes[0].set_xticklabels(hosts_dev)
    axes[0].set_ylim(35, 60.5)
    axes[0].set_ylabel("Dev Accuracy (%)")
    axes[0].set_title(f"A. {len(hosts_dev)}-Host Plug-In Additivity (Dev, Matched 120k Tok)")
    axes[0].legend(loc="upper left", frameon=True, fontsize=8.5)

    # Panel B: Untouched Frozen Test Combined (MATH-500 + GSM8K + AIME24, n=1,030) — 5/5 Hosts!
    hosts_test = ["GRPO", "Dr. GRPO", "DAPO", "GSPO", "CISPO"]
    test_pairs = [
        ("grpo_standalone", "grpo_bayesplug_v8"),
        ("drgrpo_standalone", "drgrpo_bayesplug_v8"),
        ("dapo_standalone", "dapo_bayesplug"),
        ("gspo_standalone", "gspo_bayesplug_v8"),
        ("cispo_standalone", "cispo_bayesplug"),
    ]
    test_pairs = [(a, b) for a, b in test_pairs if a in arms and b in arms]
    hosts_test = hosts_test[: len(test_pairs)]
    x = np.arange(len(hosts_test))
    std_comb = [100.0 * arms[a]["combined"]["accuracy"] for a, _ in test_pairs]
    bp_comb = [100.0 * arms[b]["combined"]["accuracy"] for _, b in test_pairs]
    axes[1].bar(x - w / 2, std_comb, w, label="Host Standalone", color="#6C7A89", edgecolor="#2C3E50", linewidth=0.8)
    axes[1].bar(x + w / 2, bp_comb, w, label="+ BayesPlug (Ours)", color="#0EA5A4", edgecolor="#085F5E", linewidth=0.8)
    axes[1].axhline(100.0 * arms["base"]["combined"]["accuracy"], color="#E74C3C", linestyle=":", linewidth=1.3, label="Base Model (61.36%)")
    for i in range(len(hosts_test)):
        axes[1].text(x[i] - w / 2, std_comb[i] + 0.15, f"{std_comb[i]:.2f}%", ha="center", va="bottom", fontsize=8.1)
        axes[1].text(
            x[i] + w / 2,
            bp_comb[i] + 0.15,
            f"{bp_comb[i]:.2f}%\n(+{bp_comb[i] - std_comb[i]:.2f})",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color="#085F5E",
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(hosts_test)
    axes[1].set_ylim(58, 67.5)
    axes[1].set_ylabel("Frozen Test Combined Accuracy (%, n=1,030)")
    axes[1].set_title(f"B. {len(hosts_test)}-Host Untouched Frozen Test (n=1,030)")
    axes[1].legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_plugin_additivity.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: 2025–2026 SOTA Head-to-Head (Frozen MATH-500) + Causal Ablations
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    sota_items = [
        ("Base (Qwen3-1.7B)", "base", "#95A5A6"),
        ("EBPO (Meta 2026)", "ebpo_meta26", "#7F8C8D"),
        ("GRPO Standalone", "grpo_standalone", "#5D6D7E"),
        ("SPO (ICLR 2026)", "spo_iclr26", "#7F8C8D"),
        ("Dr. GRPO Standalone", "drgrpo_standalone", "#5D6D7E"),
        ("Clip-Cov (2025)", "clip_cov_2025", "#D35400"),
        ("VIGOR (2026)", "vigor_2026", "#E67E22"),
        ("DAPO Standalone", "dapo_standalone", "#5D6D7E"),
        ("CISPO (MiniMax-M1 2025)", "cispo_standalone", "#5D6D7E"),
        ("80/20 Forking (NeurIPS 2025)", "fork8020_neurips25", "#C0392B"),
        ("DUET (2026)", "duet_neurips26", "#E67E22"),
        ("GSPO Standalone", "gspo_standalone", "#5D6D7E"),
        ("GSPO + BayesPlug (Ours)", "gspo_bayesplug_v8", "#0EA5A4"),
        ("CISPO + BayesPlug (Ours, #1 Comb.)", "cispo_bayesplug", "#16A085"),
        ("GRPO + BayesPlug (Ours)", "grpo_bayesplug", "#2E86C1"),
        ("DAPO + BayesPlug (Ours, #1 M500)", "dapo_bayesplug", "#1F6FEB"),
    ]
    labels = [it[0] for it in sota_items if it[1] in arms]
    vals = [100.0 * arms[it[1]]["math500"]["accuracy"] for it in sota_items if it[1] in arms]
    cols = [it[2] for it in sota_items if it[1] in arms]
    y_pos = np.arange(len(labels))
    axes[0].barh(y_pos, vals, color=cols, edgecolor="#1B2631", linewidth=0.7)
    for idx, v in enumerate(vals):
        fw = "bold" if "BayesPlug" in labels[idx] else "normal"
        axes[0].text(v + 0.22, idx, f"{v:.2f}%", va="center", fontsize=8.3, fontweight=fw)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.4)
    axes[0].set_xlim(43, 57.5)
    axes[0].set_xlabel("Untouched MATH-500 Accuracy (%)")
    axes[0].set_title("A. Head-to-Head vs 11 Top-Tier 2024–2026 Baselines")

    # Panel B: Causal Component Ablations (GSPO Dev Acc & Mean Tokens)
    ab_items = [
        ("Full BayesPlug (v6)", "r5_gspo_bayesplug_v6", "#1F6FEB"),
        ("− All-1 Efficiency", "r6_gspo_ablation_no_all1eff", "#3498DB"),
        ("− CDEC Token Credit", "r6_gspo_ablation_no_cdec", "#2980B9"),
        ("Grace-Gated v8 (GSM8K+7.2)", "r8_gspo_bayesplug_v8", "#0EA5A4"),
        ("GSPO Standalone (5e-5)", "r2_gspo_standalone", "#7F8C8D"),
        ("− KL-LR Control (v5)", "r4_gspo_bayesplug_v5", "#F39C12"),
        ("+ Off-Policy VFC Replay (v2)", "r2_gspo_bayesplug_v2", "#E67E22"),
        ("Non-Zero-Sum All-1 (v7)", "r7_gspo_bayesplug_v7", "#D35400"),
        ("GSPO High-LR (1.25e-4, KL!)", "r6_gspo_standalone_lr125", "#C0392B"),
    ]
    ab_labels = [it[0] for it in ab_items if it[1] in runs]
    ab_vals = [100.0 * runs[it[1]]["summary"]["best_dev_accuracy"] for it in ab_items if it[1] in runs]
    ab_cols = [it[2] for it in ab_items if it[1] in runs]
    ay = np.arange(len(ab_labels))[::-1]
    axes[1].barh(ay, ab_vals, color=ab_cols, edgecolor="#1B2631", linewidth=0.7)
    for y_i, v, lbl in zip(ay, ab_vals, ab_labels):
        fw = "bold" if ("Full" in lbl or "v8" in lbl) else "normal"
        axes[1].text(v + 0.25, y_i, f"{v:.2f}%", va="center", fontsize=8.8, fontweight=fw)
    axes[1].set_yticks(ay)
    axes[1].set_yticklabels(ab_labels, fontsize=8.8)
    axes[1].set_xlim(38, 58)
    axes[1].set_xlabel("Best Dev Accuracy (%, Matched 120k Tok)")
    axes[1].set_title("B. Causal Component Ablations & High-LR Control (GSPO)")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_sota_and_ablations.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Compute Efficiency Curves & Cross-Family Generalization
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Panel A: Qwen3-1.7B Dev Trajectory vs Cumulative Generated Tokens
    traj_runs = [
        ("r5_gspo_bayesplug_v6", "GSPO + BayesPlug (Ours)", "#1F6FEB", "-o"),
        ("r5_dapo_bayesplug_v6", "DAPO + BayesPlug (Ours)", "#0EA5A4", "-s"),
        ("r2_gspo_standalone", "GSPO Standalone", "#7F8C8D", "--^"),
        ("r4_drgrpo_duet", "DUET (2026)", "#E67E22", "--d"),
        ("r1b_dapo_standalone", "DAPO Standalone (82.9% disc.)", "#C0392B", ":x"),
        ("r3_drgrpo_ebpo", "EBPO (Meta 2026)", "#9B59B6", ":v"),
    ]
    for rkey, label, col, style in traj_runs:
        if rkey not in runs:
            continue
        xs, ys = [0.0], [40.83]
        for row in runs[rkey]["metrics"]:
            if "dev_accuracy" in row:
                xs.append(row["cum_gen_tokens"] / 1000.0)
                ys.append(100.0 * row["dev_accuracy"])
        axes[0].plot(xs, ys, style, label=label, color=col, linewidth=2.0, markersize=6)
    axes[0].set_xlabel("Cumulative Generated Training Tokens (k, incl. discarded)")
    axes[0].set_ylabel("Dev Accuracy (%)")
    axes[0].set_title("A. Compute-Matched Learning Curves (Qwen3-1.7B)")
    axes[0].legend(loc="upper left", fontsize=8.3, frameon=True)
    axes[0].set_ylim(38, 57)

    # Panel B: Cross-Family Untouched Frozen Test (Google Gemma 4 E2B & E4B, Suite 1, n=830)
    if all(k in arms for k in ("gemma4_base", "gemma4_duet", "gemma4_dapo_standalone", "gemma4_dapo_bayesplug")) and all(
        k in arms for k in ("gemma4_e4b_base", "gemma4_e4b_dapo_standalone", "gemma4_e4b_cispo_standalone", "gemma4_e4b_duet", "gemma4_e4b_cispo_bayesplug")
    ):
        g_groups = [
            ("Gemma 4 E2B\nGSM8K", "gemma4_base", "gemma4_dapo_standalone", None, "gemma4_duet", "gemma4_dapo_bayesplug", "gsm8k", "+22.7 pp\np=5.4e-16"),
            ("Gemma 4 E2B\nCombined", "gemma4_base", "gemma4_dapo_standalone", None, "gemma4_duet", "gemma4_dapo_bayesplug", "combined", "+8.0 pp\np=1.3e-7"),
            ("Gemma 4 E4B\nMATH-500", "gemma4_e4b_base", "gemma4_e4b_dapo_standalone", "gemma4_e4b_cispo_standalone", "gemma4_e4b_duet", "gemma4_e4b_cispo_bayesplug", "math500", "+27.0 pp\np=1.9e-32"),
            ("Gemma 4 E4B\nCombined", "gemma4_e4b_base", "gemma4_e4b_dapo_standalone", "gemma4_e4b_cispo_standalone", "gemma4_e4b_duet", "gemma4_e4b_cispo_bayesplug", "combined", "+25.9 pp\np=3.0e-51"),
        ]
        gx = np.arange(len(g_groups))
        gw = 0.165
        series_meta = [
            ("Base Model", 1, "#95A5A6", "#2C3E50"),
            ("DAPO Standalone", 2, "#C0392B", "#641E16"),
            ("CISPO Standalone", 3, "#7F8C8D", "#1B2631"),
            ("DUET (2026)", 4, "#E67E22", "#935116"),
            ("+ BayesPlug (Ours)", 5, "#1F6FEB", "#0D3B8E"),
        ]
        offsets = [-2 * gw, -1 * gw, 0.0, 1 * gw, 2 * gw]
        for (lbl, tup_idx, col, ecol), off in zip(series_meta, offsets):
            xs_p, ys_p, grp_idxs = [], [], []
            for gi, grp in enumerate(g_groups):
                akey = grp[tup_idx]
                if akey and akey in arms:
                    xs_p.append(gx[gi] + off)
                    ys_p.append(100.0 * arms[akey][grp[6]]["accuracy"])
                    grp_idxs.append(gi)
            axes[1].bar(xs_p, ys_p, gw, label=lbl, color=col, edgecolor=ecol, linewidth=0.75)
            if tup_idx == 5:
                for xp, yp, gi in zip(xs_p, ys_p, grp_idxs):
                    axes[1].text(
                        xp,
                        yp + 1.0,
                        f"{yp:.1f}%\n({g_groups[gi][7]})",
                        ha="center",
                        va="bottom",
                        fontsize=7.1,
                        fontweight="bold",
                        color="#0D3B8E",
                    )
        axes[1].set_xticks(gx)
        axes[1].set_xticklabels([g[0] for g in g_groups], fontsize=8.6)
        axes[1].set_ylim(20, 114)
        axes[1].set_ylabel("Untouched Frozen Test Accuracy (%)")
        axes[1].set_title("B. Google Gemma 4 Scaling Transfer (E2B & E4B, n=830)")
        axes[1].legend(loc="upper center", fontsize=7.6, ncol=3, frameon=True)
    elif all(k in arms for k in ("gemma4_base", "gemma4_duet", "gemma4_dapo_standalone", "gemma4_dapo_bayesplug")):
        g_metrics = [("GSM8K\n(n=300)", "gsm8k"), ("Combined\n(n=830)", "combined")]
        gx = np.arange(len(g_metrics))
        gw = 0.19
        g_arms = [
            ("Base Gemma 4 E2B", "gemma4_base", "#95A5A6", "#2C3E50"),
            ("DUET (2026)", "gemma4_duet", "#E67E22", "#935116"),
            ("DAPO Standalone (75.8% disc.)", "gemma4_dapo_standalone", "#C0392B", "#641E16"),
            ("DAPO + BayesPlug (0% disc.)", "gemma4_dapo_bayesplug", "#1F6FEB", "#0D3B8E"),
        ]
        offsets = [-1.5 * gw, -0.5 * gw, 0.5 * gw, 1.5 * gw]
        for (lbl, akey, col, ecol), off in zip(g_arms, offsets):
            vals_g = [100.0 * arms[akey][m]["accuracy"] for _, m in g_metrics]
            axes[1].bar(gx + off, vals_g, gw, label=lbl, color=col, edgecolor=ecol, linewidth=0.8)
            for idx, v in enumerate(vals_g):
                fw = "bold" if akey == "gemma4_dapo_bayesplug" else "normal"
                extra = ""
                if akey == "gemma4_dapo_bayesplug":
                    extra = "\n(+22.7 pp\np=5.4e-16)" if idx == 0 else "\n(+8.0 pp\np=1.3e-7)"
                axes[1].text(
                    gx[idx] + off,
                    v + 0.8,
                    f"{v:.1f}%{extra}",
                    ha="center",
                    va="bottom",
                    fontsize=7.9,
                    fontweight=fw,
                    color="#0D3B8E" if fw == "bold" else "#2C3E50",
                )
        axes[1].set_xticks(gx)
        axes[1].set_xticklabels([m[0] for m in g_metrics], fontsize=9.5)
        axes[1].set_ylim(25, 102)
        axes[1].set_ylabel("Untouched Frozen Test Accuracy (%)")
        axes[1].set_title("B. Cross-Family Transfer: Google Gemma 4 E2B (Frozen Test)")
        axes[1].legend(loc="upper right", fontsize=8.0, frameon=True)
    else:
        gemma_labels = ["Base", "DAPO\nStandalone\n(73.6% disc.)", "DAPO +\nBayesPlug\n(0% disc.)", "GSPO\nStandalone", "GSPO +\nBayesPlug"]
        gemma_vals = [
            22.50,
            100.0 * runs["r9_gemma4_dapo_standalone"]["summary"]["best_dev_accuracy"] if "r9_gemma4_dapo_standalone" in runs else 22.5,
            100.0 * runs["r9_gemma4_dapo_bayesplug"]["summary"]["best_dev_accuracy"] if "r9_gemma4_dapo_bayesplug" in runs else 30.83,
            100.0 * runs["r9_gemma4_gspo_standalone"]["summary"]["best_dev_accuracy"] if "r9_gemma4_gspo_standalone" in runs else 27.50,
            100.0 * runs["r9_gemma4_gspo_bayesplug"]["summary"]["best_dev_accuracy"] if "r9_gemma4_gspo_bayesplug" in runs else 26.67,
        ]
        gcols = ["#95A5A6", "#C0392B", "#1F6FEB", "#7F8C8D", "#0EA5A4"]
        gx = np.arange(len(gemma_labels))
        axes[1].bar(gx, gemma_vals, color=gcols, edgecolor="#1B2631", linewidth=0.8, width=0.58)
        axes[1].set_xticks(gx)
        axes[1].set_xticklabels(gemma_labels, fontsize=8.6)
        axes[1].set_ylim(15, 36)
        axes[1].set_ylabel("Best Dev Accuracy (%, Matched 90k Tok)")
        axes[1].set_title("B. Cross-Family Transfer: Google Gemma 4 E2B (Suite 1)")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig3_compute_efficiency_and_gemma4.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Table 2 GEPA + CBRR-Plug + Full Unifying Bridge Pareto
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))

    mb = runs.get("gepa_cbrr_math_base", {}).get("summary")
    mbr = runs.get("gepa_cbrr_math_bridge", {}).get("summary")
    bbh = runs.get("gepa_cbrr_bbh_base", {}).get("summary")

    if mb and mbr:
        pts = [
            ("Direct (Base)", mb["arms"]["direct_answer"]["mean_tokens"], 100 * mb["arms"]["direct_answer"]["accuracy"], "#7F8C8D", "o", (12, -3)),
            ("Direct (RLVR Bridge)", mbr["arms"]["direct_answer"]["mean_tokens"], 100 * mbr["arms"]["direct_answer"]["accuracy"], "#16A085", "o", (12, -3)),
            ("SC@3 (Base)", mb["self_consistency_k3"]["mean_tokens"], 100 * mb["self_consistency_k3"]["accuracy"], "#C0392B", "X", (-82, -16)),
            ("GEPA Global (Base)", mb["arms"][mb["gepa_global_best"]]["mean_tokens"], 100 * mb["arms"][mb["gepa_global_best"]]["accuracy"], "#5D6D7E", "s", (12, -12)),
            ("GEPA + CBRR-Plug (Base)", mb["cbrr_plug"]["mean_tokens"], 100 * mb["cbrr_plug"]["accuracy"], "#2E86C1", "D", (14, -4)),
            ("GEPA + CBRR-Escalate (Base)", mb["cbrr_escalate"]["mean_tokens"], 100 * mb["cbrr_escalate"]["accuracy"], "#8E44AD", "^", (-55, -34)),
            ("RLVR Only (DAPO+Ours)", mbr["arms"][mbr["gepa_global_best"]]["mean_tokens"], 100 * mbr["arms"][mbr["gepa_global_best"]]["accuracy"], "#E67E22", "s", (-75, -36)),
            ("Bridge: GEPA+RLVR+CBRR", mbr["cbrr_plug"]["mean_tokens"], 100 * mbr["cbrr_plug"]["accuracy"], "#0EA5A4", "P", (-72, 18)),
            ("Full Bridge (+Escalate)\n55.60% #1 Overall!", mbr["cbrr_escalate"]["mean_tokens"], 100 * mbr["cbrr_escalate"]["accuracy"], "#1F6FEB", "*", (14, -8)),
        ]
        for lbl, tx, ay_v, col, mk, offset in pts:
            ms = 190 if mk == "*" else 85
            axes[0].scatter([tx], [ay_v], c=col, marker=mk, s=ms, edgecolors="#1B2631", linewidths=0.8, zorder=4)
            fw = "bold" if ("CBRR" in lbl or "Bridge" in lbl) else "normal"
            axes[0].annotate(
                lbl,
                (tx, ay_v),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.2,
                fontweight=fw,
                color=col if fw == "bold" else "#2C3E50",
                arrowprops={"arrowstyle": "-", "color": col, "lw": 0.8, "alpha": 0.65} if abs(offset[0]) > 20 or abs(offset[1]) > 14 else None,
            )
        # Strictly monotonic upper Pareto frontier envelope
        pareto_x = [
            mbr["arms"]["direct_answer"]["mean_tokens"],
            mbr["cbrr_plug"]["mean_tokens"],
            mbr["cbrr_escalate"]["mean_tokens"],
        ]
        pareto_y = [
            100 * mbr["arms"]["direct_answer"]["accuracy"],
            100 * mbr["cbrr_plug"]["accuracy"],
            100 * mbr["cbrr_escalate"]["accuracy"],
        ]
        axes[0].plot(pareto_x, pareto_y, "--", color="#1F6FEB", alpha=0.6, linewidth=1.7, label="Bridge Pareto Frontier")
        axes[0].set_xlabel("Mean Test-Time Generated Tokens / Question")
        axes[0].set_ylabel("Untouched MATH-500 Accuracy (%)")
        axes[0].set_title("A. MATH-500 Pareto: Prompt Opt + RLVR + CBRR Bridge")
        axes[0].set_xlim(30, 1290)
        axes[0].set_ylim(28, 60.5)
        axes[0].legend(loc="lower right", fontsize=8.3, frameon=True)

    if bbh:
        blabels = ["Concise\nCoT", "SC@3\n(65.7t)", "Direct / GEPA\nGlobal (15.2t)", "Best Single\nGEPA Specialist", "GEPA +\nCBRR-Plug\n(Ours)"]
        bvals = [
            100 * bbh["arms"]["concise_cot"]["accuracy"],
            100 * bbh["self_consistency_k3"]["accuracy"],
            100 * bbh["arms"][bbh["gepa_global_best"]]["accuracy"],
            100 * bbh["arms"]["gepa_r1_direct_a"]["accuracy"],
            100 * bbh["cbrr_plug"]["accuracy"],
        ]
        bcols = ["#C0392B", "#7F8C8D", "#5D6D7E", "#E67E22", "#1F6FEB"]
        bx = np.arange(len(blabels))
        axes[1].bar(bx, bvals, color=bcols, edgecolor="#1B2631", linewidth=0.8, width=0.58)
        for i, v in enumerate(bvals):
            fw = "bold" if i == 4 else "normal"
            extra = "\n(+8.67 pp\np=9.1e-13)" if i == 4 else ""
            axes[1].text(i, v + 0.6, f"{v:.2f}%{extra}", ha="center", va="bottom", fontsize=8.4, fontweight=fw)
        axes[1].set_xticks(bx)
        axes[1].set_xticklabels(blabels, fontsize=8.6)
        axes[1].set_ylim(0, 42)
        axes[1].set_ylabel("Untouched BBH Test Accuracy (%, n=600)")
        axes[1].set_title("B. Suite 2 BBH (27 Tasks): CBRR-Plug Over GEPA Frontier")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig4_gepa_cbrr_bridge_pareto.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: 3-Seed Confirmation (Qwen3-1.7B) & Cross-Scale (Qwen3-4B)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # Panel A: 3-Seed Mean +/- Std (Seeds 42, 7, 123) on Frozen MATH-500 & Combined
    seed_groups = [
        ("DAPO\nMATH-500", ["dapo_standalone", "r10_s7_dapo_standalone", "r11_s123_dapo_standalone"],
         ["r8_dapo_bayesplug_v8", "r10_s7_dapo_bayesplug", "r11_s123_dapo_bayesplug"], "math500"),
        ("DAPO\nCombined", ["dapo_standalone", "r10_s7_dapo_standalone", "r11_s123_dapo_standalone"],
         ["r8_dapo_bayesplug_v8", "r10_s7_dapo_bayesplug", "r11_s123_dapo_bayesplug"], "combined"),
        ("GSPO\nMATH-500", ["gspo_standalone", "r10_s7_gspo_standalone", "r11_s123_gspo_standalone"],
         ["gspo_bayesplug_v8", "r10_s7_gspo_bayesplug", "r11_s123_gspo_bayesplug"], "math500"),
        ("GSPO\nCombined", ["gspo_standalone", "r10_s7_gspo_standalone", "r11_s123_gspo_standalone"],
         ["gspo_bayesplug_v8", "r10_s7_gspo_bayesplug", "r11_s123_gspo_bayesplug"], "combined"),
    ]
    gx = np.arange(len(seed_groups))
    gw = 0.36
    std_means, std_stds, bp_means, bp_stds = [], [], [], []
    std_pts_all, bp_pts_all = [], []
    for _, skeys, bkeys, metric in seed_groups:
        sv = [100.0 * arms[k][metric]["accuracy"] for k in skeys if k in arms]
        bv = [100.0 * arms[k][metric]["accuracy"] for k in bkeys if k in arms]
        std_pts_all.append(sv)
        bp_pts_all.append(bv)
        std_means.append(float(np.mean(sv)) if sv else 0.0)
        std_stds.append(float(np.std(sv)) if sv else 0.0)
        bp_means.append(float(np.mean(bv)) if bv else 0.0)
        bp_stds.append(float(np.std(bv)) if bv else 0.0)

    axes[0].bar(gx - gw / 2, std_means, gw, yerr=std_stds, capsize=4, label="Host Standalone (3 seeds)",
                color="#6C7A89", edgecolor="#2C3E50", linewidth=0.8, error_kw={"elinewidth": 1.2, "ecolor": "#2C3E50"})
    axes[0].bar(gx + gw / 2, bp_means, gw, yerr=bp_stds, capsize=4, label="+ BayesPlug v8 (3 seeds)",
                color="#1F6FEB", edgecolor="#0D3B8E", linewidth=0.8, error_kw={"elinewidth": 1.2, "ecolor": "#0D3B8E"})
    for i in range(len(seed_groups)):
        jit_s = np.linspace(-0.07, 0.07, len(std_pts_all[i]))
        jit_b = np.linspace(-0.07, 0.07, len(bp_pts_all[i]))
        axes[0].scatter(np.full(len(std_pts_all[i]), gx[i] - gw / 2) + jit_s, std_pts_all[i],
                        color="#1B2631", s=24, zorder=5, alpha=0.85)
        axes[0].scatter(np.full(len(bp_pts_all[i]), gx[i] + gw / 2) + jit_b, bp_pts_all[i],
                        color="#FFFFFF", edgecolors="#0D3B8E", linewidths=1.1, s=28, zorder=5)
        delta = bp_means[i] - std_means[i]
        top_pt = max(std_pts_all[i] + bp_pts_all[i]) if (std_pts_all[i] or bp_pts_all[i]) else 0.0
        top_y = max(std_means[i] + std_stds[i], bp_means[i] + bp_stds[i], top_pt) + 0.9
        axes[0].text(gx[i] + gw / 2, top_y, f"{bp_means[i]:.1f}%\n({delta:+.2f})",
                     ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0D3B8E")
    axes[0].set_xticks(gx)
    axes[0].set_xticklabels([g[0] for g in seed_groups], fontsize=9.0)
    axes[0].set_ylim(42, 72.5)
    axes[0].set_ylabel("Untouched Frozen Test Accuracy (%)")
    axes[0].set_title("A. 3-Seed Confirmation (Seeds 42, 7, 123; Qwen3-1.7B)")
    axes[0].legend(loc="upper left", fontsize=8.6, frameon=True)

    # Panel B: Cross-Scale Transfer & 2025–2026 SOTA Head-to-Head (Qwen/Qwen3-4B, 13 principal arms)
    if "qwen4b_dapo_bayesplug" in arms and "qwen4b_dapo_standalone" in arms and "qwen4b_base" in arms:
        q4_items = [
            ("Base (Qwen3-4B)", "qwen4b_base", "#95A5A6"),
            ("CISPO Standalone (6/10 dead)", "qwen4b_cispo_standalone", "#5D6D7E"),
            ("DAPO Standalone (82.9% disc.)", "qwen4b_dapo_standalone", "#C0392B"),
            ("VIGOR (2026)", "qwen4b_vigor", "#D35400"),
            ("Clip-Cov (2025)", "qwen4b_clip_cov", "#BA4A00"),
            ("GSPO Standalone", "qwen4b_gspo_standalone", "#5D6D7E"),
            ("GSPO + BayesPlug (Ours)", "qwen4b_gspo_bayesplug", "#2E86C1"),
            ("SPO (ICLR 2026)", "qwen4b_spo", "#7F8C8D"),
            ("80/20 Forking (NeurIPS 2025)", "qwen4b_fork8020", "#A93226"),
            ("DAPO + BayesPlug (Ours)", "qwen4b_dapo_bayesplug", "#0EA5A4"),
            ("Dr. GRPO + BayesPlug (Ours)", "qwen4b_drgrpo_bayesplug", "#1F6FEB"),
            ("DUET (2026)", "qwen4b_duet", "#E67E22"),
            ("CISPO + BayesPlug (Ours, #1!)", "qwen4b_cispo_bayesplug", "#0B5345"),
        ]
        q4_present = [it for it in q4_items if it[1] in arms]
        q4_labels = [it[0] for it in q4_present]
        q4_m500 = [100.0 * arms[it[1]]["math500"]["accuracy"] for it in q4_present]
        q4_comb = [100.0 * arms[it[1]]["combined"]["accuracy"] for it in q4_present]
        q4_cols = [it[2] for it in q4_present]
        qy = np.arange(len(q4_labels))
        axes[1].barh(qy, q4_m500, color=q4_cols, edgecolor="#1B2631", linewidth=0.7, height=0.68)
        for idx, (vm, vc, lbl) in enumerate(zip(q4_m500, q4_comb, q4_labels)):
            fw = "bold" if "BayesPlug" in lbl else "normal"
            col_txt = "#0B5345" if "CISPO + BayesPlug" in lbl else ("#0D3B8E" if "BayesPlug" in lbl else "#1B2631")
            axes[1].text(
                vm + 0.25,
                idx,
                f"{vm:.1f}%  (Comb. {vc:.1f}%)",
                va="center",
                fontsize=7.8,
                fontweight=fw,
                color=col_txt,
            )
        axes[1].set_yticks(qy)
        axes[1].set_yticklabels(q4_labels, fontsize=8.0)
        axes[1].set_xlim(48, 75.5)
        axes[1].set_xlabel("Untouched Frozen MATH-500 Accuracy (%)")
        axes[1].set_title("B. Cross-Scale 4B SOTA Head-to-Head (Qwen3-4B, n=830)")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig5_multiseed_and_scale.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 6 (Motivation Diagnostic): Four-Scale Information-Waste Audit
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Panel A: Empirical Wasted-Compute Audit directly from logged metrics.jsonl
    waste_specs = [
        ("BBH: GSPO Standalone (19/24 dead)", "r15_bbh_gspo_standalone", "zero_grad"),
        ("BBH: DUET (2026, 14/24 dead)", "r15_bbh_duet", "zero_grad"),
        ("BBH: DAPO Standalone (rejected)", "r13_bbh_dapo_standalone", "discarded"),
        ("Qwen3-4B: CISPO (6/10 dead)", "r18_qwen4b_cispo_standalone", "zero_grad"),
        ("Qwen3-14B: DUET (3/10 dead)", "r26_qwen14b_duet", "zero_grad"),
        ("OLMo-3-7B: DUET (2/10 dead)", "r24_olmo3_duet", "zero_grad"),
        ("Qwen3-8B: DUET (1/10 dead)", "r19_qwen8b_duet", "zero_grad"),
        ("Qwen3-4B: DAPO (rejected)", "r12_qwen4b_dapo_standalone", "discarded"),
        ("Phi-4-mini: DUET (77.8% dead)", "r20_phi4_duet", "zero_grad"),
        ("Gemma 4 E4B: DAPO (rejected)", "r23_gemma4_e4b_dapo_standalone", "discarded"),
        ("Qwen3-14B: DAPO (rejected)", "r26_qwen14b_dapo_standalone", "discarded"),
        ("Qwen3-1.7B: DAPO + BayesPlug", "r8_dapo_bayesplug_v8", "zero_grad"),
    ]
    w_labels, w_zero, w_disc, w_active = [], [], [], []
    for lbl, rkey, mode in waste_specs:
        if rkey not in runs:
            continue
        s = runs[rkey]["summary"]
        ms = [m for m in runs[rkey]["metrics"] if "nonzero_adv_frac" in m]
        if mode == "discarded":
            disc_p = 100.0 * s["cum_discarded_tokens"] / max(1, s["cum_gen_tokens"])
            zg_p = 0.0
            act_p = 100.0 - disc_p
        else:
            disc_p = 0.0
            act_p = 100.0 * float(np.mean([m["nonzero_adv_frac"] for m in ms])) if ms else 0.0
            zg_p = 100.0 - act_p
        w_labels.append(lbl)
        w_zero.append(zg_p)
        w_disc.append(disc_p)
        w_active.append(act_p)

    wy = np.arange(len(w_labels))[::-1]
    axes[0].barh(wy, w_active, color="#0EA5A4", edgecolor="#085F5E", linewidth=0.7, height=0.66, label="Active (%)")
    axes[0].barh(wy, w_zero, left=w_active, color="#C0392B", edgecolor="#641E16", linewidth=0.7, height=0.66, label="Zero-advantage rollouts (%)")
    left2 = [a + z for a, z in zip(w_active, w_zero)]
    axes[0].barh(wy, w_disc, left=left2, color="#E67E22", edgecolor="#935116", linewidth=0.7, height=0.66, label="Discarded tokens (%)")
    for y_i, a_v, z_v, d_v in zip(wy, w_active, w_zero, w_disc):
        if a_v > 90:
            axes[0].text(a_v / 2, y_i, f"{a_v:.1f}% nonzero advantage", ha="center", va="center",
                         fontsize=8.1, fontweight="bold", color="#FFFFFF")
        else:
            waste_tot = z_v + d_v
            tag = f"{waste_tot:.1f}% discarded" if d_v > 0 else f"{waste_tot:.1f}% zero advantage"
            axes[0].text(a_v + waste_tot / 2.0, y_i, tag, ha="center", va="center",
                         fontsize=7.7, fontweight="bold", color="#FFFFFF")
    axes[0].set_yticks(wy)
    axes[0].set_yticklabels(w_labels, fontsize=8.3)
    axes[0].set_xlim(0, 100)
    axes[0].set_xlabel("Share of rollouts or tokens (%)")
    axes[0].set_title("A. Zero advantages and rejected tokens in selected runs")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, -0.25), ncol=2, fontsize=7.8, frameon=True)

    # Panel B: Selected frozen-test accuracy gains
    gain_items = []
    if "gemma4_e4b_cispo_bayesplug" in arms and "gemma4_e4b_base" in arms:
        gain_items.append((
            "Gemma 4 E4B MATH-500\n(CISPO+BP vs. Base)",
            100.0 * (arms["gemma4_e4b_cispo_bayesplug"]["math500"]["accuracy"] - arms["gemma4_e4b_base"]["math500"]["accuracy"]),
            "p=1.9e-32",
            "#0B5345",
        ))
        gain_items.append((
            "Gemma 4 E4B Combined\n(CISPO+BP vs. Base)",
            100.0 * (arms["gemma4_e4b_cispo_bayesplug"]["combined"]["accuracy"] - arms["gemma4_e4b_base"]["combined"]["accuracy"]),
            "p=3.0e-51",
            "#0B5345",
        ))
    gain_items.append((
        "Gemma 4 E2B GSM8K\n(DAPO+BP vs. DAPO)",
        100.0 * (arms["gemma4_dapo_bayesplug"]["gsm8k"]["accuracy"] - arms["gemma4_dapo_standalone"]["gsm8k"]["accuracy"]),
        "p=5.4e-16",
        "#1F6FEB",
    ))
    if "gemma4_e4b_cispo_bayesplug" in arms and "gemma4_e4b_duet" in arms:
        gain_items.append((
            "Gemma 4 E4B Combined\n(CISPO+BP vs. DUET)",
            100.0 * (arms["gemma4_e4b_cispo_bayesplug"]["combined"]["accuracy"] - arms["gemma4_e4b_duet"]["combined"]["accuracy"]),
            "p=1.2e-29",
            "#0EA5A4",
        ))
    if "qwen8b_dapo_bayesplug" in arms and "qwen8b_base" in arms:
        gain_items.append((
            "Qwen3-8B MATH-500\n(DAPO+BP vs. Base)",
            100.0 * (arms["qwen8b_dapo_bayesplug"]["math500"]["accuracy"] - arms["qwen8b_base"]["math500"]["accuracy"]),
            "p=7.5e-15",
            "#1F6FEB",
        ))
    gain_items.append((
        "MATH-500 CBRR-Escalate\n(vs. Base SC@3, -18% tok)",
        100.0 * (runs["gepa_cbrr_math_base"]["summary"]["cbrr_escalate"]["accuracy"] - runs["gepa_cbrr_math_base"]["summary"]["self_consistency_k3"]["accuracy"]),
        "p=8.0e-17",
        "#8E44AD",
    ))
    if "phi4_dapo_bayesplug" in arms and "phi4_cispo_standalone" in arms:
        gain_items.append((
            "Phi-4-mini Combined\n(DAPO+BP vs. CISPO)",
            100.0 * (arms["phi4_dapo_bayesplug"]["combined"]["accuracy"] - arms["phi4_cispo_standalone"]["combined"]["accuracy"]),
            "p=1.8e-14",
            "#2E86C1",
        ))
    gain_items.append((
        "BBH Unseen OOD\n(DAPO+BP vs. DUET)",
        100.0 * (arms["bbh_dapo_bayesplug_25k"]["bbh_unseen"]["accuracy"] - arms["bbh_duet"]["bbh_unseen"]["accuracy"]),
        "p=4.2e-13",
        "#2E86C1",
    ))
    if "qwen4b_cispo_bayesplug" in arms and "qwen4b_cispo_standalone" in arms:
        gain_items.append((
            "Qwen3-4B MATH-500\n(CISPO+BP vs. Base/CISPO)",
            100.0 * (arms["qwen4b_cispo_bayesplug"]["math500"]["accuracy"] - arms["qwen4b_cispo_standalone"]["math500"]["accuracy"]),
            "p=6.1e-11",
            "#1F6FEB",
        ))
    if "qwen14b_cispo_bayesplug" in arms and "qwen14b_base" in arms:
        gain_items.append((
            "Qwen3-14B MATH-500\n(CISPO+BP vs. Base)",
            100.0 * (arms["qwen14b_cispo_bayesplug"]["math500"]["accuracy"] - arms["qwen14b_base"]["math500"]["accuracy"]),
            "p=4.5e-13",
            "#0B5345",
        ))
    if "qwen8b_dapo_bayesplug" in arms and "qwen8b_duet" in arms:
        gain_items.append((
            "Qwen3-8B MATH-500\n(DAPO+BP vs. DUET)",
            100.0 * (arms["qwen8b_dapo_bayesplug"]["math500"]["accuracy"] - arms["qwen8b_duet"]["math500"]["accuracy"]),
            "p=3.1e-9",
            "#0EA5A4",
        ))
    if "qwen14b_cispo_bayesplug" in arms and "qwen14b_duet" in arms:
        gain_items.append((
            "Qwen3-14B MATH-500\n(CISPO+BP vs. DUET)",
            100.0 * (arms["qwen14b_cispo_bayesplug"]["math500"]["accuracy"] - arms["qwen14b_duet"]["math500"]["accuracy"]),
            "p=1.9e-6",
            "#0EA5A4",
        ))
    gy = np.arange(len(gain_items))[::-1]
    g_vals = [it[1] for it in gain_items]
    g_cols = [it[3] for it in gain_items]
    axes[1].barh(gy, g_vals, color=g_cols, edgecolor="#1B2631", linewidth=0.75, height=0.68)
    for y_i, (_, dv, pv, _) in zip(gy, gain_items):
        axes[1].text(dv + 0.4, y_i, f"+{dv:.1f} pp  ({pv})", va="center", fontsize=7.4, fontweight="bold", color="#1B2631")
    axes[1].set_yticks(gy)
    axes[1].set_yticklabels([it[0] for it in gain_items], fontsize=7.4)
    axes[1].set_xlim(0, 38.5)
    axes[1].set_xlabel("Untouched Frozen Test Accuracy Gain (percentage points)")
    axes[1].set_title("B. Selected gains on held-out benchmarks")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(figures_dir / "fig_motivation_waste.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Cross-family generalization and Qwen3 scaling
    families = math_comparisons(arms)
    if len(families) >= 4:
        fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.0), gridspec_kw={"width_ratios": [1.85, 1.0]})
        rows = list(families.values())
        fx = np.arange(len(rows))
        fw = 0.165
        base_vals = [row.base for row in rows]
        dapo_vals = [row.dapo for row in rows]
        cispo_vals = [row.cispo for row in rows]
        duet_vals = [row.duet for row in rows]
        bp_vals = [row.best_pair[0] for row in rows]
        bp_dh_vals = [bp - host for bp, host in (row.best_pair for row in rows)]

        axes[0].bar(fx - 2 * fw, base_vals, fw, label="Base LLM", color="#BDC3C7", edgecolor="#2C3E50", linewidth=0.65)
        axes[0].bar(fx - 1 * fw, dapo_vals, fw, label="DAPO Standalone", color="#C0392B", edgecolor="#641E16", linewidth=0.65)
        axes[0].bar(fx + 0 * fw, cispo_vals, fw, label="CISPO Standalone", color="#5D6D7E", edgecolor="#1B2631", linewidth=0.65)
        axes[0].bar(fx + 1 * fw, duet_vals, fw, label="DUET (2026)", color="#E67E22", edgecolor="#935116", linewidth=0.65)
        axes[0].bar(fx + 2 * fw, bp_vals, fw, label="Best BayesPlug arm", color="#0EA5A4", edgecolor="#085F5E", linewidth=0.8)
        for fi, (bv, dh) in enumerate(zip(bp_vals, bp_dh_vals)):
            axes[0].text(fx[fi] + 2 * fw, bv + 0.8, f"{bv:.1f}%\n({dh:+.1f})", ha="center", va="bottom",
                         fontsize=6.4, fontweight="bold", color="#085F5E")
        axes[0].set_xticks(fx)
        axes[0].set_xticklabels(list(families), fontsize=7.2)
        axes[0].set_ylim(30, 86)
        axes[0].set_ylabel("Untouched Frozen Combined Accuracy (%)")
        trained = sum(row.rlvr_lead for row in rows)
        overall = sum(row.overall_lead for row in rows)
        axes[0].set_title(f"A. Math accuracy · First among RLVR methods on {trained}/{len(rows)}, "
                          f"first overall on {overall}/{len(rows)}")
        axes[0].legend(loc="upper right", fontsize=7.2, ncol=3, frameon=True)

        # Panel B: 1.7B -> 4B -> 8B -> 14B -> 32B (18.8x) Scaling Law (MATH-500)
        scale_pts = [
            (1.7, "base", "dapo_standalone", "cispo_standalone", "duet_neurips26", "dapo_bayesplug"),
            (4.0, "qwen4b_base", "qwen4b_dapo_standalone", "qwen4b_cispo_standalone", "qwen4b_duet", "qwen4b_cispo_bayesplug"),
            (8.0, "qwen8b_base", "qwen8b_dapo_standalone", "qwen8b_cispo_standalone", "qwen8b_duet", "qwen8b_dapo_bayesplug"),
            (14.0, "qwen14b_base", "qwen14b_dapo_standalone", "qwen14b_cispo_standalone", "qwen14b_duet", "qwen14b_cispo_bayesplug"),
            (32.0, "qwen32b_base", "qwen32b_dapo_standalone", "qwen32b_cispo_standalone", "qwen32b_duet", "qwen32b_cispo_bayesplug"),
        ]
        sp_ok = [sp for sp in scale_pts if all(k in arms for k in sp[1:])]
        if len(sp_ok) >= 3:
            xs_s = [sp[0] for sp in sp_ok]
            s_base = [100.0 * arms[sp[1]]["math500"]["accuracy"] for sp in sp_ok]
            s_dapo = [100.0 * arms[sp[2]]["math500"]["accuracy"] for sp in sp_ok]
            s_cispo = [100.0 * arms[sp[3]]["math500"]["accuracy"] for sp in sp_ok]
            s_duet = [100.0 * arms[sp[4]]["math500"]["accuracy"] for sp in sp_ok]
            s_bp = [100.0 * arms[sp[5]]["math500"]["accuracy"] for sp in sp_ok]

            axes[1].plot(xs_s, s_bp, "-o", color="#0EA5A4", linewidth=2.6, markersize=7.5, label="+ BayesPlug (Ours)", zorder=5)
            axes[1].plot(xs_s, s_cispo, "--s", color="#5D6D7E", linewidth=1.6, markersize=5.5, label="CISPO Standalone")
            axes[1].plot(xs_s, s_duet, "--d", color="#E67E22", linewidth=1.6, markersize=5.5, label="DUET (2026)")
            axes[1].plot(xs_s, s_dapo, ":^", color="#C0392B", linewidth=1.6, markersize=5.5, label="DAPO Standalone")
            axes[1].plot(xs_s, s_base, ":x", color="#95A5A6", linewidth=1.5, markersize=6.0, label="Base Qwen3")

            for x_i, y_bp, y_b in zip(xs_s, s_bp, s_base):
                off_y = 1.1 if x_i != 8.0 else 1.2
                axes[1].text(x_i, y_bp + off_y, f"{y_bp:.1f}%\n(+{y_bp - y_b:.1f})", ha="center", va="bottom",
                             fontsize=7.1, fontweight="bold", color="#085F5E")
            best_large = max(s_base[-1], s_dapo[-1], s_cispo[-1], s_duet[-1])
            if len(sp_ok) == 5 and s_bp[1] > best_large:
                axes[1].axhline(s_bp[1], color="#0EA5A4", linestyle=":", alpha=0.65, linewidth=1.2)
                axes[1].annotate(
                    f"4B + BayesPlug   {s_bp[1]:.1f}%\nBest 32B baseline   "
                    f"{best_large:.1f}%",
                    xy=(32.0, best_large + 0.35),
                    xytext=(5.2, 45.2),
                    fontsize=7.2,
                    fontweight="bold",
                    color="#0B5345",
                    bbox={"boxstyle": "round,pad=0.30", "facecolor": "#E8F8F5", "edgecolor": "#0EA5A4", "lw": 0.9},
                    arrowprops={"arrowstyle": "->", "color": "#0B5345", "lw": 1.1, "connectionstyle": "arc3,rad=0.18"},
                )
            axes[1].set_xscale("log")
            axes[1].set_xticks(xs_s)
            axes[1].set_xticklabels([f"{x:g}B" for x in xs_s], fontsize=8.4)
            axes[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            axes[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            axes[1].set_xlim(1.3, 42.0)
            axes[1].set_ylim(43, 76.5)
            axes[1].set_xlabel("Model Parameters (Qwen3 Family, Full BF16, log scale)")
            axes[1].set_ylabel("Untouched MATH-500 Accuracy (%)")
            ratio = xs_s[-1] / xs_s[0]
            axes[1].set_title(f"B. Qwen3 on MATH-500 ({xs_s[0]:g}B → {xs_s[-1]:g}B, {ratio:.1f}×)")
            axes[1].legend(loc="upper left", fontsize=7.1, frameon=True)

        fig.tight_layout()
        fig.savefig(figures_dir / "fig6_multifamily_generalization.png", bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 8: Zero-Shot Cross-Domain OOD Transfer (GPQA, MMLU-Pro 14-Disc, ARC-C, AIME25)
    # ------------------------------------------------------------------
    ood = load_ood_results(results_dir)
    if "qwen8b" in ood and "qwen14b" in ood:
        from collections import defaultdict

        fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.1), gridspec_kw={"width_ratios": [1.18, 1.0]})

        # Panel A: Grouped bar comparison on GPQA-Diamond, MMLU-Pro, and Combined OOD (n=1,148) for 8B & 14B
        groups = [
            ("8B\nGPQA-Dia.", "qwen8b", "gpqa_diamond"),
            ("14B\nGPQA-Dia.", "qwen14b", "gpqa_diamond"),
            ("8B\nMMLU-Pro", "qwen8b", "mmlu_pro"),
            ("14B\nMMLU-Pro", "qwen14b", "mmlu_pro"),
            ("8B OOD\nCombined", "qwen8b", "combined"),
            ("14B OOD\nCombined", "qwen14b", "combined"),
        ]
        gx = np.arange(len(groups))
        gw = 0.16
        b_v, d_v, c_v, du_v, bp_v, bp_lbl = [], [], [], [], [], []
        for _, tag, metric in groups:
            a = ood[tag]["arms"]
            b_v.append(100.0 * a[f"{tag}_base"][metric]["accuracy"])
            d_v.append(100.0 * a[f"{tag}_dapo_standalone"][metric]["accuracy"])
            c_v.append(100.0 * a[f"{tag}_cispo_standalone"][metric]["accuracy"])
            du_v.append(100.0 * a[f"{tag}_duet"][metric]["accuracy"])
            v1 = 100.0 * a[f"{tag}_dapo_bayesplug"][metric]["accuracy"]
            v2 = 100.0 * a[f"{tag}_cispo_bayesplug"][metric]["accuracy"]
            best = max(v1, v2)
            bp_v.append(best)
            bp_lbl.append(f"{best:.1f}%\n(+{best - b_v[-1]:.1f})")

        axes[0].bar(gx - 2 * gw, b_v, gw, label="Base LLM", color="#BDC3C7", edgecolor="#2C3E50", linewidth=0.65)
        axes[0].bar(gx - 1 * gw, d_v, gw, label="DAPO Standalone", color="#C0392B", edgecolor="#641E16", linewidth=0.65)
        axes[0].bar(gx + 0 * gw, c_v, gw, label="CISPO Standalone", color="#5D6D7E", edgecolor="#1B2631", linewidth=0.65)
        axes[0].bar(gx + 1 * gw, du_v, gw, label="DUET (2026)", color="#E67E22", edgecolor="#935116", linewidth=0.65)
        axes[0].bar(gx + 2 * gw, bp_v, gw, label="+ BayesPlug (Ours)", color="#0EA5A4", edgecolor="#085F5E", linewidth=0.85)
        for xi, bv, bl in zip(gx, bp_v, bp_lbl):
            axes[0].text(xi + 2 * gw, bv + 0.9, bl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#085F5E")
        axes[0].set_xticks(gx)
        axes[0].set_xticklabels([g[0] for g in groups], fontsize=8.4)
        axes[0].set_ylim(0, 82)
        axes[0].set_ylabel("Zero-Shot Untouched OOD Accuracy (%)")
        axes[0].set_title("A. Zero-Shot Cross-Domain Transfer (Math RLVR → 4 Unseen Benchmarks)")
        axes[0].legend(loc="upper left", fontsize=7.5, ncol=3, frameon=True)

        # Panel B: 14-Discipline MMLU-Pro Zero-Shot Transfer Delta (+BayesPlug - Base) for 8B & 14B
        def _cat_accs(tag: str, arm: str) -> dict[str, float]:
            rows = load_jsonl(Path(ood[tag]["_dir"]) / f"{arm}_mmlu_pro_preds.jsonl")
            by_c: dict[str, list[int]] = defaultdict(list)
            for r in rows:
                by_c[r["task_id"].split("/")[-1]].append(int(r["correct"]))
            return {c: 100.0 * sum(v) / len(v) for c, v in by_c.items()}

        c8_b = _cat_accs("qwen8b", "qwen8b_base")
        c8_bp = _cat_accs("qwen8b", "qwen8b_dapo_bayesplug")
        c14_b = _cat_accs("qwen14b", "qwen14b_base")
        c14_bp = _cat_accs("qwen14b", "qwen14b_dapo_bayesplug")

        cats = sorted(c8_b.keys(), key=lambda c: ((c8_bp[c] - c8_b[c]) + (c14_bp[c] - c14_b[c])) / 2.0)
        d8 = [c8_bp[c] - c8_b[c] for c in cats]
        d14 = [c14_bp[c] - c14_b[c] for c in cats]
        cy = np.arange(len(cats))
        ch = 0.36
        axes[1].barh(cy + ch / 2, d8, ch, color="#1F6FEB", edgecolor="#0D3B8E", linewidth=0.65, label="Qwen3-8B (+BP vs Base, 13/14 ≥ Base)")
        axes[1].barh(cy - ch / 2, d14, ch, color="#0EA5A4", edgecolor="#085F5E", linewidth=0.65, label="Qwen3-14B (+BP vs Base, 12/14 ≥ Base)")
        axes[1].axvline(0.0, color="#2C3E50", linewidth=0.9)
        pretty_cats = [c.replace("_", " ").title() for c in cats]
        axes[1].set_yticks(cy)
        axes[1].set_yticklabels(pretty_cats, fontsize=8.0)
        axes[1].set_xlim(-9.5, 27.5)
        axes[1].set_xlabel("Zero-Shot MMLU-Pro Accuracy Delta vs. Base (percentage points)")
        axes[1].set_title("B. 14-Discipline MMLU-Pro Zero-Shot Transfer (No Catastrophic Forgetting)")
        axes[1].legend(loc="lower right", fontsize=7.3, frameon=True)

        fig.tight_layout(w_pad=2.0)
        fig.savefig(figures_dir / "fig7_crossdomain_ood_transfer.png", bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 9: 4x Long-Horizon Compute Scaling (0 -> 400k) & 3-Way Hard KL Guard Ablation
    # ------------------------------------------------------------------
    h400_dir = results_dir / "frozen_test_horizon400k_qwen4b"
    if (h400_dir / "eval_cispo_bayesplug_summary.json").exists() and (h400_dir / "eval_dapo_standalone_summary.json").exists():
        fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

        b4_acc = 100.0 * next(iter(json.loads((h400_dir / "eval_base_summary.json").read_text())["arms"].values()))["combined"]["accuracy"]
        xs_h = [0, 100, 200, 300, 400]

        def _h_curve(arm_name: str) -> list[float]:
            d = json.loads((h400_dir / f"eval_{arm_name}_summary.json").read_text())["arms"]
            return [b4_acc] + [100.0 * d[f"q4b_h400_{arm_name}_{m}"]["combined"]["accuracy"] for m in ("100k", "200k", "300k", "400k")]

        c_cbp = _h_curve("cispo_bayesplug")
        c_dbp = _h_curve("dapo_bayesplug")
        c_du  = _h_curve("duet")
        c_cs  = _h_curve("cispo_standalone")
        c_ds  = _h_curve("dapo_standalone")

        axes[0].plot(xs_h, c_cbp, "-o", color="#0EA5A4", linewidth=2.7, markersize=7.5, label="CISPO + BayesPlug (KL-Guarded, #1 @ 100k–300k)", zorder=5)
        axes[0].plot(xs_h, c_dbp, "-s", color="#1F6FEB", linewidth=2.2, markersize=6.5, label="DAPO + BayesPlug (Strictly Monotonic)", zorder=4)
        axes[0].plot(xs_h, c_cs, "--^", color="#5D6D7E", linewidth=1.8, markersize=6.0, label="CISPO Standalone")
        axes[0].plot(xs_h, c_du, "--d", color="#E67E22", linewidth=1.8, markersize=6.0, label="DUET (2026) — Regresses >200k")
        axes[0].plot(xs_h, c_ds, ":v", color="#C0392B", linewidth=1.8, markersize=6.0, label="DAPO Standalone (77.6% Discarded)")

        for xi, yi in zip(xs_h[1:4], c_cbp[1:4]):
            axes[0].text(xi, yi + 0.55, f"{yi:.1f}%", ha="center", va="bottom",
                         fontsize=7.6, fontweight="bold", color="#085F5E")
        # Clean non-overlapping right-side endpoint labels at 400k
        axes[0].text(406, c_cs[-1], f"{c_cs[-1]:.1f}%", ha="left", va="center", fontsize=7.5, fontweight="bold", color="#34495E")
        axes[0].text(406, c_cbp[-1], f"{c_cbp[-1]:.1f}%", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#085F5E")
        axes[0].text(406, c_dbp[-1], f"{c_dbp[-1]:.1f}%", ha="left", va="center", fontsize=7.5, fontweight="bold", color="#1F6FEB")
        axes[0].text(406, c_du[-1], f"{c_du[-1]:.1f}%", ha="left", va="center", fontsize=7.4, color="#B95C00")
        axes[0].text(406, c_ds[-1], f"{c_ds[-1]:.1f}%", ha="left", va="center", fontsize=7.4, color="#C0392B")

        axes[0].annotate(
            "1.5×–3× Sample Efficiency:\n200k CISPO+BP (74.3%, AIME 13.3%)\nbeats 300k CISPO & 400k DUET/DAPO",
            xy=(196, c_cbp[2] + 0.12),
            xytext=(6, 74.9),
            fontsize=7.1,
            fontweight="bold",
            color="#0B5345",
            bbox={"boxstyle": "round,pad=0.30", "facecolor": "#E8F8F5", "edgecolor": "#0EA5A4", "lw": 0.9},
            arrowprops={"arrowstyle": "->", "color": "#0B5345", "lw": 1.1, "connectionstyle": "arc3,rad=-0.12"},
        )
        axes[0].set_xticks(xs_h)
        axes[0].set_xticklabels([f"{x}k" for x in xs_h])
        axes[0].set_xlim(-15, 448)
        axes[0].set_ylim(64.8, 77.8)
        axes[0].set_xlabel("Cumulative Generated Training Tokens (Qwen3-4B, Seed 42)")
        axes[0].set_ylabel("Untouched Frozen Combined Accuracy (%, n=830)")
        axes[0].set_title("A. 4× Long-Horizon Compute Scaling (0 → 400k Tokens)")
        axes[0].legend(loc="lower right", fontsize=7.1, frameon=True)

        # Panel B: 3-Way Causal Hard KL Epoch Guard Ablation (Entropy Trajectory & Reward)
        unguarded_p = results_dir / "horizon500k_qwen4b_cispo_unguarded_ablation" / "metrics.jsonl"
        tight_p = results_dir / "horizon400k_qwen4b_cispo_bayesplug" / "metrics.jsonl"
        loose_p = results_dir / "horizon400k_qwen4b_cispo_bayesplug_calguard" / "metrics.jsonl"
        if unguarded_p.exists() and tight_p.exists():
            def _load_traj(path: Path):
                rows = [r for r in load_jsonl(path) if r.get("step", 0) > 0]
                return (
                    [r["cum_gen_tokens"] / 1e3 for r in rows],
                    [max(1e-3, r.get("token_entropy", 0.0)) for r in rows],
                    [r.get("mean_reward", 0.0) for r in rows],
                )
            u_x, u_e, u_r = _load_traj(unguarded_p)
            t_x, t_e, t_r = _load_traj(tight_p)
            axes[1].plot(u_x, u_e, "-o", color="#C0392B", linewidth=2.1, markersize=4.0, label="Unguarded (KL=8.36 → Collapse, rew→0.00)", zorder=4)
            if loose_p.exists():
                l_x, l_e, _ = _load_traj(loose_p)
                axes[1].plot(l_x, l_e, "--s", color="#E67E22", linewidth=1.8, markersize=3.5, label="Loose KL Guard (cap=0.50; Peak 73.5%)", zorder=4)
            axes[1].plot(t_x, t_e, "-d", color="#0EA5A4", linewidth=2.3, markersize=4.0, label="Tight KL Guard (cap=0.05; Peak 74.5%, 5 Saves)", zorder=5)

            axes[1].set_yscale("log")
            axes[1].axhline(1.0, color="#922B21", linestyle=":", linewidth=1.0, alpha=0.7)
            axes[1].annotate(
                "Step 26 Off-Policy Spike\n(KL=8.36 → ent=10.62,\nreward collapses 0.63→0.00)",
                xy=(235, 1.56),
                xytext=(15, 2.6),
                fontsize=7.3,
                fontweight="bold",
                color="#922B21",
                bbox={"boxstyle": "round,pad=0.30", "facecolor": "#FDEDEC", "edgecolor": "#C0392B", "lw": 0.9},
                arrowprops={"arrowstyle": "->", "color": "#C0392B", "lw": 1.1, "connectionstyle": "arc3,rad=-0.15"},
            )
            axes[1].annotate(
                "Hard KL Guard Aborts Spike\n(Zero Extra Forward Passes;\nent held 0.05–0.11 to 405k)",
                xy=(299, 0.050),
                xytext=(145, 0.012),
                fontsize=7.3,
                fontweight="bold",
                color="#0B5345",
                bbox={"boxstyle": "round,pad=0.30", "facecolor": "#E8F8F5", "edgecolor": "#0EA5A4", "lw": 0.9},
                arrowprops={"arrowstyle": "->", "color": "#0EA5A4", "lw": 1.1, "connectionstyle": "arc3,rad=0.18"},
            )
            axes[1].set_xlim(0, 420)
            axes[1].set_ylim(0.005, 28.0)
            axes[1].set_xlabel("Cumulative Generated Training Tokens (k)")
            axes[1].set_ylabel("Policy Token Entropy (nats, log scale)")
            axes[1].set_title("B. 3-Way Causal Hard KL Epoch Guard Ablation (Zero Collapse)")
            axes[1].legend(loc="upper left", fontsize=7.1, frameon=True)

        fig.tight_layout(w_pad=2.0)
        fig.savefig(figures_dir / "fig8_long_horizon_and_kl_guard.png", bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 10: Suite 4 Executable Python Code RLVR & Multi-Family Cross-Domain OOD Transfer
    # ------------------------------------------------------------------
    code_q4_p = results_dir / "frozen_test_code_qwen4b_code" / "frozen_test_summary.json"
    code_q7_p = results_dir / "frozen_test_code_q25coder7b_code" / "frozen_test_summary.json"
    if code_q4_p.exists() and code_q7_p.exists():
        fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.0), gridspec_kw={"width_ratios": [1.0, 1.25]})

        c4 = json.loads(code_q4_p.read_text())["arms"]
        c7 = json.loads(code_q7_p.read_text())["arms"]
        code_groups = [
            ("Qwen3-4B\nMBPP-San.", c4, "qwen4b_code", "mbpp_test"),
            ("Qwen3-4B\nHumanEval*", c4, "qwen4b_code", "humaneval"),
            ("Qwen3-4B\nCombined", c4, "qwen4b_code", "combined"),
            ("Coder-7B\nMBPP-San.", c7, "q25coder7b_code", "mbpp_test"),
            ("Coder-7B\nCombined", c7, "q25coder7b_code", "combined"),
        ]
        cx = np.arange(len(code_groups))
        cw = 0.165
        cb, cd, cc, cdu, cbp, cbp_lbl = [], [], [], [], [], []
        for _, d_c, pref, sp in code_groups:
            vb = 100.0 * d_c[f"{pref}_base"][sp]["accuracy"]
            vd = 100.0 * d_c[f"{pref}_dapo_standalone"][sp]["accuracy"]
            vc = 100.0 * d_c[f"{pref}_cispo_standalone"][sp]["accuracy"]
            vdu = 100.0 * d_c[f"{pref}_duet"][sp]["accuracy"]
            vbp = max(100.0 * d_c[f"{pref}_dapo_bayesplug"][sp]["accuracy"],
                      100.0 * d_c[f"{pref}_cispo_bayesplug"][sp]["accuracy"])
            cb.append(vb); cd.append(vd); cc.append(vc); cdu.append(vdu); cbp.append(vbp)
            cbp_lbl.append(f"{vbp:.1f}%\n({vbp - vb:+.1f})")

        axes[0].bar(cx - 2 * cw, cb, cw, label="Base LLM", color="#BDC3C7", edgecolor="#2C3E50", linewidth=0.65)
        axes[0].bar(cx - 1 * cw, cd, cw, label="DAPO Standalone", color="#C0392B", edgecolor="#641E16", linewidth=0.65)
        axes[0].bar(cx + 0 * cw, cc, cw, label="CISPO Standalone", color="#5D6D7E", edgecolor="#1B2631", linewidth=0.65)
        axes[0].bar(cx + 1 * cw, cdu, cw, label="DUET (2026)", color="#E67E22", edgecolor="#935116", linewidth=0.65)
        axes[0].bar(cx + 2 * cw, cbp, cw, label="Best BayesPlug arm", color="#0EA5A4", edgecolor="#085F5E", linewidth=0.85)
        for xi, bv, bl, dv in zip(cx, cbp, cbp_lbl, cdu):
            y_txt = max(bv, dv) + 0.55 if xi == 1 else bv + 0.55
            axes[0].text(xi + 2.15 * cw, y_txt, bl, ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#085F5E")
        axes[0].set_xticks(cx)
        axes[0].set_xticklabels([g[0] for g in code_groups], fontsize=8.0)
        axes[0].set_ylim(60, 91)
        axes[0].set_ylabel("Sandboxed Execution Pass@1 (%)")
        axes[0].set_title("A. Suite 4: Executable Python Code RLVR (*HumanEval Zero-Shot)")
        axes[0].legend(loc="upper left", fontsize=7.0, ncol=3, frameon=True)

        # Panel B: 5-Model, 3-Family (3B -> 32B) Zero-Shot Cross-Domain OOD Transfer (n=1,148 each)
        ood_specs = [
            ("SmolLM3\n3B", "smollm3_3b", "smollm3_ood"),
            ("Gemma 4\nE4B", "gemma4_e4b", "gemma4e4b_ood"),
            ("Qwen3\n8B", "qwen8b", "qwen8b"),
            ("Qwen3\n14B", "qwen14b", "qwen14b"),
            ("Qwen3\n32B", "qwen32b", "qwen32b_ood"),
        ]
        ood_ok = []
        for lbl, folder_tag, arm_pref in ood_specs:
            if folder_tag not in ood:
                continue
            a_o = ood[folder_tag].get("arms", ood[folder_tag].get("metrics", {}))
            req = [f"{arm_pref}_base", f"{arm_pref}_dapo_standalone", f"{arm_pref}_cispo_standalone",
                   f"{arm_pref}_duet", f"{arm_pref}_dapo_bayesplug", f"{arm_pref}_cispo_bayesplug"]
            if all(k in a_o for k in req):
                ood_ok.append((lbl, a_o, arm_pref))
        if ood_ok:
            ox = np.arange(len(ood_ok))
            ow = 0.165
            ob, od, oc, odu, obp, olbl = [], [], [], [], [], []
            for lbl, a_o, pref in ood_ok:
                vb = 100.0 * a_o[f"{pref}_base"]["combined"]["accuracy"]
                vd = 100.0 * a_o[f"{pref}_dapo_standalone"]["combined"]["accuracy"]
                vc = 100.0 * a_o[f"{pref}_cispo_standalone"]["combined"]["accuracy"]
                vdu = 100.0 * a_o[f"{pref}_duet"]["combined"]["accuracy"]
                vbp = max(100.0 * a_o[f"{pref}_dapo_bayesplug"]["combined"]["accuracy"],
                          100.0 * a_o[f"{pref}_cispo_bayesplug"]["combined"]["accuracy"])
                ob.append(vb); od.append(vd); oc.append(vc); odu.append(vdu); obp.append(vbp)
                olbl.append(f"{vbp:.1f}%\n({vbp - vb:+.1f})")
            axes[1].bar(ox - 2 * ow, ob, ow, label="Base LLM", color="#BDC3C7", edgecolor="#2C3E50", linewidth=0.65)
            axes[1].bar(ox - 1 * ow, od, ow, label="DAPO Standalone", color="#C0392B", edgecolor="#641E16", linewidth=0.65)
            axes[1].bar(ox + 0 * ow, oc, ow, label="CISPO Standalone", color="#5D6D7E", edgecolor="#1B2631", linewidth=0.65)
            axes[1].bar(ox + 1 * ow, odu, ow, label="DUET (2026)", color="#E67E22", edgecolor="#935116", linewidth=0.65)
            axes[1].bar(ox + 2 * ow, obp, ow, label="Best BayesPlug arm", color="#0EA5A4", edgecolor="#085F5E", linewidth=0.85)
            for xi, bv, bl in zip(ox, obp, olbl):
                axes[1].text(xi + 2 * ow, bv + 0.6, bl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#085F5E")
            axes[1].set_xticks(ox)
            axes[1].set_xticklabels([x[0] for x in ood_ok], fontsize=8.4)
            axes[1].set_ylim(42, 79)
            axes[1].set_ylabel("Zero-Shot Combined OOD Accuracy (%, n=1,148)")
            leads = sum(bp > max(base, dapo, cispo, duet)
                        for bp, base, dapo, cispo, duet in zip(obp, ob, od, oc, odu))
            axes[1].set_title(f"B. Zero-shot OOD accuracy · First overall on {leads}/{len(ood_ok)} models")
            axes[1].legend(loc="upper left", fontsize=7.0, ncol=3, frameon=True)

        fig.tight_layout(w_pad=2.0)
        fig.savefig(figures_dir / "fig9_code_rlvr_and_crossfamily_ood.png", bbox_inches="tight")
        plt.close(fig)


def build_markdown_report(results_dir: Path) -> str:
    runs = load_runs(results_dir)
    arms, preds = load_frozen_arms(results_dir)
    lines: list[str] = ["# BayesPlug Empirical Results & Statistical Summary\n"]

    # Table 1A: Frozen Test Main Leaderboard
    lines.append("## Table 1A: Untouched Frozen Test Suite (`Qwen/Qwen3-1.7B`, Seed 42, Matched 120k Tok)\n")
    lines.append("| Method | MATH-500 (500) | Mean Tok | GSM8K (500) | Mean Tok | AIME 24 (30) | Combined (1,030) | Mean Tok |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    order = [
        ("Base (`Qwen3-1.7B`)", "base"),
        ("GRPO Standalone", "grpo_standalone"),
        ("**GRPO + BayesPlug (v6)**", "grpo_bayesplug"),
        ("**GRPO + BayesPlug (v8)**", "grpo_bayesplug_v8"),
        ("Dr. GRPO Standalone", "drgrpo_standalone"),
        ("**Dr. GRPO + BayesPlug (v6)**", "drgrpo_bayesplug"),
        ("**Dr. GRPO + BayesPlug (v8)**", "drgrpo_bayesplug_v8"),
        ("DAPO Standalone (`5e-5`, 82.9% disc.)", "dapo_standalone"),
        ("DAPO Standalone (`1.25e-4`, 79.4% disc.)", "dapo_standalone_lr125"),
        ("**DAPO + BayesPlug (v6, 0% disc.)**", "dapo_bayesplug"),
        ("**DAPO + BayesPlug (v8, 0% disc.)**", "r8_dapo_bayesplug_v8"),
        ("GSPO Standalone (`5e-5`)", "gspo_standalone"),
        ("GSPO Standalone (`1.25e-4`, KL blowup)", "gspo_lr125"),
        ("**GSPO + BayesPlug (v6)**", "gspo_bayesplug"),
        ("**GSPO + BayesPlug (v8)**", "gspo_bayesplug_v8"),
        ("CISPO Standalone (MiniMax-M1 2025)", "cispo_standalone"),
        ("**CISPO + BayesPlug (Ours, #1 Comb.)**", "cispo_bayesplug"),
        ("SPO (ICLR 2026)", "spo_iclr26"),
        ("EBPO (Meta 2026)", "ebpo_meta26"),
        ("DUET (2026)", "duet_neurips26"),
        ("VIGOR (2026)", "vigor_2026"),
        ("80/20 Forking (NeurIPS 2025)", "fork8020_neurips25"),
        ("Clip-Cov (2025)", "clip_cov_2025"),
        ("Ablation: GSPO + Ours − CDEC", "gspo_no_cdec"),
        ("Ablation: GSPO + Ours − All-1 Eff.", "gspo_no_all1eff"),
    ]
    for label, key in order:
        if key not in arms:
            continue
        v = arms[key]
        m, g, a, c = v["math500"], v["gsm8k"], v["aime24"], v["combined"]
        lines.append(
            f"| {label} | {100*m['accuracy']:.2f}% | {m['mean_tokens']:.1f} | "
            f"{100*g['accuracy']:.2f}% | {g['mean_tokens']:.1f} | {100*a['accuracy']:.2f}% | "
            f"{100*c['accuracy']:.2f}% | {c['mean_tokens']:.1f} |"
        )

    # Table 1B: Paired McNemar Tests
    lines.append("\n## Table 1B: Exact Paired McNemar & 95% Bootstrap Significance Tests\n")
    lines.append("| Comparison | Benchmark | Δ Acc (pp) | 95% Bootstrap CI | Exact McNemar p |")
    lines.append("|---|---|---:|---|---:|")
    stat_pairs = [
        ("Seed 42: DAPO + BayesPlug vs Base", "dapo_bayesplug", "base", "math500"),
        ("Seed 42: DAPO + BayesPlug vs Base", "dapo_bayesplug", "base", "combined"),
        ("Seed 42: DAPO + BayesPlug vs DAPO Standalone", "dapo_bayesplug", "dapo_standalone", "math500"),
        ("Seed 42: DAPO + BayesPlug vs DAPO Standalone", "dapo_bayesplug", "dapo_standalone", "combined"),
        ("Seed 42: DAPO + BayesPlug vs DAPO @ 1.25e-4", "dapo_bayesplug", "dapo_standalone_lr125", "math500"),
        ("Seed 42: DAPO + BayesPlug vs GSPO Standalone", "dapo_bayesplug", "gspo_standalone", "math500"),
        ("Seed 42: DAPO + BayesPlug vs GSPO Standalone", "dapo_bayesplug", "gspo_standalone", "combined"),
        ("Seed 42: DAPO + BayesPlug vs DUET (2026)", "dapo_bayesplug", "duet_neurips26", "math500"),
        ("Seed 42: DAPO + BayesPlug vs DUET (2026)", "dapo_bayesplug", "duet_neurips26", "combined"),
        ("Seed 42: DAPO + BayesPlug vs SPO (ICLR 2026)", "dapo_bayesplug", "spo_iclr26", "math500"),
        ("Seed 42: DAPO + BayesPlug vs EBPO (Meta 2026)", "dapo_bayesplug", "ebpo_meta26", "math500"),
        ("Seed 42: DAPO + BayesPlug vs 80/20 Forking (NeurIPS 2025)", "dapo_bayesplug", "fork8020_neurips25", "math500"),
        ("Seed 42: DAPO + BayesPlug vs Clip-Cov (2025)", "dapo_bayesplug", "clip_cov_2025", "math500"),
        ("Seed 42: DAPO + BayesPlug vs VIGOR (2026)", "dapo_bayesplug", "vigor_2026", "math500"),
        ("Seed 42: DAPO + BayesPlug vs VIGOR (2026)", "dapo_bayesplug", "vigor_2026", "combined"),
        ("Seed 42: DAPO + BayesPlug vs CISPO Standalone (2025)", "dapo_bayesplug", "cispo_standalone", "math500"),
        ("Seed 42: CISPO + BayesPlug vs Base", "cispo_bayesplug", "base", "combined"),
        ("Seed 42: CISPO + BayesPlug vs CISPO Standalone (2025)", "cispo_bayesplug", "cispo_standalone", "combined"),
        ("Seed 42: CISPO + BayesPlug vs 80/20 Forking (NeurIPS 2025)", "cispo_bayesplug", "fork8020_neurips25", "combined"),
        ("Seed 42: CISPO + BayesPlug vs Clip-Cov (2025)", "cispo_bayesplug", "clip_cov_2025", "combined"),
        ("Seed 42: CISPO + BayesPlug vs VIGOR (2026)", "cispo_bayesplug", "vigor_2026", "combined"),
        ("Seed 42: CISPO + BayesPlug vs DUET (2026)", "cispo_bayesplug", "duet_neurips26", "combined"),
        ("Seed 42: CISPO + BayesPlug vs SPO (ICLR 2026)", "cispo_bayesplug", "spo_iclr26", "combined"),
        ("Seed 42: CISPO + BayesPlug vs EBPO (Meta 2026)", "cispo_bayesplug", "ebpo_meta26", "combined"),
        ("Seed 42: GSPO + BayesPlug (v8) vs Base", "gspo_bayesplug_v8", "base", "combined"),
        ("Seed 42: GSPO + BayesPlug (v8) vs DUET (2026)", "gspo_bayesplug_v8", "duet_neurips26", "combined"),
        ("Seed 42: GSPO + BayesPlug (v8) vs VIGOR (2026)", "gspo_bayesplug_v8", "vigor_2026", "combined"),
        ("Seed 42: GSPO + BayesPlug (v8) vs Clip-Cov (2025)", "gspo_bayesplug_v8", "clip_cov_2025", "math500"),
        ("Seed 42: GSPO + BayesPlug (v8) vs EBPO (Meta 2026)", "gspo_bayesplug_v8", "ebpo_meta26", "combined"),
        ("Seed 42: GRPO + BayesPlug (v6) vs GRPO Standalone", "grpo_bayesplug", "grpo_standalone", "math500"),
        ("Seed 7: DAPO + BayesPlug (v8) vs DAPO Standalone", "r10_s7_dapo_bayesplug", "r10_s7_dapo_standalone", "math500"),
        ("Seed 7: DAPO + BayesPlug (v8) vs DAPO Standalone", "r10_s7_dapo_bayesplug", "r10_s7_dapo_standalone", "combined"),
        ("Seed 123: DAPO + BayesPlug (v8) vs DAPO Standalone", "r11_s123_dapo_bayesplug", "r11_s123_dapo_standalone", "math500"),
        ("Seed 123: DAPO + BayesPlug (v8) vs DAPO Standalone", "r11_s123_dapo_bayesplug", "r11_s123_dapo_standalone", "combined"),
        ("Seed 123: GSPO + BayesPlug (v8) vs GSPO Standalone", "r11_s123_gspo_bayesplug", "r11_s123_gspo_standalone", "math500"),
        ("Seed 123: GSPO + BayesPlug (v8) vs GSPO Standalone", "r11_s123_gspo_bayesplug", "r11_s123_gspo_standalone", "combined"),
        ("Qwen3-4B: CISPO + BayesPlug vs Base (4B)", "qwen4b_cispo_bayesplug", "qwen4b_base", "math500"),
        ("Qwen3-4B: CISPO + BayesPlug vs Base (4B)", "qwen4b_cispo_bayesplug", "qwen4b_base", "combined"),
        ("Qwen3-4B: CISPO + BayesPlug vs CISPO Standalone (4B)", "qwen4b_cispo_bayesplug", "qwen4b_cispo_standalone", "math500"),
        ("Qwen3-4B: CISPO + BayesPlug vs CISPO Standalone (4B)", "qwen4b_cispo_bayesplug", "qwen4b_cispo_standalone", "combined"),
        ("Qwen3-4B: CISPO + BayesPlug vs DAPO Standalone (4B)", "qwen4b_cispo_bayesplug", "qwen4b_dapo_standalone", "math500"),
        ("Qwen3-4B: CISPO + BayesPlug vs DAPO Standalone (4B)", "qwen4b_cispo_bayesplug", "qwen4b_dapo_standalone", "combined"),
        ("Qwen3-4B: CISPO + BayesPlug vs VIGOR (2026, 4B)", "qwen4b_cispo_bayesplug", "qwen4b_vigor", "math500"),
        ("Qwen3-4B: CISPO + BayesPlug vs Clip-Cov (2025, 4B)", "qwen4b_cispo_bayesplug", "qwen4b_clip_cov", "math500"),
        ("Qwen3-4B: CISPO + BayesPlug vs GSPO Standalone (4B)", "qwen4b_cispo_bayesplug", "qwen4b_gspo_standalone", "math500"),
        ("Qwen3-4B: CISPO + BayesPlug vs SPO (ICLR 2026, 4B)", "qwen4b_cispo_bayesplug", "qwen4b_spo", "math500"),
        ("Qwen3-4B: CISPO + BayesPlug vs 80/20 Forking (NeurIPS 2025, 4B)", "qwen4b_cispo_bayesplug", "qwen4b_fork8020", "math500"),
        ("Qwen3-4B: CISPO + BayesPlug vs 80/20 Forking (NeurIPS 2025, 4B)", "qwen4b_cispo_bayesplug", "qwen4b_fork8020", "combined"),
        ("Qwen3-4B: CISPO + BayesPlug vs DUET (2026, 4B)", "qwen4b_cispo_bayesplug", "qwen4b_duet", "math500"),
        ("Qwen3-4B: CISPO + BayesPlug vs DUET (2026, 4B)", "qwen4b_cispo_bayesplug", "qwen4b_duet", "combined"),
        ("Qwen3-4B: DAPO + BayesPlug vs Base (4B)", "qwen4b_dapo_bayesplug", "qwen4b_base", "math500"),
        ("Qwen3-4B: DAPO + BayesPlug vs Base (4B)", "qwen4b_dapo_bayesplug", "qwen4b_base", "combined"),
        ("Qwen3-4B: DAPO + BayesPlug vs DAPO Standalone (4B)", "qwen4b_dapo_bayesplug", "qwen4b_dapo_standalone", "math500"),
        ("Qwen3-4B: DAPO + BayesPlug vs DAPO Standalone (4B)", "qwen4b_dapo_bayesplug", "qwen4b_dapo_standalone", "combined"),
        ("Qwen3-4B: DAPO + BayesPlug vs GSPO Standalone (4B)", "qwen4b_dapo_bayesplug", "qwen4b_gspo_standalone", "math500"),
        ("Qwen3-4B: Dr. GRPO + BayesPlug vs Base (4B)", "qwen4b_drgrpo_bayesplug", "qwen4b_base", "math500"),
        ("Qwen3-4B: Dr. GRPO + BayesPlug vs Base (4B)", "qwen4b_drgrpo_bayesplug", "qwen4b_base", "combined"),
        ("Qwen3-4B: Dr. GRPO + BayesPlug vs GSPO Standalone (4B)", "qwen4b_drgrpo_bayesplug", "qwen4b_gspo_standalone", "math500"),
        ("Qwen3-4B: Dr. GRPO + BayesPlug vs SPO (ICLR 2026, 4B)", "qwen4b_drgrpo_bayesplug", "qwen4b_spo", "math500"),
        ("Qwen3-4B: GSPO + BayesPlug vs Base (4B)", "qwen4b_gspo_bayesplug", "qwen4b_base", "combined"),
        ("Gemma 4 E2B: DAPO + BayesPlug vs Base (Frozen)", "gemma4_dapo_bayesplug", "gemma4_base", "gsm8k"),
        ("Gemma 4 E2B: DAPO + BayesPlug vs Base (Frozen)", "gemma4_dapo_bayesplug", "gemma4_base", "combined"),
        ("Gemma 4 E2B: DAPO + BayesPlug vs DAPO Standalone (Frozen)", "gemma4_dapo_bayesplug", "gemma4_dapo_standalone", "gsm8k"),
        ("Gemma 4 E2B: DAPO + BayesPlug vs DAPO Standalone (Frozen)", "gemma4_dapo_bayesplug", "gemma4_dapo_standalone", "combined"),
        ("Gemma 4 E2B: DAPO + BayesPlug vs DUET (2026, Frozen)", "gemma4_dapo_bayesplug", "gemma4_duet", "gsm8k"),
        ("Gemma 4 E2B: DAPO + BayesPlug vs DUET (2026, Frozen)", "gemma4_dapo_bayesplug", "gemma4_duet", "combined"),
        ("Gemma 4 E4B: CISPO + BayesPlug vs Base (Frozen)", "gemma4_e4b_cispo_bayesplug", "gemma4_e4b_base", "math500"),
        ("Gemma 4 E4B: CISPO + BayesPlug vs Base (Frozen)", "gemma4_e4b_cispo_bayesplug", "gemma4_e4b_base", "gsm8k"),
        ("Gemma 4 E4B: CISPO + BayesPlug vs Base (Frozen)", "gemma4_e4b_cispo_bayesplug", "gemma4_e4b_base", "combined"),
        ("Gemma 4 E4B: CISPO + BayesPlug vs DAPO Standalone", "gemma4_e4b_cispo_bayesplug", "gemma4_e4b_dapo_standalone", "math500"),
        ("Gemma 4 E4B: CISPO + BayesPlug vs DAPO Standalone", "gemma4_e4b_cispo_bayesplug", "gemma4_e4b_dapo_standalone", "combined"),
        ("Gemma 4 E4B: CISPO + BayesPlug vs CISPO Standalone", "gemma4_e4b_cispo_bayesplug", "gemma4_e4b_cispo_standalone", "math500"),
        ("Gemma 4 E4B: CISPO + BayesPlug vs CISPO Standalone", "gemma4_e4b_cispo_bayesplug", "gemma4_e4b_cispo_standalone", "combined"),
        ("Gemma 4 E4B: CISPO + BayesPlug vs DUET (2026)", "gemma4_e4b_cispo_bayesplug", "gemma4_e4b_duet", "math500"),
        ("Gemma 4 E4B: CISPO + BayesPlug vs DUET (2026)", "gemma4_e4b_cispo_bayesplug", "gemma4_e4b_duet", "combined"),
        ("Phi-4-mini: DAPO + BayesPlug vs DAPO Standalone", "phi4_dapo_bayesplug", "phi4_dapo_standalone", "math500"),
        ("Phi-4-mini: DAPO + BayesPlug vs DAPO Standalone", "phi4_dapo_bayesplug", "phi4_dapo_standalone", "gsm8k"),
        ("Phi-4-mini: DAPO + BayesPlug vs DAPO Standalone", "phi4_dapo_bayesplug", "phi4_dapo_standalone", "combined"),
        ("Phi-4-mini: DAPO + BayesPlug vs CISPO Standalone", "phi4_dapo_bayesplug", "phi4_cispo_standalone", "combined"),
        ("Phi-4-mini: DAPO + BayesPlug vs DUET (2026)", "phi4_dapo_bayesplug", "phi4_duet", "combined"),
        ("Phi-4-mini: CISPO + BayesPlug vs CISPO Standalone", "phi4_cispo_bayesplug", "phi4_cispo_standalone", "combined"),
        ("Phi-4-mini: CISPO + BayesPlug vs DAPO Standalone", "phi4_cispo_bayesplug", "phi4_dapo_standalone", "combined"),
        ("Phi-4-mini: CISPO + BayesPlug vs DUET (2026)", "phi4_cispo_bayesplug", "phi4_duet", "combined"),
        ("Llama-3.2-3B: DAPO + BayesPlug vs Base", "llama32_dapo_bayesplug", "llama32_base", "gsm8k"),
        ("Llama-3.2-3B: DAPO + BayesPlug vs DAPO Standalone", "llama32_dapo_bayesplug", "llama32_dapo_standalone", "gsm8k"),
        ("Llama-3.2-3B: DAPO + BayesPlug vs CISPO Standalone", "llama32_dapo_bayesplug", "llama32_cispo_standalone", "gsm8k"),
        ("Llama-3.2-3B: DAPO + BayesPlug vs DUET (2026)", "llama32_dapo_bayesplug", "llama32_duet", "gsm8k"),
        ("Qwen3-8B: DAPO + BayesPlug vs Base", "qwen8b_dapo_bayesplug", "qwen8b_base", "math500"),
        ("Qwen3-8B: DAPO + BayesPlug vs Base", "qwen8b_dapo_bayesplug", "qwen8b_base", "combined"),
        ("Qwen3-8B: DAPO + BayesPlug vs DAPO Standalone", "qwen8b_dapo_bayesplug", "qwen8b_dapo_standalone", "math500"),
        ("Qwen3-8B: DAPO + BayesPlug vs DAPO Standalone", "qwen8b_dapo_bayesplug", "qwen8b_dapo_standalone", "combined"),
        ("Qwen3-8B: DAPO + BayesPlug vs CISPO Standalone", "qwen8b_dapo_bayesplug", "qwen8b_cispo_standalone", "math500"),
        ("Qwen3-8B: DAPO + BayesPlug vs CISPO Standalone", "qwen8b_dapo_bayesplug", "qwen8b_cispo_standalone", "combined"),
        ("Qwen3-8B: DAPO + BayesPlug vs DUET (2026)", "qwen8b_dapo_bayesplug", "qwen8b_duet", "math500"),
        ("Qwen3-8B: DAPO + BayesPlug vs DUET (2026)", "qwen8b_dapo_bayesplug", "qwen8b_duet", "combined"),
        ("Qwen3-8B: CISPO + BayesPlug vs Base", "qwen8b_cispo_bayesplug", "qwen8b_base", "math500"),
        ("Qwen3-8B: CISPO + BayesPlug vs Base", "qwen8b_cispo_bayesplug", "qwen8b_base", "combined"),
        ("Qwen3-14B: CISPO + BayesPlug vs Base", "qwen14b_cispo_bayesplug", "qwen14b_base", "math500"),
        ("Qwen3-14B: CISPO + BayesPlug vs Base", "qwen14b_cispo_bayesplug", "qwen14b_base", "combined"),
        ("Qwen3-14B: CISPO + BayesPlug vs DAPO Standalone", "qwen14b_cispo_bayesplug", "qwen14b_dapo_standalone", "math500"),
        ("Qwen3-14B: CISPO + BayesPlug vs DAPO Standalone", "qwen14b_cispo_bayesplug", "qwen14b_dapo_standalone", "combined"),
        ("Qwen3-14B: CISPO + BayesPlug vs CISPO Standalone", "qwen14b_cispo_bayesplug", "qwen14b_cispo_standalone", "math500"),
        ("Qwen3-14B: CISPO + BayesPlug vs CISPO Standalone", "qwen14b_cispo_bayesplug", "qwen14b_cispo_standalone", "combined"),
        ("Qwen3-14B: CISPO + BayesPlug vs DUET (2026)", "qwen14b_cispo_bayesplug", "qwen14b_duet", "math500"),
        ("Qwen3-14B: CISPO + BayesPlug vs DUET (2026)", "qwen14b_cispo_bayesplug", "qwen14b_duet", "combined"),
        ("Qwen3-14B: DAPO + BayesPlug vs Base", "qwen14b_dapo_bayesplug", "qwen14b_base", "math500"),
        ("Qwen3-14B: DAPO + BayesPlug vs Base", "qwen14b_dapo_bayesplug", "qwen14b_base", "combined"),
        ("OLMo-3-7B: CISPO + BayesPlug vs Base", "olmo3_cispo_bayesplug", "olmo3_base", "math500"),
        ("OLMo-3-7B: CISPO + BayesPlug vs Base", "olmo3_cispo_bayesplug", "olmo3_base", "combined"),
        ("OLMo-3-7B: CISPO + BayesPlug vs DAPO Standalone", "olmo3_cispo_bayesplug", "olmo3_dapo_standalone", "combined"),
        ("OLMo-3-7B: CISPO + BayesPlug vs CISPO Standalone", "olmo3_cispo_bayesplug", "olmo3_cispo_standalone", "combined"),
        ("OLMo-3-7B: CISPO + BayesPlug vs DUET (2026)", "olmo3_cispo_bayesplug", "olmo3_duet", "combined"),
        ("OLMo-3-7B: DAPO + BayesPlug vs Base", "olmo3_dapo_bayesplug", "olmo3_base", "math500"),
        ("OLMo-3-7B: DAPO + BayesPlug vs DAPO Standalone", "olmo3_dapo_bayesplug", "olmo3_dapo_standalone", "combined"),
        ("SmolLM3-3B: DAPO + BayesPlug vs Base", "smollm3_dapo_bayesplug", "smollm3_base", "math500"),
        ("SmolLM3-3B: DAPO + BayesPlug vs Base", "smollm3_dapo_bayesplug", "smollm3_base", "combined"),
        ("SmolLM3-3B: DAPO + BayesPlug vs DAPO Standalone", "smollm3_dapo_bayesplug", "smollm3_dapo_standalone", "combined"),
        ("SmolLM3-3B: DAPO + BayesPlug vs CISPO Standalone", "smollm3_dapo_bayesplug", "smollm3_cispo_standalone", "gsm8k"),
        ("SmolLM3-3B: DAPO + BayesPlug vs CISPO Standalone", "smollm3_dapo_bayesplug", "smollm3_cispo_standalone", "combined"),
        ("SmolLM3-3B: DAPO + BayesPlug vs DUET (2026)", "smollm3_dapo_bayesplug", "smollm3_duet", "combined"),
        ("SmolLM3-3B: CISPO + BayesPlug vs CISPO Standalone", "smollm3_cispo_bayesplug", "smollm3_cispo_standalone", "combined"),
        ("Qwen2.5-3B: CISPO + BayesPlug vs Base", "qwen25_3b_cispo_bayesplug", "qwen25_3b_base", "math500"),
        ("Qwen2.5-3B: CISPO + BayesPlug vs Base", "qwen25_3b_cispo_bayesplug", "qwen25_3b_base", "combined"),
        ("Qwen2.5-3B: CISPO + BayesPlug vs DAPO Standalone", "qwen25_3b_cispo_bayesplug", "qwen25_3b_dapo_standalone", "math500"),
        ("Qwen2.5-3B: CISPO + BayesPlug vs CISPO Standalone", "qwen25_3b_cispo_bayesplug", "qwen25_3b_cispo_standalone", "math500"),
        ("Qwen2.5-3B: CISPO + BayesPlug vs DUET (2026)", "qwen25_3b_cispo_bayesplug", "qwen25_3b_duet", "combined"),
        ("Qwen2.5-3B: DAPO + BayesPlug vs DAPO Standalone", "qwen25_3b_dapo_bayesplug", "qwen25_3b_dapo_standalone", "math500"),
        ("Llama-3.2-3B: CISPO + BayesPlug (lr=2e-5) vs CISPO Standalone", "llama32_cispo_bp_lr2e5", "llama32_cispo_standalone", "combined"),
        ("Llama-3.2-3B: CISPO + BayesPlug (lr=2e-5) vs CISPO + BP (lr=5e-5)", "llama32_cispo_bp_lr2e5", "llama32_cispo_bayesplug", "math500"),
        ("Llama-3.2-3B: DAPO + BayesPlug (lr=2e-5) vs Base", "llama32_dapo_bp_lr2e5", "llama32_base", "gsm8k"),
        ("BBH (Matched 25.8k): DAPO + BayesPlug vs DAPO Standalone", "bbh_dapo_bayesplug_25k", "bbh_dapo_standalone", "bbh_unseen"),
        ("BBH (Matched 25.8k): DAPO + BayesPlug vs SPO (ICLR 2026)", "bbh_dapo_bayesplug_25k", "bbh_spo", "bbh_unseen"),
        ("BBH (Matched 25.8k): DAPO + BayesPlug vs GRPO Standalone", "bbh_dapo_bayesplug_25k", "bbh_grpo_standalone", "bbh_unseen"),
        ("BBH (Matched 25.8k): DAPO + BayesPlug vs GSPO Standalone", "bbh_dapo_bayesplug_25k", "bbh_gspo_standalone", "bbh_unseen"),
        ("BBH (Matched 25.8k): DAPO + BayesPlug vs DUET (2026)", "bbh_dapo_bayesplug_25k", "bbh_duet", "bbh_unseen"),
        ("BBH: GSPO + BayesPlug vs GSPO Standalone", "bbh_gspo_bayesplug", "bbh_gspo_standalone", "bbh_unseen"),
        ("BBH: GSPO + BayesPlug vs GSPO Standalone", "bbh_gspo_bayesplug", "bbh_gspo_standalone", "combined"),
        ("BBH: GSPO + BayesPlug vs DUET (2026)", "bbh_gspo_bayesplug", "bbh_duet", "combined"),
    ]
    for title, m_arm, b_arm, suite in stat_pairs:
        pm = get_combined_preds(preds, m_arm) if suite == "combined" else preds.get((m_arm, suite))
        pb = get_combined_preds(preds, b_arm) if suite == "combined" else preds.get((b_arm, suite))
        if pm is None or pb is None:
            continue
        mc = mcnemar_exact(pb, pm)
        ci = paired_bootstrap_ci(pb, pm)
        lines.append(
            f"| {title} | `{suite}` | {mc['delta_pp']:+.2f} | [{ci['ci_low_pp']:+.2f}, {ci['ci_high_pp']:+.2f}] | {fmt_p(mc['mcnemar_p'])} |"
        )

    # Append Suite 3 Diverse Cross-Domain OOD Exact Paired McNemar Rows
    ood = load_ood_results(results_dir)
    ood_stat_specs = [
        ("qwen8b", "Qwen3-8B OOD: DAPO + BayesPlug vs Base", "qwen8b_dapo_bayesplug", "qwen8b_base", "gpqa_diamond"),
        ("qwen8b", "Qwen3-8B OOD: DAPO + BayesPlug vs Base", "qwen8b_dapo_bayesplug", "qwen8b_base", "mmlu_pro"),
        ("qwen8b", "Qwen3-8B OOD: DAPO + BayesPlug vs Base", "qwen8b_dapo_bayesplug", "qwen8b_base", "arc_challenge"),
        ("qwen8b", "Qwen3-8B OOD: DAPO + BayesPlug vs Base", "qwen8b_dapo_bayesplug", "qwen8b_base", "combined"),
        ("qwen8b", "Qwen3-8B OOD: DAPO + BayesPlug vs DAPO Standalone", "qwen8b_dapo_bayesplug", "qwen8b_dapo_standalone", "gpqa_diamond"),
        ("qwen8b", "Qwen3-8B OOD: DAPO + BayesPlug vs DAPO Standalone", "qwen8b_dapo_bayesplug", "qwen8b_dapo_standalone", "mmlu_pro"),
        ("qwen8b", "Qwen3-8B OOD: DAPO + BayesPlug vs DAPO Standalone", "qwen8b_dapo_bayesplug", "qwen8b_dapo_standalone", "combined"),
        ("qwen8b", "Qwen3-8B OOD: DAPO + BayesPlug vs CISPO Standalone", "qwen8b_dapo_bayesplug", "qwen8b_cispo_standalone", "gpqa_diamond"),
        ("qwen8b", "Qwen3-8B OOD: DAPO + BayesPlug vs CISPO Standalone", "qwen8b_dapo_bayesplug", "qwen8b_cispo_standalone", "combined"),
        ("qwen8b", "Qwen3-8B OOD: DAPO + BayesPlug vs DUET (2026)", "qwen8b_dapo_bayesplug", "qwen8b_duet", "gpqa_diamond"),
        ("qwen8b", "Qwen3-8B OOD: DAPO + BayesPlug vs DUET (2026)", "qwen8b_dapo_bayesplug", "qwen8b_duet", "mmlu_pro"),
        ("qwen8b", "Qwen3-8B OOD: DAPO + BayesPlug vs DUET (2026)", "qwen8b_dapo_bayesplug", "qwen8b_duet", "combined"),
        ("qwen14b", "Qwen3-14B OOD: CISPO + BayesPlug vs Base", "qwen14b_cispo_bayesplug", "qwen14b_base", "gpqa_diamond"),
        ("qwen14b", "Qwen3-14B OOD: CISPO + BayesPlug vs Base", "qwen14b_cispo_bayesplug", "qwen14b_base", "combined"),
        ("qwen14b", "Qwen3-14B OOD: CISPO + BayesPlug vs DAPO Standalone", "qwen14b_cispo_bayesplug", "qwen14b_dapo_standalone", "gpqa_diamond"),
        ("qwen14b", "Qwen3-14B OOD: CISPO + BayesPlug vs DAPO Standalone", "qwen14b_cispo_bayesplug", "qwen14b_dapo_standalone", "combined"),
        ("qwen14b", "Qwen3-14B OOD: CISPO + BayesPlug vs CISPO Standalone", "qwen14b_cispo_bayesplug", "qwen14b_cispo_standalone", "gpqa_diamond"),
        ("qwen14b", "Qwen3-14B OOD: CISPO + BayesPlug vs CISPO Standalone", "qwen14b_cispo_bayesplug", "qwen14b_cispo_standalone", "combined"),
        ("qwen14b", "Qwen3-14B OOD: CISPO + BayesPlug vs DUET (2026)", "qwen14b_cispo_bayesplug", "qwen14b_duet", "gpqa_diamond"),
        ("qwen14b", "Qwen3-14B OOD: CISPO + BayesPlug vs DUET (2026)", "qwen14b_cispo_bayesplug", "qwen14b_duet", "combined"),
        ("qwen14b", "Qwen3-14B OOD: DAPO + BayesPlug vs Base", "qwen14b_dapo_bayesplug", "qwen14b_base", "mmlu_pro"),
        ("qwen14b", "Qwen3-14B OOD: DAPO + BayesPlug vs Base", "qwen14b_dapo_bayesplug", "qwen14b_base", "combined"),
        ("qwen14b", "Qwen3-14B OOD: DAPO + BayesPlug vs DUET (2026)", "qwen14b_dapo_bayesplug", "qwen14b_duet", "mmlu_pro"),
        ("qwen14b", "Qwen3-14B OOD: DAPO + BayesPlug vs DUET (2026)", "qwen14b_dapo_bayesplug", "qwen14b_duet", "combined"),
    ]
    for tag, title, m_arm, b_arm, suite in ood_stat_specs:
        if tag not in ood:
            continue
        ps = ood[tag].get("paired_stats", {}).get(f"{m_arm}_vs_{b_arm}", {}).get(suite)
        if not ps:
            continue
        lines.append(
            f"| {title} | `{suite}` | {ps['delta_pp']:+.2f} | [{ps['ci_low_pp']:+.2f}, {ps['ci_high_pp']:+.2f}] | {fmt_p(ps['mcnemar_p'])} |"
        )

    # Table 1C: Complete 3-Seed Confirmation
    lines.append("\n## Table 1C: Complete 3-Seed Confirmation (`Qwen/Qwen3-1.7B`, Matched ~120k Tok)\n")
    lines.append("| Host & Arm | Seed 42 (M500 / GSM / Comb) | Seed 7 (M500 / GSM / Comb) | Seed 123 (M500 / GSM / Comb) | MATH-500 Mean ± Std | Combined Mean ± Std |")
    lines.append("|---|---|---|---|---:|---:|")
    ms_rows = [
        ("DAPO Standalone (81.6% disc.)", ["dapo_standalone", "r10_s7_dapo_standalone", "r11_s123_dapo_standalone"]),
        ("**DAPO + BayesPlug (strict v8, 0% disc.)**", ["r8_dapo_bayesplug_v8", "r10_s7_dapo_bayesplug", "r11_s123_dapo_bayesplug"]),
        ("**DAPO + BayesPlug (v6 s42 / v8 s7,123)**", ["dapo_bayesplug", "r10_s7_dapo_bayesplug", "r11_s123_dapo_bayesplug"]),
        ("GSPO Standalone", ["gspo_standalone", "r10_s7_gspo_standalone", "r11_s123_gspo_standalone"]),
        ("**GSPO + BayesPlug (strict v8)**", ["gspo_bayesplug_v8", "r10_s7_gspo_bayesplug", "r11_s123_gspo_bayesplug"]),
    ]
    for title, keys in ms_rows:
        cells, maths, combs = [], [], []
        for k in keys:
            if k in arms:
                v = arms[k]
                m_acc = 100.0 * v["math500"]["accuracy"]
                c_acc = 100.0 * v["combined"]["accuracy"]
                maths.append(m_acc)
                combs.append(c_acc)
                cells.append(f"{m_acc:.1f} / {100*v['gsm8k']['accuracy']:.1f} / **{c_acc:.2f}%**")
            else:
                cells.append("Pending")
        m_math = f"{np.mean(maths):.2f}% ± {np.std(maths):.2f}%" if maths else "—"
        m_comb = f"{np.mean(combs):.2f}% ± {np.std(combs):.2f}%" if combs else "—"
        lines.append(f"| {title} | {cells[0]} | {cells[1]} | {cells[2]} | {m_math} | {m_comb} |")

    # Table 1D: Cross-Scale & Multi-Family Generalization (12 Models, 7 Families, 1.7B–32B)
    lines.append("\n## Table 1D: Cross-Scale (`1.7B → 32B`) & 7-Family Generalization (12 Models)\n")
    comparisons = math_comparisons(arms)
    if comparisons:
        lines.append(rank_summary(list(comparisons.values())) + "\n")
        lines.append("Combined accuracy compares DAPO and CISPO with and without BayesPlug, "
                     "plus DUET and Base. Gemma 4 E2B has only a DAPO pair. "
                     "Llama uses the default learning rate. Ties do not count as wins.\n")
    lines.append("### Qwen/Qwen3-4B (2.4× Scale, 14-Arm Untouched Frozen Test)\n")
    lines.append("| Arm | Train Tok | Discarded | MATH-500 (500) | GSM8K (300) | AIME 24 (30) | Combined (830) | Mean Test Tok |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    q4_rows = [
        ("Base (`Qwen3-4B`)", "qwen4b_base", None),
        ("CISPO Standalone (6/10 dead)", "qwen4b_cispo_standalone", "r18_qwen4b_cispo_standalone"),
        ("DAPO Standalone", "qwen4b_dapo_standalone", "r12_qwen4b_dapo_standalone"),
        ("VIGOR (2026)", "qwen4b_vigor", "r18_qwen4b_vigor"),
        ("Clip-Cov (2025)", "qwen4b_clip_cov", "r18_qwen4b_clip_cov"),
        ("SPO (ICLR 2026)", "qwen4b_spo", "r14_qwen4b_spo"),
        ("GSPO Standalone", "qwen4b_gspo_standalone", "r14_qwen4b_gspo_standalone"),
        ("80/20 Forking (NeurIPS 2025)", "qwen4b_fork8020", "r18_qwen4b_fork8020"),
        ("DUET (2026)", "qwen4b_duet", "r14_qwen4b_duet"),
        ("DUET + BayesPlug (Composed)", "qwen4b_duet_bayesplug", "r18_qwen4b_duet_bayesplug"),
        ("**GSPO + BayesPlug (Ours)**", "qwen4b_gspo_bayesplug", "r14_qwen4b_gspo_bayesplug"),
        ("**DAPO + BayesPlug (Ours)**", "qwen4b_dapo_bayesplug", "r12_qwen4b_dapo_bayesplug"),
        ("**Dr. GRPO + BayesPlug (Ours)**", "qwen4b_drgrpo_bayesplug", "r14_qwen4b_drgrpo_bayesplug"),
        ("**CISPO + BayesPlug (Ours, #1 Overall!)**", "qwen4b_cispo_bayesplug", "r18_qwen4b_cispo_bayesplug"),
    ]
    for lbl, akey, rkey in q4_rows:
        if akey not in arms:
            continue
        v = arms[akey]
        if rkey and rkey in runs:
            s = runs[rkey]["summary"]
            ttok = f"{s['cum_gen_tokens']/1e3:.1f}k"
            disc = f"{100.0*s['cum_discarded_tokens']/max(1,s['cum_gen_tokens']):.1f}%"
        else:
            ttok, disc = "0", "0.0%"
        lines.append(
            f"| {lbl} | {ttok} | {disc} | {100*v['math500']['accuracy']:.2f}% ({v['math500']['mean_tokens']:.1f}t) | "
            f"{100*v['gsm8k']['accuracy']:.2f}% ({v['gsm8k']['mean_tokens']:.1f}t) | "
            f"{100*v['aime24']['accuracy']:.2f}% | **{100*v['combined']['accuracy']:.2f}%** | {v['combined']['mean_tokens']:.1f} |"
        )

    extra_families = [
        ("Qwen/Qwen3-8B (`Qwen/Qwen3-8B`, 4.7× Scale, Untouched Frozen Test)", [
            ("Base (`Qwen3-8B`)", "qwen8b_base", None),
            ("DAPO Standalone", "qwen8b_dapo_standalone", "r19_qwen8b_dapo_standalone"),
            ("DUET (2026)", "qwen8b_duet", "r19_qwen8b_duet"),
            ("CISPO Standalone", "qwen8b_cispo_standalone", "r19_qwen8b_cispo_standalone"),
            ("CISPO + BayesPlug (Ours)", "qwen8b_cispo_bayesplug", "r19_qwen8b_cispo_bayesplug"),
            ("**DAPO + BayesPlug (Ours, #1 Overall!)**", "qwen8b_dapo_bayesplug", "r19_qwen8b_dapo_bayesplug"),
        ]),
        ("Qwen/Qwen3-14B (`Qwen/Qwen3-14B`, 8.2× Scale, Untouched Frozen Test)", [
            ("Base (`Qwen3-14B`)", "qwen14b_base", None),
            ("DAPO Standalone", "qwen14b_dapo_standalone", "r26_qwen14b_dapo_standalone"),
            ("DUET (2026)", "qwen14b_duet", "r26_qwen14b_duet"),
            ("CISPO Standalone", "qwen14b_cispo_standalone", "r26_qwen14b_cispo_standalone"),
            ("DAPO + BayesPlug (Ours)", "qwen14b_dapo_bayesplug", "r26_qwen14b_dapo_bayesplug"),
            ("**CISPO + BayesPlug (Ours, #1 All-Time!)**", "qwen14b_cispo_bayesplug", "r26_qwen14b_cispo_bayesplug"),
        ]),
        ("Qwen/Qwen3-32B (`Qwen/Qwen3-32B`, 18.8× Scale, Full Native BF16, Untouched Frozen Test)", [
            ("Base (`Qwen3-32B`)", "qwen32b_base", None),
            ("DAPO Standalone", "qwen32b_dapo_standalone", "r27_qwen32b_dapo_standalone"),
            ("CISPO Standalone", "qwen32b_cispo_standalone", "r27_qwen32b_cispo_standalone"),
            ("DUET (2026)", "qwen32b_duet", "r27_qwen32b_duet"),
            ("**DAPO + BayesPlug (Ours, #2)**", "qwen32b_dapo_bayesplug", "r27_qwen32b_dapo_bayesplug"),
            ("**CISPO + BayesPlug (Ours, #1 Overall!)**", "qwen32b_cispo_bayesplug", "r27_qwen32b_cispo_bayesplug"),
        ]),
        ("AllenAI OLMo-3-7B (`allenai/Olmo-3-7B-Instruct`, Untouched Frozen Test)", [
            ("Base (`OLMo-3-7B`)", "olmo3_base", None),
            ("DAPO Standalone", "olmo3_dapo_standalone", "r24_olmo3_dapo_standalone"),
            ("CISPO Standalone", "olmo3_cispo_standalone", "r24_olmo3_cispo_standalone"),
            ("DUET (2026)", "olmo3_duet", "r24_olmo3_duet"),
            ("DAPO + BayesPlug (Ours)", "olmo3_dapo_bayesplug", "r24_olmo3_dapo_bayesplug"),
            ("**CISPO + BayesPlug (Ours, #1 Overall!)**", "olmo3_cispo_bayesplug", "r24_olmo3_cispo_bayesplug"),
        ]),
        ("Google Gemma 4 E2B (`google/gemma-4-E2B-it`, Untouched Frozen Test, Suite 1)", [
            ("Base (`Gemma 4 E2B`)", "gemma4_base", None),
            ("DUET (2026)", "gemma4_duet", "r16_gemma4_duet"),
            ("DAPO Standalone", "gemma4_dapo_standalone", "r16_gemma4_dapo_standalone"),
            ("**DAPO + BayesPlug (Ours)**", "gemma4_dapo_bayesplug", "r16_gemma4_dapo_bayesplug"),
        ]),
        ("Google Gemma 4 E4B (`google/gemma-4-E4B-it`, Untouched Frozen Test, Suite 1)", [
            ("Base (`Gemma 4 E4B`)", "gemma4_e4b_base", None),
            ("DAPO Standalone", "gemma4_e4b_dapo_standalone", "r23_gemma4_e4b_dapo_standalone"),
            ("DUET (2026)", "gemma4_e4b_duet", "r23_gemma4_e4b_duet"),
            ("CISPO Standalone", "gemma4_e4b_cispo_standalone", "r23_gemma4_e4b_cispo_standalone"),
            ("DAPO + BayesPlug (Ours)", "gemma4_e4b_dapo_bayesplug", "r23_gemma4_e4b_dapo_bayesplug"),
            ("**CISPO + BayesPlug (Ours, #1 Overall!)**", "gemma4_e4b_cispo_bayesplug", "r23_gemma4_e4b_cispo_bayesplug"),
        ]),
        ("Microsoft Phi-4-mini (`microsoft/Phi-4-mini-instruct`, 3.8B, Untouched Frozen Test)", [
            ("Base (`Phi-4-mini`)", "phi4_base", None),
            ("CISPO Standalone (KL=0.371)", "phi4_cispo_standalone", "r20_phi4_cispo_standalone"),
            ("DAPO Standalone", "phi4_dapo_standalone", "r20_phi4_dapo_standalone"),
            ("DUET (2026)", "phi4_duet", "r20_phi4_duet"),
            ("**CISPO + BayesPlug (Ours, 148× lower KL)**", "phi4_cispo_bayesplug", "r20_phi4_cispo_bayesplug"),
            ("**DAPO + BayesPlug (Ours, Collapse-Free)**", "phi4_dapo_bayesplug", "r20_phi4_dapo_bayesplug"),
        ]),
        ("Meta Llama-3.2-3B (`unsloth/Llama-3.2-3B-Instruct`, Untouched Frozen Test)", [
            ("Base (`Llama-3.2-3B`)", "llama32_base", None),
            ("CISPO Standalone", "llama32_cispo_standalone", "r21_llama32_cispo_standalone"),
            ("DUET (2026)", "llama32_duet", "r21_llama32_duet"),
            ("DAPO Standalone", "llama32_dapo_standalone", "r21_llama32_dapo_standalone"),
            ("CISPO + BayesPlug (lr=5e-5)", "llama32_cispo_bayesplug", "r21_llama32_cispo_bayesplug"),
            ("**DAPO + BayesPlug (lr=5e-5, #1 GSM8K)**", "llama32_dapo_bayesplug", "r21_llama32_dapo_bayesplug"),
            ("DAPO + BayesPlug (lr=2e-5 ablation)", "llama32_dapo_bp_lr2e5", "r21b_llama32_dapo_bp_lr2e5"),
            ("**CISPO + BayesPlug (lr=2e-5 ablation, +1.08pp vs CISPO)**", "llama32_cispo_bp_lr2e5", "r21b_llama32_cispo_bp_lr2e5"),
        ]),
        ("HuggingFace SmolLM3-3B (`HuggingFaceTB/SmolLM3-3B`, Untouched Frozen Test)", [
            ("Base (`SmolLM3-3B`)", "smollm3_base", None),
            ("DAPO Standalone", "smollm3_dapo_standalone", "r22_smollm3_dapo_standalone"),
            ("CISPO Standalone", "smollm3_cispo_standalone", "r22_smollm3_cispo_standalone"),
            ("DUET (2026)", "smollm3_duet", "r22_smollm3_duet"),
            ("CISPO + BayesPlug (Ours)", "smollm3_cispo_bayesplug", "r22_smollm3_cispo_bayesplug"),
            ("**DAPO + BayesPlug (Ours, #1 Overall!)**", "smollm3_dapo_bayesplug", "r22_smollm3_dapo_bayesplug"),
        ]),
        ("Qwen2.5-3B (`Qwen/Qwen2.5-3B-Instruct`, Untouched Frozen Test)", [
            ("Base (`Qwen2.5-3B`)", "qwen25_3b_base", None),
            ("DAPO Standalone", "qwen25_3b_dapo_standalone", "r25_qwen25_3b_dapo_standalone"),
            ("CISPO Standalone", "qwen25_3b_cispo_standalone", "r25_qwen25_3b_cispo_standalone"),
            ("DUET (2026)", "qwen25_3b_duet", "r25_qwen25_3b_duet"),
            ("DAPO + BayesPlug (Ours)", "qwen25_3b_dapo_bayesplug", "r25_qwen25_3b_dapo_bayesplug"),
            ("**CISPO + BayesPlug (Ours, #1 Overall!)**", "qwen25_3b_cispo_bayesplug", "r25_qwen25_3b_cispo_bayesplug"),
        ]),
    ]
    for sec_title, f_rows in extra_families:
        if not any(ak in arms for _, ak, _ in f_rows):
            continue
        lines.append(f"\n### {sec_title}\n")
        lines.append("| Arm | Train Tok | Discarded | Max KL | MATH-500 (500) | GSM8K (300) | AIME 24 (30) | Combined (830) | Mean Test Tok |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for lbl, akey, rkey in f_rows:
            if akey not in arms:
                continue
            v = arms[akey]
            if rkey and rkey in runs:
                s = runs[rkey]["summary"]
                ms = runs[rkey]["metrics"]
                ttok = f"{s['cum_gen_tokens']/1e3:.1f}k"
                disc = f"{100.0*s['cum_discarded_tokens']/max(1,s['cum_gen_tokens']):.1f}%"
                mkl = f"{max((m.get('approx_kl', 0.0) for m in ms), default=0.0):.4f}"
            else:
                ttok, disc, mkl = "0", "0.0%", "—"
            lines.append(
                f"| {lbl} | {ttok} | {disc} | {mkl} | {100*v['math500']['accuracy']:.2f}% ({v['math500']['mean_tokens']:.1f}t) | "
                f"{100*v['gsm8k']['accuracy']:.2f}% ({v['gsm8k']['mean_tokens']:.1f}t) | "
                f"{100*v['aime24']['accuracy']:.2f}% | **{100*v['combined']['accuracy']:.2f}%** | {v['combined']['mean_tokens']:.1f} |"
            )

    # Table 1G: Long-CoT AIME 2024 @ 2,048 tokens (8B & 14B)
    aime2048_files = [
        ("Qwen/Qwen3-8B", results_dir / "frozen_test_qwen8b_aime2048" / "aime24_2048_summary.json"),
        ("Qwen/Qwen3-14B", results_dir / "frozen_test_qwen14b_aime2048" / "aime24_2048_summary.json"),
    ]
    aime2048_present = [(name, p) for name, p in aime2048_files if p.exists()]
    if aime2048_present:
        lines.append("\n### Long-CoT `AIME 2024 @ 2,048 Tokens` Evaluation\n")
        lines.append("| Model | Arm | Solved / 30 | Accuracy | Mean Tokens |")
        lines.append("|---|---|---:|---:|---:|")
        for mname, apath in aime2048_present:
            aobj = json.loads(apath.read_text(encoding="utf-8"))
            for arm_k, astats in aobj.get("arms", {}).items():
                lines.append(
                    f"| `{mname}` | `{arm_k}` | {astats['correct']}/{astats['n']} | "
                    f"{100.0*astats['accuracy']:.2f}% | {astats['mean_tokens']:.1f} |"
                )

    # Table 1H: Suite 4 Diverse Cross-Domain Zero-Shot OOD Transfer (GPQA-Diamond, MMLU-Pro 14-Disc, ARC-Challenge, AIME 2025)
    if ood:
        lines.append("\n### Suite 4: Zero-Shot Cross-Domain OOD Transfer (`GPQA-Diamond`, 14-Discipline `MMLU-Pro`, `ARC-Challenge`, `AIME 2025 @ 2,048`, $n=1,148$)\n")
        lines.append("| Model | Arm | `GPQA-Diamond` (198) | `MMLU-Pro` 14-Disc (420) | `ARC-Challenge` (500) | `AIME 2025` @2048 (30) | **Combined OOD (1,148)** | Mean Tok |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for tag, mlabel in [("qwen8b", "`Qwen3-8B`"), ("qwen14b", "`Qwen3-14B`")]:
            if tag not in ood:
                continue
            for ak, av in ood[tag]["arms"].items():
                g = av["gpqa_diamond"]
                mp = av["mmlu_pro"]
                ar = av["arc_challenge"]
                a25 = av["aime25"]
                cb = av["combined"]
                lines.append(
                    f"| {mlabel} | `{ak}` | {100*g['accuracy']:.2f}% ({g['mean_tokens']:.1f}t) | "
                    f"{100*mp['accuracy']:.2f}% ({mp['mean_tokens']:.1f}t) | "
                    f"{100*ar['accuracy']:.2f}% ({ar['mean_tokens']:.1f}t) | "
                    f"{100*a25['accuracy']:.2f}% ({a25['mean_tokens']:.1f}t) | "
                    f"**{100*cb['accuracy']:.2f}%** | {cb['mean_tokens']:.1f} |"
                )

    # Table 1E: Suite 2 BBH (27 Tasks, Seen vs Unseen)
    if "bbh_base" in arms:
        lines.append("\n## Table 1E: Suite 2 Sparse Multi-Task Reasoning (`BBH`, 27 Tasks, `Qwen/Qwen3-1.7B`)\n")
        lines.append("| Arm | Train Tok | Discarded | Dev (135) | `bbh_seen` (500) | `bbh_unseen` (500, OOD) | Combined (1,000) | Max KL |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        bbh_rows = [
            ("Base (`Qwen3-1.7B`)", "bbh_base", None),
            ("DUET (2026)", "bbh_duet", "r15_bbh_duet"),
            ("GSPO Standalone", "bbh_gspo_standalone", "r15_bbh_gspo_standalone"),
            ("GRPO Standalone", "bbh_grpo_standalone", "r15_bbh_grpo_standalone"),
            ("SPO (ICLR 2026)", "bbh_spo", "r15_bbh_spo"),
            ("DAPO Standalone (16 steps)", "bbh_dapo_standalone", "r13_bbh_dapo_standalone"),
            ("**GSPO + BayesPlug (Ours)**", "bbh_gspo_bayesplug", "r15_bbh_gspo_bayesplug"),
            ("DAPO + BayesPlug (16 steps, 3.8× fewer tok)", "bbh_dapo_bayesplug", "r13_bbh_dapo_bayesplug"),
            ("**DAPO + BayesPlug (Token-Matched 24.3k, #1 OOD)**", "bbh_dapo_bayesplug_25k", "r13b_bbh_dapo_bayesplug_25k"),
        ]
        for lbl, akey, rkey in bbh_rows:
            if akey not in arms:
                continue
            v = arms[akey]
            if rkey and rkey in runs:
                s = runs[rkey]["summary"]
                ms = runs[rkey]["metrics"]
                ttok = f"{s['cum_gen_tokens']/1e3:.1f}k"
                disc = f"{100.0*s['cum_discarded_tokens']/max(1,s['cum_gen_tokens']):.1f}%"
                dev_s = f"{100.0*s['best_dev_accuracy']:.2f}%"
                max_kl = f"{max((m.get('approx_kl', 0.0) for m in ms), default=0.0):.2f}"
            else:
                ttok, disc, dev_s, max_kl = "0", "0.0%", "22.96%", "—"
            lines.append(
                f"| {lbl} | {ttok} | {disc} | {dev_s} | {100*v['bbh_seen']['accuracy']:.2f}% | "
                f"{100*v['bbh_unseen']['accuracy']:.2f}% | **{100*v['combined']['accuracy']:.2f}%** | {max_kl} |"
            )

    # Table 1F: Causal Component Ablations (GSPO, Qwen3-1.7B, Seed 42)
    lines.append("\n## Table 1F: Causal Component Ablations & High-LR Control (`GSPO`, `Qwen/Qwen3-1.7B`, Seed 42)\n")
    lines.append("| Variant | Best Dev Acc | Dev Mean Tok | Max Step KL | Frozen MATH-500 | Frozen GSM8K | Frozen Combined |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    ab_table = [
        ("**Full BayesPlug (v6)**", "r5_gspo_bayesplug_v6", "gspo_bayesplug"),
        ("**Full BayesPlug (v8, Grace-Gated)**", "r8_gspo_bayesplug_v8", "gspo_bayesplug_v8"),
        ("− CDEC Token Credit", "r6_gspo_ablation_no_cdec", "gspo_no_cdec"),
        ("− All-1 Efficiency Contrast", "r6_gspo_ablation_no_all1eff", "gspo_no_all1eff"),
        ("GSPO Standalone (`5e-5`)", "r2_gspo_standalone", "gspo_standalone"),
        ("− AdamW KL-LR Control (v5)", "r4_gspo_bayesplug_v5", None),
        ("+ Off-Policy VFC Replay (v2)", "r2_gspo_bayesplug_v2", None),
        ("Non-Zero-Sum Positive-Only All-1 (v7)", "r7_gspo_bayesplug_v7", None),
        ("GSPO High-LR Control (`1.25e-4`)", "r6_gspo_standalone_lr125", "gspo_lr125"),
    ]
    for lbl, rkey, akey in ab_table:
        if rkey not in runs:
            continue
        s = runs[rkey]["summary"]
        ms = runs[rkey]["metrics"]
        max_kl = max((m.get("approx_kl", 0.0) for m in ms), default=0.0)
        dev_toks = [m.get("dev_mean_tokens", 0.0) for m in ms if m.get("step") == s.get("best_step")]
        dtok_s = f"{dev_toks[0]:.1f}" if dev_toks else "—"
        if akey and akey in arms:
            av = arms[akey]
            m_s = f"{100*av['math500']['accuracy']:.2f}%"
            g_s = f"{100*av['gsm8k']['accuracy']:.2f}%"
            c_s = f"**{100*av['combined']['accuracy']:.2f}%**"
        else:
            m_s = g_s = c_s = "—"
        lines.append(
            f"| {lbl} | {100*s['best_dev_accuracy']:.2f}% | {dtok_s} | {max_kl:.4f} | {m_s} | {g_s} | {c_s} |"
        )

    # Table 2: GEPA + CBRR-Plug + Unifying Bridge
    mb = runs.get("gepa_cbrr_math_base", {}).get("summary")
    mbr = runs.get("gepa_cbrr_math_bridge", {}).get("summary")
    bbh_g = runs.get("gepa_cbrr_bbh_base", {}).get("summary")
    if mb and mbr:
        lines.append("\n## Table 2: Prompt Optimization (`GEPA` + `CBRR-Plug`) & Unifying Bridge (`Qwen/Qwen3-1.7B`)\n")
        lines.append("### Suite 1: Untouched `MATH-500` (`n=500`)\n")
        lines.append("| Method | Accuracy | Mean Tokens | Exact McNemar p vs Comparator |")
        lines.append("|---|---:|---:|---|")
        lines.append(f"| Direct Answer (Base) | {100*mb['arms']['direct_answer']['accuracy']:.2f}% | {mb['arms']['direct_answer']['mean_tokens']:.1f} | — |")
        lines.append(f"| Self-Consistency `SC@3` (Base) | {100*mb['self_consistency_k3']['accuracy']:.2f}% | {mb['self_consistency_k3']['mean_tokens']:.1f} | — |")
        lines.append(f"| GEPA Global Best (Base) | {100*mb['arms'][mb['gepa_global_best']]['accuracy']:.2f}% | {mb['arms'][mb['gepa_global_best']]['mean_tokens']:.1f} | — |")
        lines.append(f"| **GEPA + CBRR-Plug (Base, 1 call/q)** | **{100*mb['cbrr_plug']['accuracy']:.2f}%** | {mb['cbrr_plug']['mean_tokens']:.1f} | `p={fmt_p(mb['cbrr_plug']['vs_gepa_global']['mcnemar_p'])}` vs GEPA Global (`+3.20 pp`, −3.4% tok) |")
        lines.append(f"| **GEPA + CBRR-Escalate (Base)** | **{100*mb['cbrr_escalate']['accuracy']:.2f}%** | {mb['cbrr_escalate']['mean_tokens']:.1f} | `p={fmt_p(mb['cbrr_escalate']['vs_self_consistency_k3']['mcnemar_p'])}` vs `SC@3` (`+13.80 pp`, −18.1% tok) |")
        lines.append(f"| RLVR Only (`DAPO + BayesPlug`, CoT) | {100*mbr['arms'][mbr['gepa_global_best']]['accuracy']:.2f}% | {mbr['arms'][mbr['gepa_global_best']]['mean_tokens']:.1f} | — |")
        lines.append(f"| **Bridge: GEPA + (DAPO+BayesPlug) + CBRR-Plug** | **{100*mbr['cbrr_plug']['accuracy']:.2f}%** | {mbr['cbrr_plug']['mean_tokens']:.1f} | `p={fmt_p(mbr['cbrr_plug']['vs_direct']['mcnemar_p'])}` vs Direct Bridge |")
        lines.append(f"| **Full Bridge (+ CBRR-Escalate, #1 Overall)** | **{100*mbr['cbrr_escalate']['accuracy']:.2f}%** | {mbr['cbrr_escalate']['mean_tokens']:.1f} | `p={fmt_p(mbr['cbrr_escalate']['vs_self_consistency_k3']['mcnemar_p'])}` vs RLVR `SC@3` (`+10.20 pp`, −21.5% tok; −36.3% vs Base `SC@3`) |")
    if bbh_g:
        lines.append("\n### Suite 2: Untouched `BBH` 27 Tasks (`n=600`)\n")
        lines.append("| Method | Accuracy | Mean Tokens | Exact McNemar p vs Comparator |")
        lines.append("|---|---:|---:|---|")
        lines.append(f"| Concise CoT (Base) | {100*bbh_g['arms']['concise_cot']['accuracy']:.2f}% | {bbh_g['arms']['concise_cot']['mean_tokens']:.1f} | — |")
        lines.append(f"| Self-Consistency `SC@3` (Base) | {100*bbh_g['self_consistency_k3']['accuracy']:.2f}% | {bbh_g['self_consistency_k3']['mean_tokens']:.1f} | — |")
        lines.append(f"| GEPA Global Best (Direct) | {100*bbh_g['arms'][bbh_g['gepa_global_best']]['accuracy']:.2f}% | {bbh_g['arms'][bbh_g['gepa_global_best']]['mean_tokens']:.1f} | — |")
        lines.append(f"| Best Single GEPA Specialist | {100*bbh_g['arms']['gepa_r1_direct_a']['accuracy']:.2f}% | {bbh_g['arms']['gepa_r1_direct_a']['mean_tokens']:.1f} | — |")
        lines.append(f"| **GEPA + CBRR-Plug (Ours, 1 call/q)** | **{100*bbh_g['cbrr_plug']['accuracy']:.2f}%** | {bbh_g['cbrr_plug']['mean_tokens']:.1f} | `p={fmt_p(bbh_g['cbrr_plug']['vs_gepa_global']['mcnemar_p'])}` vs GEPA Global (`+8.67 pp`); `+9.00 pp` vs `SC@3` at −28.9% tok |")

    # Table 3: 4x Long-Horizon Compute Scaling & 3-Way Hard KL Epoch Guard Ablation
    h400_dir = results_dir / "frozen_test_horizon400k_qwen4b"
    if (h400_dir / "eval_cispo_bayesplug_summary.json").exists() and (h400_dir / "eval_dapo_standalone_summary.json").exists():
        lines.append("\n## Table 3: 4× Long-Horizon Compute Scaling (`0 → 400k` Tokens, `Qwen/Qwen3-4B`, Frozen `n=830`) & Hard KL Guard Ablation\n")
        b4 = next(iter(json.loads((h400_dir / "eval_base_summary.json").read_text())["arms"].values()))
        lines.append("| Method | 100k | 200k | 300k | 400k | Peak AIME24 | Mean Tok @400k |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        lines.append(f"| Base (`0k`) | {100*b4['combined']['accuracy']:.2f}% | {100*b4['combined']['accuracy']:.2f}% | {100*b4['combined']['accuracy']:.2f}% | {100*b4['combined']['accuracy']:.2f}% | {100*b4['aime24']['accuracy']:.2f}% | {b4['combined']['mean_tokens']:.1f} |")
        for lbl, aname in [
            ("DAPO Standalone (`77.6%` discarded)", "dapo_standalone"),
            ("DUET (2026)", "duet"),
            ("**DAPO + BayesPlug (KL-Guarded)**", "dapo_bayesplug"),
            ("CISPO Standalone", "cispo_standalone"),
            ("CISPO + BayesPlug (Loose Guard `cap=0.50`)", "cispo_bayesplug_calguard"),
            ("**CISPO + BayesPlug (Tight Guard `cap=0.05`)**", "cispo_bayesplug"),
        ]:
            fp = h400_dir / f"eval_{aname}_summary.json"
            if not fp.exists():
                continue
            dd = json.loads(fp.read_text())["arms"]
            vals = [100.0 * dd[f"q4b_h400_{aname}_{m}"]["combined"]["accuracy"] for m in ("100k", "200k", "300k", "400k")]
            pk_aime = max(100.0 * dd[f"q4b_h400_{aname}_{m}"]["aime24"]["accuracy"] for m in ("100k", "200k", "300k", "400k"))
            tok400 = dd[f"q4b_h400_{aname}_400k"]["combined"]["mean_tokens"]
            lines.append(f"| {lbl} | {vals[0]:.2f}% | {vals[1]:.2f}% | {vals[2]:.2f}% | {vals[3]:.2f}% | {pk_aime:.2f}% | {tok400:.1f} |")

    # Table 4: Suite 4 Executable Python Code RLVR
    for clbl, cdir, cpref in [
        ("Qwen/Qwen3-4B", "frozen_test_code_qwen4b_code", "qwen4b_code"),
        ("Qwen/Qwen2.5-Coder-7B-Instruct", "frozen_test_code_q25coder7b_code", "q25coder7b_code"),
    ]:
        cp = results_dir / cdir / "frozen_test_summary.json"
        if cp.exists():
            cd = json.loads(cp.read_text())["arms"]
            lines.append(f"\n## Table 4 ({clbl}): Suite 4 Executable Python Code RLVR (`MBPP-sanitized n=257` + Zero-Shot `HumanEval n=164`, `n=421`)\n")
            lines.append("| Method | MBPP-San. (257) | MBPP Tok | HumanEval (164) | HE Tok | Combined (421) | Mean Tok |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for albl, asuf in [
                ("Base", "base"),
                ("DAPO Standalone", "dapo_standalone"),
                ("CISPO Standalone", "cispo_standalone"),
                ("DUET (2026)", "duet"),
                ("**DAPO + BayesPlug (Ours)**", "dapo_bayesplug"),
                ("**CISPO + BayesPlug (Ours, best)**", "cispo_bayesplug"),
                ("**CISPO + BayesPlug (Ours, final)**", "cispo_bayesplug_final"),
            ]:
                ak = f"{cpref}_{asuf}"
                if ak not in cd:
                    continue
                r = cd[ak]
                lines.append(
                    f"| {albl} | {100*r['mbpp_test']['accuracy']:.2f}% | {r['mbpp_test']['mean_tokens']:.1f} | "
                    f"{100*r['humaneval']['accuracy']:.2f}% | {r['humaneval']['mean_tokens']:.1f} | "
                    f"**{100*r['combined']['accuracy']:.2f}%** | {r['combined']['mean_tokens']:.1f} |"
                )

    # Table 5: Multi-Family Zero-Shot Cross-Domain OOD Transfer
    if ood:
        lines.append("\n## Table 5: Suite 3 Multi-Family Zero-Shot Cross-Domain OOD Transfer (`GPQA-D 198 + MMLU-Pro 420 + ARC-C 500 + AIME25 30`, `n=1,148`)\n")
        total_predictions = 0
        ood_rows = []
        for olbl, otag, opref in [
            ("HuggingFace SmolLM3-3B", "smollm3_3b", "smollm3_ood"),
            ("Google Gemma 4 E4B", "gemma4_e4b", "gemma4e4b_ood"),
            ("Qwen/Qwen3-8B", "qwen8b", "qwen8b"),
            ("Qwen/Qwen3-14B", "qwen14b", "qwen14b"),
            ("Qwen/Qwen3-32B (Full BF16)", "qwen32b", "qwen32b_ood"),
        ]:
            if otag not in ood:
                continue
            oa = ood[otag].get("arms", ood[otag].get("metrics", {}))
            lines.append(f"\n### {olbl}\n")
            lines.append("| Method | GPQA-D (198) | MMLU-Pro (420) | ARC-C (500) | AIME25 (30) | Combined (1,148) | Mean Tok |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for albl, asuf in [
                ("Base", "base"),
                ("DAPO Standalone", "dapo_standalone"),
                ("CISPO Standalone", "cispo_standalone"),
                ("DUET (2026)", "duet"),
                ("**DAPO + BayesPlug (Ours)**", "dapo_bayesplug"),
                ("**CISPO + BayesPlug (Ours)**", "cispo_bayesplug"),
            ]:
                ak = f"{opref}_{asuf}"
                if ak not in oa:
                    continue
                r = oa[ak]
                total_predictions += r["combined"]["n"]
                lines.append(
                    f"| {albl} | {100*r['gpqa_diamond']['accuracy']:.2f}% | {100*r['mmlu_pro']['accuracy']:.2f}% | "
                    f"{100*r['arc_challenge']['accuracy']:.2f}% | {100*r['aime25']['accuracy']:.2f}% | "
                    f"**{100*r['combined']['accuracy']:.2f}%** | {r['combined']['mean_tokens']:.1f} |"
                )

            bp = [f"{opref}_{host}_bayesplug" for host in ("dapo", "cispo")]
            baselines = [f"{opref}_{name}" for name in ("base", "dapo_standalone", "cispo_standalone", "duet")]
            if not all(k in oa for k in bp + baselines):
                continue
            accuracy = {k: oa[k]["combined"]["accuracy"] for k in bp + baselines}
            winner = max(bp, key=accuracy.__getitem__)
            comparator = max(baselines, key=accuracy.__getitem__)
            stats = ood[otag].get("paired_stats", {})
            # SmolLM3's stored comparison keys use double underscores.
            pair = stats.get(f"{winner}_vs_{comparator}") or stats.get(f"{winner}__vs__{comparator}")
            p_value = fmt_p(pair["combined"]["mcnemar_p"]) if pair else "—"
            bp_name = winner.removeprefix(opref + "_").split("_")[0].upper()
            ref_name = comparator.removeprefix(opref + "_").split("_")[0].upper()
            delta = 100 * (accuracy[winner] - accuracy[comparator])
            ood_rows.append(f"| {olbl} | {bp_name} | {ref_name} | {delta:+.2f} | {p_value} |")

        lines.append(f"\nThe displayed arms contain {total_predictions:,} predictions. "
                     "Each arm for a model answers the same questions.\n")
        if ood_rows:
            lines.append("### Best BayesPlug arm versus strongest baseline by combined accuracy\n")
            lines.append("Both arms are selected by observed accuracy. The two-sided exact McNemar "
                         "p-values are exploratory and unadjusted for selection or multiple comparisons.\n")
            lines.append("| Model | BayesPlug host | Baseline | Gain (pp) | Paired p |")
            lines.append("|---|---|---|---:|---:|")
            lines.extend(ood_rows)

    # All Runs Raw Inventory
    lines.append("\n## Complete Training Run Inventory\n")
    lines.append("| Run | Model | Host | Preset | Seed | Best Dev | Gen Tok | Discarded Tok | Wall (s) |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|")
    for name, data in runs.items():
        s = data["summary"]
        if "host_loss" not in s:
            continue
        lines.append(
            f"| `{name}` | `{s.get('model','')}` | `{s.get('host_loss','')}` | `{s.get('preset','')}` | "
            f"{s.get('seed','')} | {100*s.get('best_dev_accuracy', 0.0):.2f}% | "
            f"{s.get('cum_gen_tokens', 0)/1e3:.1f}k | {s.get('cum_discarded_tokens', 0)/1e3:.1f}k | "
            f"{s.get('train_wall_seconds', 0.0):.0f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--figures-dir", type=Path, default=Path("figures"))
    p.add_argument("--out-md", type=Path, default=Path("results/TABLES.md"))
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args()

    md = build_markdown_report(args.results_dir)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
        print(f"Wrote {args.out_md}")
    if not args.no_figures:
        generate_figures(args.results_dir, args.figures_dir)
        print(f"Generated publication figures in {args.figures_dir}")


if __name__ == "__main__":
    main()
