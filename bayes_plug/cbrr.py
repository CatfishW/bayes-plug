"""CBRR-Plug: Conservative Bayesian Risk-Controlled Portfolio Router.

Stacks on top of ANY prompt or policy portfolio — especially the Pareto frontier
discovered by GEPA (dspy.GEPA / gepa-ai/gepa) plus a low-token direct_answer
anchor and/or an RLVR-trained policy.

Key upgrades over CBRR v1:
  1. Exact Paired Win/Loss Multinomial-Dirichlet Posterior over (both_ok, arm_only,
     anchor_only, both_fail) with hierarchical empirical-Bayes pooling across
     contexts — capturing paired correlation directly instead of independent
     marginals!
  2. Risk-Controlled Net-Utility Gate:
       Routes context c to candidate m ONLY IF:
         P( (p_arm - p_anchor) - lambda_tok * (L_arm - L_anchor)/1000 > 0 | D_cal ) >= 1 - alpha
       AND net paired wins >= min_net_wins.
  3. Task-ID-Free Generalization:
       Works seamlessly when `task_id` is known (BBH/BBEH/USR) AND when `task_id`
       is unavailable (MATH-500, GSM8K, open queries) by fitting deterministic
       spherical k-means clusters over zero-cost prompt features/embeddings on
       the calibration split only!
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from bayes_plug.config import CBRRConfig
from bayes_plug.features import extract_prompt_features


@dataclass
class CandidateCalibrationRow:
    example_id: str
    prompt_text: str
    correct: bool
    completion_tokens: int
    task_id: str | None = None
    embedding: Sequence[float] | None = None


@dataclass
class ContextRoutingDecision:
    context_id: str
    selected_arm: str
    n_cal: int
    anchor_acc: float
    selected_acc: float
    paired_wins: int
    paired_losses: int
    posterior_prob_gain: float
    expected_acc_gain: float
    expected_token_delta: float


class _SphericalKMeans:
    """Tiny dependency-free spherical k-means fitted strictly on calibration prompts."""

    def __init__(self, k: int = 6, seed: int = 42, iters: int = 25) -> None:
        self.k = max(1, int(k))
        self.seed = int(seed)
        self.iters = int(iters)
        self.centroids: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        Z = (X - self.mean) / self.std
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        return Z / np.maximum(norms, 1e-8)

    def fit(self, X: np.ndarray) -> "_SphericalKMeans":
        X = np.asarray(X, dtype=np.float64)
        self.mean = np.mean(X, axis=0)
        self.std = np.maximum(np.std(X, axis=0), 1e-4)
        Z = self._normalize(X)
        k_eff = min(self.k, len(Z))
        rng = np.random.default_rng(self.seed)

        # k-means++ style deterministic seeding
        chosen = [int(rng.integers(0, len(Z)))]
        for _ in range(1, k_eff):
            sims = Z @ Z[chosen].T
            dists = np.maximum(0.0, 1.0 - np.max(sims, axis=1))
            total = float(np.sum(dists))
            if total <= 1e-12:
                idx = int(rng.integers(0, len(Z)))
            else:
                idx = int(rng.choice(len(Z), p=dists / total))
            chosen.append(idx)
        centroids = Z[chosen].copy()

        for _ in range(self.iters):
            labels = np.argmax(Z @ centroids.T, axis=1)
            new_c = centroids.copy()
            for c in range(k_eff):
                pts = Z[labels == c]
                if len(pts) > 0:
                    mu = np.mean(pts, axis=0)
                    nrm = float(np.linalg.norm(mu))
                    if nrm > 1e-8:
                        new_c[c] = mu / nrm
            if np.allclose(new_c, centroids, atol=1e-6):
                break
            centroids = new_c
        self.centroids = centroids
        return self

    def predict_one(self, x: np.ndarray) -> int:
        assert self.centroids is not None
        z = self._normalize(np.asarray(x, dtype=np.float64).reshape(1, -1))
        return int(np.argmax(z @ self.centroids.T))

    def to_dict(self) -> dict:
        return {
            "k": self.k,
            "seed": self.seed,
            "centroids": None if self.centroids is None else self.centroids.tolist(),
            "mean": None if self.mean is None else self.mean.tolist(),
            "std": None if self.std is None else self.std.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "_SphericalKMeans":
        obj = cls(k=payload["k"], seed=payload["seed"])
        obj.centroids = None if payload["centroids"] is None else np.asarray(payload["centroids"], dtype=np.float64)
        obj.mean = None if payload["mean"] is None else np.asarray(payload["mean"], dtype=np.float64)
        obj.std = None if payload["std"] is None else np.asarray(payload["std"], dtype=np.float64)
        return obj


class CBRRRouter:
    """Conservative Bayesian Risk-Controlled Router over any candidate prompt/policy pool."""

    def __init__(self, config: CBRRConfig | None = None) -> None:
        self.config = config or CBRRConfig()
        self.arms: list[str] = []
        self.arm_payloads: dict[str, Any] = {}
        self.context_policy: dict[str, str] = {}
        self.decisions: dict[str, ContextRoutingDecision] = {}
        self.clusterer: _SphericalKMeans | None = None
        self.use_task_ids: bool = False
        self.default_arm: str = self.config.anchor_name

    def fit(
        self,
        calibration_by_arm: Mapping[str, Sequence[CandidateCalibrationRow]],
        arm_payloads: Mapping[str, Any] | None = None,
    ) -> "CBRRRouter":
        """Fit conservative paired Dirichlet-Multinomial routing policy on calibration data."""
        anchor = self.config.anchor_name
        if anchor not in calibration_by_arm:
            raise ValueError(f"Anchor arm '{anchor}' missing from calibration_by_arm")

        self.arms = list(calibration_by_arm.keys())
        self.arm_payloads = dict(arm_payloads or {})
        self.default_arm = anchor

        # Index rows by example_id across arms
        by_arm_id: dict[str, dict[str, CandidateCalibrationRow]] = {
            arm: {row.example_id: row for row in rows}
            for arm, rows in calibration_by_arm.items()
        }
        common_ids = sorted(set.intersection(*(set(m.keys()) for m in by_arm_id.values())))
        if not common_ids:
            raise ValueError("No overlapping calibration example_ids across arms")

        anchor_rows = by_arm_id[anchor]
        has_tasks = all(anchor_rows[eid].task_id is not None for eid in common_ids)
        unique_tasks = {anchor_rows[eid].task_id for eid in common_ids if anchor_rows[eid].task_id is not None}

        # Decide context representation: known task_id if multiple tasks exist AND have sufficient
        # per-task support (median >= 10), else unsupervised spherical k-means feature clusters
        context_of: dict[str, str] = {}
        task_counts = defaultdict(int)
        for eid in common_ids:
            if anchor_rows[eid].task_id is not None:
                task_counts[str(anchor_rows[eid].task_id)] += 1
        median_task_n = float(np.median(list(task_counts.values()))) if task_counts else 0.0
        if has_tasks and len(unique_tasks) > 1 and median_task_n >= 10.0:
            self.use_task_ids = True
            self.clusterer = None
            for eid in common_ids:
                context_of[eid] = str(anchor_rows[eid].task_id)
        elif self.config.use_cluster_routing and len(common_ids) >= max(4, self.config.num_clusters * 2):
            self.use_task_ids = False
            feats = np.stack(
                [
                    extract_prompt_features(
                        anchor_rows[eid].prompt_text,
                        extra_embedding=anchor_rows[eid].embedding,
                    )
                    for eid in common_ids
                ],
                axis=0,
            )
            self.clusterer = _SphericalKMeans(k=self.config.num_clusters, seed=self.config.seed).fit(feats)
            for eid, fvec in zip(common_ids, feats):
                context_of[eid] = f"cluster_{self.clusterer.predict_one(fvec)}"
        else:
            self.use_task_ids = False
            self.clusterer = None
            for eid in common_ids:
                context_of[eid] = "global"

        by_context: dict[str, list[str]] = defaultdict(list)
        for eid in common_ids:
            by_context[context_of[eid]].append(eid)

        # Compute global paired Dirichlet prior per arm (hierarchical empirical-Bayes shrinkage)
        global_paired: dict[str, np.ndarray] = {}
        for arm in self.arms:
            if arm == anchor:
                continue
            counts = np.zeros(4, dtype=np.float64)  # [both_ok, arm_win, anchor_win, both_fail]
            for eid in common_ids:
                a_ok = bool(by_arm_id[arm][eid].correct)
                b_ok = bool(anchor_rows[eid].correct)
                if a_ok and b_ok:
                    counts[0] += 1.0
                elif a_ok and not b_ok:
                    counts[1] += 1.0
                elif not a_ok and b_ok:
                    counts[2] += 1.0
                else:
                    counts[3] += 1.0
            # Mildly smoothed global paired proportions
            global_paired[arm] = (counts + 0.5) / (np.sum(counts) + 2.0)

        rng = np.random.default_rng(self.config.seed)
        self.context_policy = {}
        self.decisions = {}
        prior_m = self.config.prior_strength
        tok_weight = self.config.token_cost_weight

        for ctx, eids in sorted(by_context.items()):
            n_c = len(eids)
            anchor_acc = float(np.mean([anchor_rows[e].correct for e in eids]))
            anchor_toks = float(np.mean([anchor_rows[e].completion_tokens for e in eids]))

            best_arm = anchor
            best_utility = 0.0
            best_decision = ContextRoutingDecision(
                context_id=ctx,
                selected_arm=anchor,
                n_cal=n_c,
                anchor_acc=anchor_acc,
                selected_acc=anchor_acc,
                paired_wins=0,
                paired_losses=0,
                posterior_prob_gain=1.0,
                expected_acc_gain=0.0,
                expected_token_delta=0.0,
            )

            for arm in self.arms:
                if arm == anchor:
                    continue
                counts = np.zeros(4, dtype=np.float64)
                for e in eids:
                    a_ok = bool(by_arm_id[arm][e].correct)
                    b_ok = bool(anchor_rows[e].correct)
                    if a_ok and b_ok:
                        counts[0] += 1.0
                    elif a_ok and not b_ok:
                        counts[1] += 1.0
                    elif not a_ok and b_ok:
                        counts[2] += 1.0
                    else:
                        counts[3] += 1.0

                wins = int(counts[1])
                losses = int(counts[2])
                if wins - losses < self.config.min_net_wins:
                    continue

                arm_toks = float(np.mean([by_arm_id[arm][e].completion_tokens for e in eids]))
                tok_delta = arm_toks - anchor_toks
                cost_thresh = tok_weight * max(0.0, tok_delta) / 1000.0

                # Hierarchical paired Dirichlet posterior:
                # alpha_dir = counts + prior_m * global_paired[arm]
                alpha_dir = counts + prior_m * global_paired[arm]
                draws = rng.dirichlet(alpha_dir, size=self.config.mc_samples)
                # Paired accuracy gain = P(arm_win) - P(anchor_win) = draws[:, 1] - draws[:, 2]
                delta_acc = draws[:, 1] - draws[:, 2]
                net_util_draws = delta_acc - cost_thresh
                prob_positive = float(np.mean(net_util_draws > 0.0))
                exp_gain = float(np.mean(delta_acc))
                exp_util = float(np.mean(net_util_draws))

                if prob_positive >= (1.0 - self.config.risk_alpha) and exp_util > best_utility:
                    best_utility = exp_util
                    best_arm = arm
                    best_decision = ContextRoutingDecision(
                        context_id=ctx,
                        selected_arm=arm,
                        n_cal=n_c,
                        anchor_acc=anchor_acc,
                        selected_acc=float(np.mean([by_arm_id[arm][e].correct for e in eids])),
                        paired_wins=wins,
                        paired_losses=losses,
                        posterior_prob_gain=prob_positive,
                        expected_acc_gain=exp_gain,
                        expected_token_delta=tok_delta,
                    )

            self.context_policy[ctx] = best_arm
            self.decisions[ctx] = best_decision

        return self

    def route(
        self,
        prompt_text: str,
        task_id: str | None = None,
        embedding: Sequence[float] | None = None,
    ) -> str:
        """Select the risk-controlled arm for a single incoming query."""
        if self.use_task_ids and task_id is not None:
            return self.context_policy.get(str(task_id), self.default_arm)
        if self.clusterer is not None:
            feat = extract_prompt_features(prompt_text, extra_embedding=embedding)
            ctx = f"cluster_{self.clusterer.predict_one(feat)}"
            return self.context_policy.get(ctx, self.default_arm)
        return self.context_policy.get("global", self.default_arm)

    def route_payload(
        self,
        prompt_text: str,
        task_id: str | None = None,
        embedding: Sequence[float] | None = None,
    ) -> tuple[str, Any]:
        arm = self.route(prompt_text, task_id=task_id, embedding=embedding)
        return arm, self.arm_payloads.get(arm)

    def summary(self) -> dict[str, Any]:
        specialized = sum(1 for a in self.context_policy.values() if a != self.default_arm)
        return {
            "anchor": self.default_arm,
            "num_arms": len(self.arms),
            "num_contexts": len(self.context_policy),
            "specialized_contexts": specialized,
            "fallback_contexts": len(self.context_policy) - specialized,
            "use_task_ids": self.use_task_ids,
            "context_policy": dict(self.context_policy),
        }

    def save(self, path: Path) -> None:
        payload = {
            "config": {
                "anchor_name": self.config.anchor_name,
                "risk_alpha": self.config.risk_alpha,
                "min_net_wins": self.config.min_net_wins,
                "token_cost_weight": self.config.token_cost_weight,
                "prior_strength": self.config.prior_strength,
                "use_cluster_routing": self.config.use_cluster_routing,
                "num_clusters": self.config.num_clusters,
                "mc_samples": self.config.mc_samples,
                "seed": self.config.seed,
            },
            "arms": self.arms,
            "default_arm": self.default_arm,
            "use_task_ids": self.use_task_ids,
            "context_policy": self.context_policy,
            "clusterer": None if self.clusterer is None else self.clusterer.to_dict(),
            "decisions": {
                ctx: {
                    "selected_arm": d.selected_arm,
                    "n_cal": d.n_cal,
                    "anchor_acc": d.anchor_acc,
                    "selected_acc": d.selected_acc,
                    "paired_wins": d.paired_wins,
                    "paired_losses": d.paired_losses,
                    "posterior_prob_gain": d.posterior_prob_gain,
                    "expected_acc_gain": d.expected_acc_gain,
                    "expected_token_delta": d.expected_token_delta,
                }
                for ctx, d in self.decisions.items()
            },
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CBRRRouter":
        raw = json.loads(path.read_text(encoding="utf-8"))
        router = cls(CBRRConfig(**raw["config"]))
        router.arms = list(raw["arms"])
        router.default_arm = raw["default_arm"]
        router.use_task_ids = bool(raw["use_task_ids"])
        router.context_policy = dict(raw["context_policy"])
        router.clusterer = None if raw["clusterer"] is None else _SphericalKMeans.from_dict(raw["clusterer"])
        return router
