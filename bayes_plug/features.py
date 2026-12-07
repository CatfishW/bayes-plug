"""Zero-cost online prompt-feature Empirical-Bayes difficulty prior.

Extracts deterministic structural/lexical difficulty features from prompt text
(zero extra LLM forward passes; <0.1 ms per prompt on CPU) and fits an online
L2-regularized logistic regression predictor via damped Newton/IRLS steps.

This solves Epoch-1 / single-pass cold start on large RLVR datasets (e.g., MATH,
DAPO-Math-17K, GSM8K) where prompts may only be visited 1-2 times and have no
fine-grained homogeneous task IDs.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable, Sequence

import numpy as np


_MATH_OPS_RE = re.compile(r"[=+\-*/^<>]|\\frac|\\sqrt|\\sum|\\int|\\prod|\\binom|\\left|\\right")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_LATEX_RE = re.compile(r"\\[a-zA-Z]+|\$+")
_OPTION_RE = re.compile(r"(?:^|\s)(?:\([A-F]\)|[A-F]\.)\s")
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


def extract_prompt_features(
    text: str,
    hash_dim: int = 16,
    extra_embedding: Sequence[float] | None = None,
) -> np.ndarray:
    """Extract a normalized, fixed-length difficulty feature vector for a prompt.

    Zero LLM overhead: purely string/lexical statistics + signed feature hashing
    (plus optional external embedding if caller already computed one).
    """
    n_chars = max(1, len(text))
    words = _WORD_RE.findall(text.lower())
    n_words = max(1, len(words))
    n_lines = text.count("\n") + 1
    n_digits = sum(ch.isdigit() for ch in text)
    n_nums = len(_NUM_RE.findall(text))
    n_math_ops = len(_MATH_OPS_RE.findall(text))
    n_latex = len(_LATEX_RE.findall(text))
    n_options = len(_OPTION_RE.findall(text))
    n_qmarks = text.count("?")
    n_sentences = max(1, text.count(".") + text.count("?") + text.count("!"))
    avg_word_len = sum(len(w) for w in words) / n_words
    uniq_ratio = len(set(words)) / n_words

    # Structural indicators calibrated to ~O(1) scale
    struct = np.array(
        [
            1.0,  # bias intercept
            (math.log1p(n_chars) - 5.0) / 1.5,
            (math.log1p(n_words) - 3.5) / 1.5,
            (math.log1p(n_lines) - 1.0) / 1.2,
            min(3.0, n_digits / n_chars * 10.0),
            math.log1p(n_nums) / 2.5,
            math.log1p(n_math_ops) / 2.5,
            math.log1p(n_latex) / 2.5,
            1.0 if n_options >= 2 else 0.0,
            min(2.0, n_options / 4.0),
            min(2.0, n_qmarks / 2.0),
            (math.log1p(n_sentences) - 1.2) / 1.0,
            (avg_word_len - 4.5) / 2.0,
            uniq_ratio - 0.7,
            1.0 if ("prove" in text.lower() or "show that" in text.lower()) else 0.0,
            1.0 if ("probability" in text.lower() or "ways" in text.lower() or "combin" in text.lower()) else 0.0,
        ],
        dtype=np.float64,
    )

    # Signed hashing trick over lexical unigrams for lightweight topic/domain signal
    hashed = np.zeros(hash_dim, dtype=np.float64)
    if hash_dim > 0 and words:
        inv_norm = 1.0 / math.sqrt(len(words))
        for tok in words:
            if len(tok) < 3:
                continue
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % hash_dim
            sign = 1.0 if ((val >> 8) & 1) else -1.0
            hashed[bucket] += sign * inv_norm

    parts = [struct, hashed]
    if extra_embedding is not None:
        emb = np.asarray(extra_embedding, dtype=np.float64).ravel()
        norm = float(np.linalg.norm(emb))
        if norm > 1e-8:
            emb = emb / norm
        parts.append(emb)

    return np.concatenate(parts, axis=0)


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_clipped = np.clip(x, -12.0, 12.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


class OnlineFeaturePrior:
    """Online Empirical-Bayes logistic difficulty predictor + global overdispersion estimator.

    Maintains:
    - Running global success mean mu_global (with Beta(1, 1) smoothing)
    - Online L2-regularized logistic regression w over zero-cost prompt features,
      updated via damped Newton-IRLS with exponential forgetting so it tracks
      non-stationary policy improvements!
    - Online Empirical-Bayes prior strength m0 estimated from the observed
      between-prompt variance (method-of-moments Beta-Binomial overdispersion).
    """

    def __init__(
        self,
        l2_reg: float = 4.0,
        lr: float = 0.25,
        warmup_obs: int = 16,
        hash_dim: int = 16,
        default_m0: float = 2.0,
        m0_min: float = 0.5,
        m0_max: float = 8.0,
    ) -> None:
        self.l2_reg = float(l2_reg)
        self.lr = float(lr)
        self.warmup_obs = int(warmup_obs)
        self.hash_dim = int(hash_dim)
        self.default_m0 = float(default_m0)
        self.m0_min = float(m0_min)
        self.m0_max = float(m0_max)

        self.dim: int | None = None
        self.weights: np.ndarray | None = None
        self.hessian_diag: np.ndarray | None = None
        self.global_wins: float = 0.0
        self.global_losses: float = 0.0
        self.total_obs: int = 0

        # Empirical-Bayes residual variance tracker for estimating m0
        self._eb_num: float = 0.0
        self._eb_den: float = 0.0
        self._eb_groups: float = 0.0

    def _ensure_init(self, dim: int) -> None:
        if self.dim is None:
            self.dim = dim
            self.weights = np.zeros(dim, dtype=np.float64)
            self.hessian_diag = np.full(dim, self.l2_reg, dtype=np.float64)

    def global_mean(self) -> float:
        return (self.global_wins + 1.0) / (self.global_wins + self.global_losses + 2.0)

    def predict(self, features: np.ndarray) -> float:
        """Predict calibrated prior success probability mu_feat(x) in [0.03, 0.97]."""
        g_mean = self.global_mean()
        if self.weights is None or self.total_obs < self.warmup_obs:
            return float(np.clip(g_mean, 0.03, 0.97))
        raw = float(_sigmoid(float(np.dot(self.weights, features))))
        # Smooth blend from global mean to feature predictor as observations grow
        blend = min(1.0, (self.total_obs - self.warmup_obs) / max(1.0, float(self.warmup_obs * 2)))
        pred = (1.0 - blend) * g_mean + blend * raw
        return float(np.clip(pred, 0.03, 0.97))

    def estimated_prior_strength(self) -> float:
        """Method-of-moments Empirical-Bayes prior concentration m0 = E[p(1-p)] / Var(p - mu_feat).

        When feature predictions are accurate (low residual variance), m0 rises
        (stronger shrinkage toward prior). When prompts have high unexplained
        heterogeneity, m0 drops (faster adaptation to within-group LOO rollouts).
        """
        if self._eb_groups < 8.0 or self._eb_den <= 1e-6:
            return self.default_m0
        # Average unbiased excess squared error of the prior over binomial sampling noise
        excess_var = self._eb_num / self._eb_den
        mu = self.global_mean()
        expected_bern_var = max(0.02, mu * (1.0 - mu) - max(0.0, excess_var))
        if excess_var <= 1e-4:
            return self.m0_max
        m0_est = expected_bern_var / excess_var
        return float(np.clip(m0_est, self.m0_min, self.m0_max))

    def decay(self, gamma: float) -> None:
        """Apply non-stationary forgetting aligned with policy KL drift."""
        self.global_wins *= gamma
        self.global_losses *= gamma
        self._eb_num *= gamma
        self._eb_den *= gamma
        self._eb_groups *= gamma
        if self.hessian_diag is not None:
            # Softly relax Hessian curvature toward l2_reg so weights track policy drift
            self.hessian_diag = self.l2_reg + gamma * (self.hessian_diag - self.l2_reg)

    def update_batch(
        self,
        batch_features: Sequence[np.ndarray],
        batch_wins: Sequence[float],
        batch_totals: Sequence[float],
    ) -> None:
        """Update online logistic predictor + Empirical-Bayes overdispersion stats."""
        if not batch_features:
            return
        X = np.asarray(batch_features, dtype=np.float64)
        wins = np.asarray(batch_wins, dtype=np.float64)
        totals = np.asarray(batch_totals, dtype=np.float64)
        mask = totals > 0
        if not np.any(mask):
            return
        X = X[mask]
        wins = wins[mask]
        totals = totals[mask]

        self._ensure_init(X.shape[1])
        assert self.weights is not None and self.hessian_diag is not None

        # Pre-update predictions for unbiased Empirical-Bayes residual variance estimation
        preds_pre = np.array([self.predict(row) for row in X], dtype=np.float64)
        for p_hat, w_i, n_i in zip(preds_pre, wins, totals):
            if n_i >= 2.0:
                r_bar = w_i / n_i
                # Unbiased estimate of (p_i - p_hat)^2:
                # E[(r_bar - p_hat)^2] = (p_i - p_hat)^2 + p_i(1-p_i)/n_i
                # and E[r_bar(1-r_bar)/(n_i - 1)] = p_i(1-p_i)/n_i
                sample_var = r_bar * (1.0 - r_bar) / (n_i - 1.0)
                sq_err_unbiased = (r_bar - p_hat) ** 2 - sample_var
                self._eb_num += sq_err_unbiased
                self._eb_den += 1.0
                self._eb_groups += 1.0

        self.global_wins += float(np.sum(wins))
        self.global_losses += float(np.sum(totals - wins))
        self.total_obs += int(np.sum(totals))

        # 2 damped diagonal-Newton IRLS updates on the current batch
        reg_vec = np.full(self.dim, self.l2_reg, dtype=np.float64)
        reg_vec[0] = 0.25  # light regularization on intercept
        for _ in range(2):
            logits = X @ self.weights
            probs = _sigmoid(logits)
            # Gradient of negative log-likelihood + L2 penalty
            grad = X.T @ (totals * probs - wins) + reg_vec * self.weights
            # Diagonal Fisher information of batch
            batch_h = (X * X).T @ (totals * probs * (1.0 - probs))
            self.hessian_diag = np.maximum(reg_vec, 0.85 * self.hessian_diag + batch_h)
            step = grad / (self.hessian_diag + 1e-6)
            self.weights = self.weights - self.lr * np.clip(step, -2.0, 2.0)

    def to_dict(self) -> dict:
        return {
            "l2_reg": self.l2_reg,
            "lr": self.lr,
            "warmup_obs": self.warmup_obs,
            "hash_dim": self.hash_dim,
            "default_m0": self.default_m0,
            "m0_min": self.m0_min,
            "m0_max": self.m0_max,
            "dim": self.dim,
            "weights": None if self.weights is None else self.weights.tolist(),
            "hessian_diag": None if self.hessian_diag is None else self.hessian_diag.tolist(),
            "global_wins": self.global_wins,
            "global_losses": self.global_losses,
            "total_obs": self.total_obs,
            "eb_num": self._eb_num,
            "eb_den": self._eb_den,
            "eb_groups": self._eb_groups,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "OnlineFeaturePrior":
        obj = cls(
            l2_reg=payload["l2_reg"],
            lr=payload["lr"],
            warmup_obs=payload["warmup_obs"],
            hash_dim=payload["hash_dim"],
            default_m0=payload["default_m0"],
            m0_min=payload["m0_min"],
            m0_max=payload["m0_max"],
        )
        obj.dim = payload["dim"]
        obj.weights = None if payload["weights"] is None else np.asarray(payload["weights"], dtype=np.float64)
        obj.hessian_diag = (
            None if payload["hessian_diag"] is None else np.asarray(payload["hessian_diag"], dtype=np.float64)
        )
        obj.global_wins = float(payload["global_wins"])
        obj.global_losses = float(payload["global_losses"])
        obj.total_obs = int(payload["total_obs"])
        obj._eb_num = float(payload["eb_num"])
        obj._eb_den = float(payload["eb_den"])
        obj._eb_groups = float(payload["eb_groups"])
        return obj
