"""Native DSPy / GEPA Portfolio Router (`CBRRModule`) & Local Reflective GEPA Engine.

Stacks CBRR-Plug directly onto the Pareto frontier returned by:
  - `dspy.GEPA.compile(...)` (preserves ALL Pareto specialist prompts instead of
    discarding them to deploy a single global prompt!), OR
  - `gepa-ai/gepa` candidate pools, OR
  - Any custom prompt/policy portfolio (e.g., direct_answer + CoT + GEPA specialists
    + RLVR-trained LoRA policy for the unifying `GEPA -> RLVR+BayesPlug -> CBRR` bridge!).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from bayes_plug.cbrr import CBRRRouter, CandidateCalibrationRow
from bayes_plug.config import CBRRConfig


@dataclass
class GEPACandidate:
    name: str
    instruction: str
    parent: str | None = None
    generation: int = 0
    val_score: float = 0.0
    mean_tokens: float = 0.0
    per_example_correct: dict[str, bool] | None = None


def extract_pareto_frontier(candidates: Sequence[GEPACandidate]) -> list[GEPACandidate]:
    """Extract the non-dominated Pareto set across per-example wins & token efficiency.

    A candidate is retained on the GEPA Pareto frontier if it achieves the best
    score on at least one validation example/task subset OR is non-dominated in
    (overall accuracy, -mean_tokens).
    """
    if not candidates:
        return []
    frontier_names: set[str] = set()

    # 1. Per-example Pareto winners (GEPA's core diversity mechanism!)
    all_eids: set[str] = set()
    for c in candidates:
        if c.per_example_correct:
            all_eids.update(c.per_example_correct.keys())

    for eid in all_eids:
        winners = [c for c in candidates if c.per_example_correct and c.per_example_correct.get(eid, False)]
        if winners:
            # Prefer shortest winning candidate for this example
            best = min(winners, key=lambda c: (c.mean_tokens, -c.val_score, c.name))
            frontier_names.add(best.name)

    # 2. Global (accuracy, -tokens) Pareto frontier
    for c in candidates:
        dominated = False
        for other in candidates:
            if other.name == c.name:
                continue
            if (
                other.val_score >= c.val_score
                and other.mean_tokens <= c.mean_tokens
                and (other.val_score > c.val_score or other.mean_tokens < c.mean_tokens)
            ):
                dominated = True
                break
        if not dominated:
            frontier_names.add(c.name)

    return [c for c in candidates if c.name in frontier_names]


class CBRRModule:
    """Drop-in risk-controlled router wrapping a DSPy / GEPA candidate portfolio.

    Works with native `dspy.Module` predictors OR plain callable LLM evaluators.
    """

    def __init__(
        self,
        candidates: Mapping[str, Any],
        config: CBRRConfig | None = None,
    ) -> None:
        self.config = config or CBRRConfig()
        if self.config.anchor_name not in candidates:
            raise ValueError(f"Anchor '{self.config.anchor_name}' must be in candidates")
        self.candidates = dict(candidates)
        self.router = CBRRRouter(self.config)
        self._fitted = False

    def calibrate(
        self,
        calibration_by_arm: Mapping[str, Sequence[CandidateCalibrationRow]],
    ) -> "CBRRModule":
        self.router.fit(calibration_by_arm, arm_payloads=self.candidates)
        self._fitted = True
        return self

    def select(
        self,
        prompt_text: str,
        task_id: str | None = None,
        embedding: Sequence[float] | None = None,
    ) -> tuple[str, Any]:
        if not self._fitted:
            return self.config.anchor_name, self.candidates[self.config.anchor_name]
        return self.router.route_payload(prompt_text, task_id=task_id, embedding=embedding)

    def __call__(
        self,
        prompt_text: str,
        task_id: str | None = None,
        embedding: Sequence[float] | None = None,
        **kwargs: Any,
    ) -> Any:
        arm_name, candidate = self.select(prompt_text, task_id=task_id, embedding=embedding)
        if callable(candidate):
            return candidate(prompt_text, **kwargs)
        return {"selected_arm": arm_name, "instruction": candidate}

    @classmethod
    def from_dspy_gepa_pool(
        cls,
        anchor_program: Any,
        gepa_pareto_programs: Mapping[str, Any],
        calibration_by_arm: Mapping[str, Sequence[CandidateCalibrationRow]],
        config: CBRRConfig | None = None,
    ) -> "CBRRModule":
        """Construct and calibrate a CBRRModule directly from a `dspy.GEPA` Pareto pool."""
        cfg = config or CBRRConfig()
        pool = {cfg.anchor_name: anchor_program, **dict(gepa_pareto_programs)}
        mod = cls(pool, config=cfg)
        return mod.calibrate(calibration_by_arm)
