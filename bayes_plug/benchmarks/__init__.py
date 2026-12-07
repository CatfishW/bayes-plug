"""Unified, leakage-free benchmarks and deterministic verifiers for BayesPlug."""
from bayes_plug.benchmarks.datasets import (
    BenchmarkExample,
    PROMPT_TEMPLATES,
    format_prompt,
    load_suite1_math,
    load_suite2_bbh,
)
from bayes_plug.benchmarks.grader import (
    extract_boxed,
    extract_final_answer,
    grade_answer,
    grade_math_answer,
    grade_reasoning_answer,
)

__all__ = [
    "BenchmarkExample",
    "PROMPT_TEMPLATES",
    "extract_boxed",
    "extract_final_answer",
    "format_prompt",
    "grade_answer",
    "grade_math_answer",
    "grade_reasoning_answer",
    "load_suite1_math",
    "load_suite2_bbh",
]
