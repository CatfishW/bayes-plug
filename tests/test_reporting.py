"""Regression checks for the paper's cross-model comparisons."""
from pathlib import Path
from shutil import copyfile

from experiments.analyze_results import (
    CombinedScores,
    build_markdown_report,
    load_frozen_arms,
    math_comparisons,
    rank_summary,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"


def copy_summaries(target, pattern):
    for path in RESULTS.glob(f"{pattern}/frozen_test_summary.json"):
        folder = target / path.parent.name
        folder.mkdir()
        copyfile(path, folder / path.name)


def test_rankings_distinguish_base_models_and_ties():
    # Leading the other trained methods can still leave the base model ahead.
    scores = CombinedScores(63, 55, 57, 58, 62, 60)
    assert scores.rlvr_lead and not scores.overall_lead
    assert not scores._replace(duet=62).rlvr_lead
    assert not scores._replace(base=62).overall_lead
    assert scores._replace(base=61).overall_lead


def test_math_comparisons_require_complete_pairs():
    names = ["base", "dapo_standalone", "duet", "dapo_bayesplug"]
    arms = {f"gemma4_{arm}": {"combined": {"accuracy": acc}}
            for arm, acc in zip(names, [0.4, 0.5, 0.6, 0.7])}
    row = math_comparisons(arms)["Gemma4\nE2B"]
    assert row.pairs == [(70, 50)]
    assert row.overall_lead
    del arms["gemma4_duet"]
    assert not math_comparisons(arms)


def test_published_math_counts_from_frozen_summaries(tmp_path):
    copy_summaries(tmp_path, "frozen_test*")
    arms, _ = load_frozen_arms(tmp_path)
    models = math_comparisons(arms)
    assert {name for name, row in models.items() if not row.overall_lead} == {"Phi-4\n3.8B", "Llama3.2\n3B"}
    summary = rank_summary(list(models.values()))
    assert "19/23 host pairs improved across 12/12 models" in summary
    assert "11/12 among RLVR methods and 10/12 including base models" in summary


def test_zero_shot_report_from_summaries_only(tmp_path):
    copy_summaries(tmp_path, "frozen_test_ood_*")
    report = build_markdown_report(tmp_path)
    assert "34,440 predictions" in report
    # The two closest comparisons come from different paired-stat key formats.
    assert "SmolLM3-3B | CISPO | DUET | +0.26 | 0.884 |" in report
    assert "Qwen3-32B (Full BF16) | DAPO | CISPO | +0.78 | 0.356 |" in report
    assert "Qwen3-8B | DAPO | CISPO | +3.40 | 0.0010 |" in report
