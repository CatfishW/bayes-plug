#!/usr/bin/env python3
"""Aggregate Colab campaign artifacts, run paired McNemar/bootstrap stats, and generate publication figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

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
        preds: dict[str, list[dict[str, Any]]] = {}
        for p_path in sorted(s_path.parent.glob("test_*_predictions.jsonl")):
            key = p_path.stem.replace("test_", "").replace("_predictions", "")
            preds[key] = load_jsonl(p_path)
        runs[name] = {"summary": summary, "metrics": metrics, "preds": preds}
    return runs


def print_summary_table(runs: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| Run | Model | Host | Preset | Seed | Best Dev | Test MATH-500 | Test GSM8K | Gen Tok | Discarded Tok | Wall (s) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, data in runs.items():
        s = data["summary"]
        if "host_loss" not in s:
            continue
        t = s.get("test", {})
        m500 = f"{100*t['math500']['accuracy']:.2f}%" if "math500" in t else "—"
        gsm = f"{100*t['gsm8k']['accuracy']:.2f}%" if "gsm8k" in t else "—"
        lines.append(
            f"| `{name}` | `{s.get('model','')}` | `{s.get('host_loss','')}` | `{s.get('preset','')}` | "
            f"{s.get('seed','')} | {100*s.get('best_dev_accuracy', 0.0):.2f}% | {m500} | {gsm} | "
            f"{s.get('cum_gen_tokens', 0)/1e3:.1f}k | {s.get('cum_discarded_tokens', 0)/1e3:.1f}k | "
            f"{s.get('train_wall_seconds', 0.0):.0f} |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--out-md", type=Path)
    args = p.parse_args()
    runs = load_runs(args.results_dir)
    md = print_summary_table(runs)
    print(md)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
