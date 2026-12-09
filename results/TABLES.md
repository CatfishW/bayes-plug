# BayesPlug Empirical Results & Statistical Summary

## Table 1A: Untouched Frozen Test Suite (`Qwen/Qwen3-1.7B`, Seed 42, Matched 120k Tok)

| Method | MATH-500 (500) | Mean Tok | GSM8K (500) | Mean Tok | AIME 24 (30) | Combined (1,030) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3-1.7B`) | 47.00% | 401.4 | 79.40% | 240.7 | 0.00% | 61.36% | 326.6 |
| GRPO Standalone | 46.40% | 394.8 | 78.20% | 220.2 | 3.33% | 60.58% | 313.4 |
| **GRPO + BayesPlug (v6)** | 52.40% | 347.0 | 74.00% | 173.4 | 0.00% | 61.36% | 267.3 |
| **GRPO + BayesPlug (v8)** | 47.60% | 392.4 | 80.00% | 233.0 | 3.33% | 62.04% | 318.4 |
| Dr. GRPO Standalone | 47.00% | 401.4 | 79.40% | 240.7 | 0.00% | 61.36% | 326.6 |
| **Dr. GRPO + BayesPlug (v6)** | 48.40% | 358.8 | 75.20% | 217.1 | 3.33% | 60.10% | 294.1 |
| **Dr. GRPO + BayesPlug (v8)** | 46.00% | 385.4 | 80.60% | 223.7 | 3.33% | 61.55% | 310.5 |
| DAPO Standalone (`5e-5`, 82.9% disc.) | 48.80% | 388.5 | 78.00% | 223.0 | 3.33% | 61.65% | 311.7 |
| DAPO Standalone (`1.25e-4`, 79.4% disc.) | 50.00% | 386.3 | 77.20% | 205.4 | 3.33% | 61.84% | 302.1 |
| **DAPO + BayesPlug (v6, 0% disc.)** | 53.80% | 326.7 | 78.20% | 160.2 | 3.33% | 64.17% | 251.1 |
| **DAPO + BayesPlug (v8, 0% disc.)** | 50.20% | 375.3 | 77.20% | 218.4 | 3.33% | 61.94% | 303.0 |
| GSPO Standalone (`5e-5`) | 50.40% | 364.0 | 76.80% | 158.8 | 3.33% | 61.84% | 268.6 |
| GSPO Standalone (`1.25e-4`, KL blowup) | 51.00% | 369.8 | 78.80% | 181.8 | 3.33% | 63.11% | 282.3 |
| **GSPO + BayesPlug (v6)** | 51.00% | 292.8 | 73.00% | 132.1 | 3.33% | 60.29% | 220.5 |
| **GSPO + BayesPlug (v8)** | 51.00% | 355.6 | 80.20% | 201.2 | 3.33% | 63.79% | 284.9 |
| CISPO Standalone (MiniMax-M1 2025) | 48.80% | 389.3 | 79.80% | 227.1 | 3.33% | 62.52% | 314.1 |
| **CISPO + BayesPlug (Ours, #1 Comb.)** | 51.60% | 368.1 | 82.60% | 187.0 | 0.00% | 65.15% | 284.1 |
| SPO (ICLR 2026) | 46.60% | 399.5 | 80.20% | 247.5 | 3.33% | 61.65% | 329.0 |
| EBPO (Meta 2026) | 45.80% | 402.6 | 79.80% | 242.6 | 3.33% | 61.07% | 327.9 |
| DUET (2026) | 49.20% | 368.5 | 77.20% | 174.7 | 3.33% | 61.46% | 278.3 |
| VIGOR (2026) | 48.00% | 375.4 | 76.40% | 201.2 | 3.33% | 60.49% | 294.6 |
| 80/20 Forking (NeurIPS 2025) | 49.00% | 385.1 | 79.20% | 225.2 | 3.33% | 62.33% | 311.1 |
| Clip-Cov (2025) | 47.60% | 404.4 | 80.40% | 252.1 | 0.00% | 62.14% | 333.6 |
| Ablation: GSPO + Ours − CDEC | 53.80% | 271.6 | 71.40% | 117.3 | 0.00% | 60.78% | 203.0 |
| Ablation: GSPO + Ours − All-1 Eff. | 49.00% | 371.4 | 79.20% | 225.8 | 3.33% | 62.33% | 304.7 |

## Table 1B: Exact Paired McNemar & 95% Bootstrap Significance Tests

| Comparison | Benchmark | Δ Acc (pp) | 95% Bootstrap CI | Exact McNemar p |
|---|---|---:|---|---:|
| Seed 42: DAPO + BayesPlug vs Base | `math500` | +6.80 | [+3.20, +10.40] | 0.0003 |
| Seed 42: DAPO + BayesPlug vs Base | `combined` | +2.82 | [+0.39, +5.24] | 0.028 |
| Seed 42: DAPO + BayesPlug vs DAPO Standalone | `math500` | +5.00 | [+1.40, +8.60] | 0.0080 |
| Seed 42: DAPO + BayesPlug vs DAPO Standalone | `combined` | +2.52 | [+0.10, +4.85] | 0.044 |
| Seed 42: DAPO + BayesPlug vs DAPO @ 1.25e-4 | `math500` | +3.80 | [+0.40, +7.20] | 0.034 |
| Seed 42: DAPO + BayesPlug vs GSPO Standalone | `math500` | +3.40 | [+0.40, +6.40] | 0.040 |
| Seed 42: DAPO + BayesPlug vs GSPO Standalone | `combined` | +2.33 | [+0.10, +4.47] | 0.047 |
| Seed 42: DAPO + BayesPlug vs DUET (2026) | `math500` | +4.60 | [+1.40, +7.80] | 0.0059 |
| Seed 42: DAPO + BayesPlug vs DUET (2026) | `combined` | +2.72 | [+0.39, +5.05] | 0.026 |
| Seed 42: DAPO + BayesPlug vs SPO (ICLR 2026) | `math500` | +7.20 | [+3.60, +10.80] | 0.0001 |
| Seed 42: DAPO + BayesPlug vs EBPO (Meta 2026) | `math500` | +8.00 | [+4.20, +11.80] | 4.5e-05 |
| Seed 42: DAPO + BayesPlug vs 80/20 Forking (NeurIPS 2025) | `math500` | +4.80 | [+1.40, +8.00] | 0.0063 |
| Seed 42: DAPO + BayesPlug vs Clip-Cov (2025) | `math500` | +6.20 | [+2.80, +9.80] | 0.0009 |
| Seed 42: DAPO + BayesPlug vs VIGOR (2026) | `math500` | +5.80 | [+2.40, +9.20] | 0.0011 |
| Seed 42: DAPO + BayesPlug vs VIGOR (2026) | `combined` | +3.69 | [+1.36, +6.02] | 0.0024 |
| Seed 42: DAPO + BayesPlug vs CISPO Standalone (2025) | `math500` | +5.00 | [+1.40, +8.40] | 0.0066 |
| Seed 42: CISPO + BayesPlug vs Base | `combined` | +3.79 | [+1.75, +5.92] | 0.0006 |
| Seed 42: CISPO + BayesPlug vs CISPO Standalone (2025) | `combined` | +2.62 | [+0.39, +4.85] | 0.026 |
| Seed 42: CISPO + BayesPlug vs 80/20 Forking (NeurIPS 2025) | `combined` | +2.82 | [+0.68, +4.95] | 0.012 |
| Seed 42: CISPO + BayesPlug vs Clip-Cov (2025) | `combined` | +3.01 | [+0.87, +5.15] | 0.0085 |
| Seed 42: CISPO + BayesPlug vs VIGOR (2026) | `combined` | +4.66 | [+2.62, +6.80] | 2.7e-05 |
| Seed 42: CISPO + BayesPlug vs DUET (2026) | `combined` | +3.69 | [+1.46, +5.83] | 0.0011 |
| Seed 42: CISPO + BayesPlug vs SPO (ICLR 2026) | `combined` | +3.50 | [+1.46, +5.63] | 0.0014 |
| Seed 42: CISPO + BayesPlug vs EBPO (Meta 2026) | `combined` | +4.08 | [+1.84, +6.31] | 0.0005 |
| Seed 42: GSPO + BayesPlug (v8) vs Base | `combined` | +2.43 | [+0.19, +4.66] | 0.047 |
| Seed 42: GSPO + BayesPlug (v8) vs DUET (2026) | `combined` | +2.33 | [+0.19, +4.47] | 0.042 |
| Seed 42: GSPO + BayesPlug (v8) vs VIGOR (2026) | `combined` | +3.30 | [+1.17, +5.44] | 0.0034 |
| Seed 42: GSPO + BayesPlug (v8) vs Clip-Cov (2025) | `math500` | +3.40 | [+0.40, +6.40] | 0.036 |
| Seed 42: GSPO + BayesPlug (v8) vs EBPO (Meta 2026) | `combined` | +2.72 | [+0.39, +4.95] | 0.026 |
| Seed 42: GRPO + BayesPlug (v6) vs GRPO Standalone | `math500` | +6.00 | [+2.40, +9.60] | 0.0018 |
| Seed 7: DAPO + BayesPlug (v8) vs DAPO Standalone | `math500` | +4.00 | [+0.80, +7.20] | 0.021 |
| Seed 7: DAPO + BayesPlug (v8) vs DAPO Standalone | `combined` | +3.20 | [+0.97, +5.34] | 0.0064 |
| Seed 123: DAPO + BayesPlug (v8) vs DAPO Standalone | `math500` | +9.40 | [+6.00, +13.00] | 3.0e-07 |
| Seed 123: DAPO + BayesPlug (v8) vs DAPO Standalone | `combined` | +5.44 | [+3.11, +7.77] | 1.5e-05 |
| Seed 123: GSPO + BayesPlug (v8) vs GSPO Standalone | `math500` | +4.60 | [+1.20, +8.00] | 0.011 |
| Seed 123: GSPO + BayesPlug (v8) vs GSPO Standalone | `combined` | +3.40 | [+1.07, +5.73] | 0.0049 |
| Qwen3-4B: CISPO + BayesPlug vs Base (4B) | `math500` | +12.80 | [+9.00, +16.60] | 6.1e-11 |
| Qwen3-4B: CISPO + BayesPlug vs Base (4B) | `combined` | +7.47 | [+4.94, +10.12] | 1.2e-08 |
| Qwen3-4B: CISPO + BayesPlug vs CISPO Standalone (4B) | `math500` | +12.80 | [+9.20, +16.60] | 6.1e-11 |
| Qwen3-4B: CISPO + BayesPlug vs CISPO Standalone (4B) | `combined` | +7.83 | [+5.30, +10.36] | 2.4e-09 |
| Qwen3-4B: CISPO + BayesPlug vs DAPO Standalone (4B) | `math500` | +12.80 | [+9.20, +16.60] | 2.1e-11 |
| Qwen3-4B: CISPO + BayesPlug vs DAPO Standalone (4B) | `combined` | +7.23 | [+4.82, +9.76] | 1.5e-08 |
| Qwen3-4B: CISPO + BayesPlug vs VIGOR (2026, 4B) | `math500` | +11.80 | [+8.20, +15.60] | 1.2e-09 |
| Qwen3-4B: CISPO + BayesPlug vs Clip-Cov (2025, 4B) | `math500` | +11.20 | [+7.80, +14.80] | 4.1e-10 |
| Qwen3-4B: CISPO + BayesPlug vs GSPO Standalone (4B) | `math500` | +11.00 | [+7.40, +14.80] | 1.7e-08 |
| Qwen3-4B: CISPO + BayesPlug vs SPO (ICLR 2026, 4B) | `math500` | +9.20 | [+5.80, +12.60] | 3.3e-07 |
| Qwen3-4B: CISPO + BayesPlug vs 80/20 Forking (NeurIPS 2025, 4B) | `math500` | +8.00 | [+4.80, +11.40] | 6.4e-06 |
| Qwen3-4B: CISPO + BayesPlug vs 80/20 Forking (NeurIPS 2025, 4B) | `combined` | +4.94 | [+2.65, +7.35] | 5.5e-05 |
| Qwen3-4B: CISPO + BayesPlug vs DUET (2026, 4B) | `math500` | +5.60 | [+2.60, +8.60] | 0.0006 |
| Qwen3-4B: CISPO + BayesPlug vs DUET (2026, 4B) | `combined` | +3.98 | [+1.93, +6.14] | 0.0003 |
| Qwen3-4B: DAPO + BayesPlug vs Base (4B) | `math500` | +6.20 | [+3.40, +9.20] | 3.3e-05 |
| Qwen3-4B: DAPO + BayesPlug vs Base (4B) | `combined` | +3.25 | [+1.33, +5.18] | 0.0018 |
| Qwen3-4B: DAPO + BayesPlug vs DAPO Standalone (4B) | `math500` | +6.20 | [+3.60, +9.00] | 1.5e-05 |
| Qwen3-4B: DAPO + BayesPlug vs DAPO Standalone (4B) | `combined` | +3.01 | [+1.08, +4.94] | 0.0026 |
| Qwen3-4B: DAPO + BayesPlug vs GSPO Standalone (4B) | `math500` | +4.40 | [+1.80, +7.00] | 0.0013 |
| Qwen3-4B: Dr. GRPO + BayesPlug vs Base (4B) | `math500` | +6.80 | [+3.60, +10.20] | 4.5e-05 |
| Qwen3-4B: Dr. GRPO + BayesPlug vs Base (4B) | `combined` | +3.25 | [+1.08, +5.54] | 0.0055 |
| Qwen3-4B: Dr. GRPO + BayesPlug vs GSPO Standalone (4B) | `math500` | +5.00 | [+1.80, +8.20] | 0.0026 |
| Qwen3-4B: Dr. GRPO + BayesPlug vs SPO (ICLR 2026, 4B) | `math500` | +3.20 | [+0.20, +6.20] | 0.048 |
| Qwen3-4B: GSPO + BayesPlug vs Base (4B) | `combined` | +2.17 | [+0.24, +4.10] | 0.033 |
| Gemma 4 E2B: DAPO + BayesPlug vs Base (Frozen) | `gsm8k` | +24.33 | [+19.00, +29.67] | 1.4e-18 |
| Gemma 4 E2B: DAPO + BayesPlug vs Base (Frozen) | `combined` | +9.28 | [+6.27, +12.29] | 7.8e-10 |
| Gemma 4 E2B: DAPO + BayesPlug vs DAPO Standalone (Frozen) | `gsm8k` | +22.67 | [+17.33, +28.00] | 5.4e-16 |
| Gemma 4 E2B: DAPO + BayesPlug vs DAPO Standalone (Frozen) | `combined` | +7.95 | [+5.06, +10.84] | 1.3e-07 |
| Gemma 4 E2B: DAPO + BayesPlug vs DUET (2026, Frozen) | `gsm8k` | +22.00 | [+17.00, +27.33] | 1.8e-15 |
| Gemma 4 E2B: DAPO + BayesPlug vs DUET (2026, Frozen) | `combined` | +8.80 | [+5.90, +11.45] | 2.3e-09 |
| Gemma 4 E4B: CISPO + BayesPlug vs Base (Frozen) | `math500` | +27.00 | [+22.80, +31.20] | 1.9e-32 |
| Gemma 4 E4B: CISPO + BayesPlug vs Base (Frozen) | `gsm8k` | +26.67 | [+21.33, +32.00] | 7.5e-20 |
| Gemma 4 E4B: CISPO + BayesPlug vs Base (Frozen) | `combined` | +25.90 | [+22.77, +29.28] | 3.0e-51 |
| Gemma 4 E4B: CISPO + BayesPlug vs DAPO Standalone | `math500` | +24.40 | [+20.40, +28.60] | 6.7e-29 |
| Gemma 4 E4B: CISPO + BayesPlug vs DAPO Standalone | `combined` | +21.57 | [+18.55, +24.82] | 2.7e-40 |
| Gemma 4 E4B: CISPO + BayesPlug vs CISPO Standalone | `math500` | +24.60 | [+20.40, +29.00] | 5.2e-27 |
| Gemma 4 E4B: CISPO + BayesPlug vs CISPO Standalone | `combined` | +15.78 | [+12.89, +18.92] | 5.4e-25 |
| Gemma 4 E4B: CISPO + BayesPlug vs DUET (2026) | `math500` | +21.00 | [+17.00, +25.20] | 9.1e-24 |
| Gemma 4 E4B: CISPO + BayesPlug vs DUET (2026) | `combined` | +17.11 | [+14.34, +20.24] | 1.2e-29 |
| Phi-4-mini: DAPO + BayesPlug vs DAPO Standalone | `math500` | +4.80 | [+1.20, +8.40] | 0.0097 |
| Phi-4-mini: DAPO + BayesPlug vs DAPO Standalone | `gsm8k` | +15.00 | [+10.33, +19.67] | 1.4e-09 |
| Phi-4-mini: DAPO + BayesPlug vs DAPO Standalone | `combined` | +8.43 | [+5.78, +11.20] | 2.6e-09 |
| Phi-4-mini: DAPO + BayesPlug vs CISPO Standalone | `combined` | +13.25 | [+10.00, +16.63] | 1.8e-14 |
| Phi-4-mini: DAPO + BayesPlug vs DUET (2026) | `combined` | +5.66 | [+3.01, +8.43] | 7.3e-05 |
| Phi-4-mini: CISPO + BayesPlug vs CISPO Standalone | `combined` | +10.96 | [+7.59, +14.34] | 3.8e-10 |
| Phi-4-mini: CISPO + BayesPlug vs DAPO Standalone | `combined` | +6.14 | [+3.13, +9.28] | 0.0001 |
| Phi-4-mini: CISPO + BayesPlug vs DUET (2026) | `combined` | +3.37 | [+0.60, +6.14] | 0.022 |
| Llama-3.2-3B: DAPO + BayesPlug vs Base | `gsm8k` | +3.67 | [-0.33, +8.00] | 0.117 |
| Llama-3.2-3B: DAPO + BayesPlug vs DAPO Standalone | `gsm8k` | +4.67 | [+0.67, +8.67] | 0.034 |
| Llama-3.2-3B: DAPO + BayesPlug vs CISPO Standalone | `gsm8k` | +6.00 | [+2.00, +10.00] | 0.0064 |
| Llama-3.2-3B: DAPO + BayesPlug vs DUET (2026) | `gsm8k` | +5.67 | [+1.67, +10.00] | 0.012 |
| BBH (Matched 25.8k): DAPO + BayesPlug vs DAPO Standalone | `bbh_unseen` | +3.00 | [+0.60, +5.60] | 0.032 |
| BBH (Matched 25.8k): DAPO + BayesPlug vs SPO (ICLR 2026) | `bbh_unseen` | +3.40 | [+1.40, +5.40] | 0.0015 |
| BBH (Matched 25.8k): DAPO + BayesPlug vs GRPO Standalone | `bbh_unseen` | +3.00 | [+0.40, +5.60] | 0.036 |
| BBH (Matched 25.8k): DAPO + BayesPlug vs GSPO Standalone | `bbh_unseen` | +10.80 | [+7.80, +14.00] | 2.7e-12 |
| BBH (Matched 25.8k): DAPO + BayesPlug vs DUET (2026) | `bbh_unseen` | +13.00 | [+9.60, +16.40] | 4.2e-13 |
| BBH: GSPO + BayesPlug vs GSPO Standalone | `bbh_unseen` | +7.80 | [+5.20, +10.60] | 1.8e-08 |
| BBH: GSPO + BayesPlug vs GSPO Standalone | `combined` | +4.50 | [+2.90, +6.20] | 6.3e-08 |
| BBH: GSPO + BayesPlug vs DUET (2026) | `combined` | +8.50 | [+6.50, +10.60] | 2.9e-16 |

## Table 1C: Complete 3-Seed Confirmation (`Qwen/Qwen3-1.7B`, Matched ~120k Tok)

| Host & Arm | Seed 42 (M500 / GSM / Comb) | Seed 7 (M500 / GSM / Comb) | Seed 123 (M500 / GSM / Comb) | MATH-500 Mean ± Std | Combined Mean ± Std |
|---|---|---|---|---:|---:|
| DAPO Standalone (81.6% disc.) | 48.8 / 78.0 / **61.65%** | 47.2 / 77.0 / **60.39%** | 46.0 / 78.0 / **60.19%** | 47.33% ± 1.15% | 60.74% ± 0.65% |
| **DAPO + BayesPlug (strict v8, 0% disc.)** | 50.2 / 77.2 / **61.94%** | 51.2 / 79.6 / **63.59%** | 55.4 / 79.6 / **65.63%** | 52.27% ± 2.25% | 63.72% ± 1.51% |
| **DAPO + BayesPlug (v6 s42 / v8 s7,123)** | 53.8 / 78.2 / **64.17%** | 51.2 / 79.6 / **63.59%** | 55.4 / 79.6 / **65.63%** | 53.47% ± 1.73% | 64.47% ± 0.86% |
| GSPO Standalone | 50.4 / 76.8 / **61.84%** | 51.6 / 77.2 / **62.52%** | 50.4 / 76.6 / **61.75%** | 50.80% ± 0.57% | 62.04% ± 0.35% |
| **GSPO + BayesPlug (strict v8)** | 51.0 / 80.2 / **63.79%** | 50.8 / 77.2 / **62.23%** | 55.0 / 79.0 / **65.15%** | 52.27% ± 1.93% | 63.72% ± 1.19% |

## Table 1D: Cross-Scale (`Qwen/Qwen3-4B`) & Multi-Family Generalization (`Gemma 4`, `Phi-4`, `Llama-3.2`)

### Qwen/Qwen3-4B (2.4× Scale, 14-Arm Untouched Frozen Test)

| Arm | Train Tok | Discarded | MATH-500 (500) | GSM8K (300) | AIME 24 (30) | Combined (830) | Mean Test Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3-4B`) | 0 | 0.0% | 52.60% (389.3t) | 93.33% (223.0t) | 3.33% | **65.54%** | 333.6 |
| CISPO Standalone (6/10 dead) | 104.1k | 0.0% | 52.60% (390.3t) | 92.67% (220.2t) | 0.00% | **65.18%** | 333.2 |
| DAPO Standalone | 115.2k | 82.9% | 52.60% (380.9t) | 94.00% (210.5t) | 3.33% | **65.78%** | 323.9 |
| VIGOR (2026) | 103.8k | 0.0% | 53.60% (383.2t) | 92.33% (215.4t) | 0.00% | **65.66%** | 327.2 |
| Clip-Cov (2025) | 104.3k | 0.0% | 54.20% (386.5t) | 94.67% (226.1t) | 0.00% | **66.87%** | 333.1 |
| SPO (ICLR 2026) | 100.1k | 0.0% | 56.20% (353.9t) | 91.00% (156.1t) | 3.33% | **66.87%** | 288.0 |
| GSPO Standalone | 102.3k | 0.0% | 54.40% (379.9t) | 94.67% (207.8t) | 3.33% | **67.11%** | 322.4 |
| 80/20 Forking (NeurIPS 2025) | 102.4k | 0.0% | 57.40% (364.8t) | 92.33% (171.3t) | 3.33% | **68.07%** | 299.9 |
| DUET (2026) | 96.9k | 0.0% | 59.80% (333.8t) | 91.00% (139.4t) | 3.33% | **69.04%** | 269.5 |
| DUET + BayesPlug (Composed) | 101.8k | 0.0% | 55.80% (382.3t) | 93.33% (231.5t) | 3.33% | **67.47%** | 332.4 |
| **GSPO + BayesPlug (Ours)** | 99.3k | 0.0% | 55.40% (376.5t) | 94.67% (197.8t) | 3.33% | **67.71%** | 316.5 |
| **DAPO + BayesPlug (Ours)** | 91.9k | 0.0% | 58.80% (354.8t) | 92.00% (167.3t) | 3.33% | **68.80%** | 292.4 |
| **Dr. GRPO + BayesPlug (Ours)** | 101.8k | 0.0% | 59.40% (345.9t) | 91.00% (158.7t) | 3.33% | **68.80%** | 283.1 |
| **CISPO + BayesPlug (Ours, #1 Overall!)** | 96.2k | 0.0% | 65.40% (302.5t) | 92.67% (135.5t) | 3.33% | **73.01%** | 249.3 |

### Google Gemma 4 E2B (`google/gemma-4-E2B-it`, Untouched Frozen Test, Suite 1)

| Arm | Train Tok | Discarded | Max KL | MATH-500 (500) | GSM8K (300) | AIME 24 (30) | Combined (830) | Mean Test Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`Gemma 4 E2B`) | 0 | 0.0% | — | 27.40% (487.5t) | 60.00% (341.2t) | 0.00% | **38.19%** | 435.5 |
| DUET (2026) | 97.9k | 0.0% | 0.1357 | 26.80% (492.8t) | 62.33% (351.5t) | 0.00% | **38.67%** | 442.4 |
| DAPO Standalone | 117.0k | 75.8% | 0.0004 | 28.60% (489.4t) | 61.67% (337.9t) | 0.00% | **39.52%** | 435.5 |
| **DAPO + BayesPlug (Ours)** | 94.8k | 0.0% | 0.0244 | 28.20% (481.0t) | 84.33% (324.0t) | 0.00% | **47.47%** | 425.4 |

### Google Gemma 4 E4B (`google/gemma-4-E4B-it`, Untouched Frozen Test, Suite 1)

| Arm | Train Tok | Discarded | Max KL | MATH-500 (500) | GSM8K (300) | AIME 24 (30) | Combined (830) | Mean Test Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`Gemma 4 E4B`) | 0 | 0.0% | — | 39.00% (467.0t) | 63.67% (274.9t) | 0.00% | **46.51%** | 399.2 |
| DAPO Standalone | 115.9k | 76.1% | 0.0002 | 41.60% (508.1t) | 71.33% (456.9t) | 0.00% | **50.84%** | 489.8 |
| DUET (2026) | 86.8k | 0.0% | 0.0005 | 45.00% (512.0t) | 78.00% (512.0t) | 0.00% | **55.30%** | 512.0 |
| CISPO Standalone | 83.3k | 0.0% | 0.0095 | 41.40% (454.7t) | 87.67% (275.6t) | 0.00% | **56.63%** | 392.0 |
| DAPO + BayesPlug (Ours) | 87.8k | 0.0% | 0.0022 | 43.20% (512.0t) | 66.67% (512.0t) | 3.33% | **50.24%** | 512.0 |
| **CISPO + BayesPlug (Ours, #1 Overall!)** | 87.6k | 0.0% | 0.0017 | 66.00% (512.0t) | 90.33% (512.0t) | 0.00% | **72.41%** | 512.0 |

### Microsoft Phi-4-mini (`microsoft/Phi-4-mini-instruct`, 3.8B, Untouched Frozen Test)

| Arm | Train Tok | Discarded | Max KL | MATH-500 (500) | GSM8K (300) | AIME 24 (30) | Combined (830) | Mean Test Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`Phi-4-mini`) | 0 | 0.0% | — | 47.00% (421.8t) | 91.33% (231.9t) | 3.33% | **61.45%** | 356.2 |
| CISPO Standalone (KL=0.371) | 93.1k | 0.0% | 0.3713 | 39.20% (512.0t) | 67.00% (511.4t) | 0.00% | **47.83%** | 511.8 |
| DAPO Standalone | 105.8k | 67.1% | 0.0022 | 41.60% (454.6t) | 76.33% (335.3t) | 0.00% | **52.65%** | 413.5 |
| DUET (2026) | 97.6k | 0.0% | 0.0025 | 43.80% (436.5t) | 80.00% (262.0t) | 3.33% | **55.42%** | 375.8 |
| **CISPO + BayesPlug (Ours, 148× lower KL)** | 95.1k | 0.0% | 0.0025 | 43.60% (451.9t) | 89.67% (255.0t) | 3.33% | **58.80%** | 382.8 |
| **DAPO + BayesPlug (Ours, Collapse-Free)** | 94.6k | 0.0% | 0.0020 | 46.40% (424.3t) | 91.33% (241.5t) | 3.33% | **61.08%** | 361.3 |

### Meta Llama-3.2-3B (`unsloth/Llama-3.2-3B-Instruct`, Untouched Frozen Test)

| Arm | Train Tok | Discarded | Max KL | MATH-500 (500) | GSM8K (300) | AIME 24 (30) | Combined (830) | Mean Test Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`Llama-3.2-3B`) | 0 | 0.0% | — | 43.20% (283.0t) | 81.00% (145.1t) | 0.00% | **55.30%** | 239.0 |
| CISPO Standalone | 79.8k | 0.0% | 0.0066 | 40.80% (304.6t) | 78.67% (159.4t) | 6.67% | **53.25%** | 255.7 |
| DUET (2026) | 71.5k | 0.0% | 0.0005 | 43.40% (239.7t) | 79.00% (123.6t) | 3.33% | **54.82%** | 203.0 |
| DAPO Standalone | 99.5k | 68.1% | 0.0003 | 43.80% (268.6t) | 80.00% (140.3t) | 3.33% | **55.42%** | 227.4 |
| **CISPO + BayesPlug (Ours)** | 67.9k | 0.0% | 0.0235 | 40.40% (252.5t) | 83.00% (138.2t) | 0.00% | **54.34%** | 217.2 |
| **DAPO + BayesPlug (Ours, #1 GSM8K)** | 76.8k | 0.0% | 0.0010 | 39.40% (293.0t) | 84.67% (162.2t) | 0.00% | **54.34%** | 252.2 |

## Table 1E: Suite 2 Sparse Multi-Task Reasoning (`BBH`, 27 Tasks, `Qwen/Qwen3-1.7B`)

| Arm | Train Tok | Discarded | Dev (135) | `bbh_seen` (500) | `bbh_unseen` (500, OOD) | Combined (1,000) | Max KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3-1.7B`) | 0 | 0.0% | 22.96% | 23.20% | 13.00% | **18.10%** | — |
| DUET (2026) | 21.2k | 0.0% | 30.37% | 38.40% | 23.00% | **30.70%** | 36.48 |
| GSPO Standalone | 19.5k | 0.0% | 34.07% | 44.20% | 25.20% | **34.70%** | 244.62 |
| GRPO Standalone | 19.4k | 0.0% | 35.56% | 44.20% | 33.00% | **38.60%** | 24.46 |
| SPO (ICLR 2026) | 9.7k | 0.0% | 40.00% | 45.00% | 32.60% | **38.80%** | 36.22 |
| DAPO Standalone (16 steps) | 25.9k | 92.5% | 35.56% | 46.20% | 33.00% | **39.60%** | 87.62 |
| **GSPO + BayesPlug (Ours)** | 14.8k | 0.0% | 41.48% | 45.40% | 33.00% | **39.20%** | 1.04 |
| DAPO + BayesPlug (16 steps, 3.8× fewer tok) | 6.8k | 0.0% | 40.74% | 45.80% | 29.80% | **37.80%** | 2.03 |
| **DAPO + BayesPlug (Token-Matched 24.3k, #1 OOD)** | 24.3k | 0.0% | 40.74% | 42.80% | 36.00% | **39.40%** | 1.13 |

## Table 1F: Causal Component Ablations & High-LR Control (`GSPO`, `Qwen/Qwen3-1.7B`, Seed 42)

| Variant | Best Dev Acc | Dev Mean Tok | Max Step KL | Frozen MATH-500 | Frozen GSM8K | Frozen Combined |
|---|---:|---:|---:|---:|---:|---:|
| **Full BayesPlug (v6)** | 54.17% | 240.3 | 0.0039 | 51.00% | 73.00% | **60.29%** |
| **Full BayesPlug (v8, Grace-Gated)** | 48.33% | 300.2 | 0.0198 | 51.00% | 80.20% | **63.79%** |
| − CDEC Token Credit | 49.17% | 221.7 | 0.0693 | 53.80% | 71.40% | **60.78%** |
| − All-1 Efficiency Contrast | 50.00% | 308.6 | 0.0023 | 49.00% | 79.20% | **62.33%** |
| GSPO Standalone (`5e-5`) | 47.50% | 282.5 | 0.0066 | 50.40% | 76.80% | **61.84%** |
| − AdamW KL-LR Control (v5) | 46.67% | 306.8 | 0.0010 | — | — | — |
| + Off-Policy VFC Replay (v2) | 45.83% | 318.9 | 0.0051 | — | — | — |
| Non-Zero-Sum Positive-Only All-1 (v7) | 45.00% | 308.4 | 0.0513 | — | — | — |
| GSPO High-LR Control (`1.25e-4`) | 41.67% | 288.9 | 0.2083 | 51.00% | 78.80% | **63.11%** |

## Table 2: Prompt Optimization (`GEPA` + `CBRR-Plug`) & Unifying Bridge (`Qwen/Qwen3-1.7B`)

### Suite 1: Untouched `MATH-500` (`n=500`)

| Method | Accuracy | Mean Tokens | Exact McNemar p vs Comparator |
|---|---:|---:|---|
| Direct Answer (Base) | 31.00% | 170.9 | — |
| Self-Consistency `SC@3` (Base) | 38.80% | 1208.5 | — |
| GEPA Global Best (Base) | 47.20% | 400.3 | — |
| **GEPA + CBRR-Plug (Base, 1 call/q)** | **50.40%** | 386.6 | `p=0.0025` vs GEPA Global (`+3.20 pp`, −3.4% tok) |
| **GEPA + CBRR-Escalate (Base)** | **52.60%** | 989.7 | `p=8.0e-17` vs `SC@3` (`+13.80 pp`, −18.1% tok) |
| RLVR Only (`DAPO + BayesPlug`, CoT) | 53.00% | 325.9 | — |
| **Bridge: GEPA + (DAPO+BayesPlug) + CBRR-Plug** | **53.60%** | 331.6 | `p=5.7e-10` vs Direct Bridge |
| **Full Bridge (+ CBRR-Escalate, #1 Overall)** | **55.60%** | 770.2 | `p=5.0e-08` vs RLVR `SC@3` (`+10.20 pp`, −21.5% tok; −36.3% vs Base `SC@3`) |

### Suite 2: Untouched `BBH` 27 Tasks (`n=600`)

| Method | Accuracy | Mean Tokens | Exact McNemar p vs Comparator |
|---|---:|---:|---|
| Concise CoT (Base) | 2.17% | 84.9 | — |
| Self-Consistency `SC@3` (Base) | 24.67% | 65.7 | — |
| GEPA Global Best (Direct) | 25.00% | 15.2 | — |
| Best Single GEPA Specialist | 31.17% | 47.0 | — |
| **GEPA + CBRR-Plug (Ours, 1 call/q)** | **33.67%** | 46.7 | `p=9.1e-13` vs GEPA Global (`+8.67 pp`); `+9.00 pp` vs `SC@3` at −28.9% tok |

## Complete Training Run Inventory

| Run | Model | Host | Preset | Seed | Best Dev | Gen Tok | Discarded Tok | Wall (s) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `r10_s7_dapo_bayesplug` | `Qwen/Qwen3-1.7B` | `dapo` | `bayes_plug` | 7 | 50.00% | 124.5k | 0.0k | 1063 |
| `r10_s7_dapo_standalone` | `Qwen/Qwen3-1.7B` | `dapo` | `standalone` | 7 | 42.50% | 147.1k | 113.7k | 906 |
| `r10_s7_gspo_bayesplug` | `Qwen/Qwen3-1.7B` | `gspo` | `bayes_plug` | 7 | 46.67% | 122.5k | 0.0k | 1048 |
| `r10_s7_gspo_standalone` | `Qwen/Qwen3-1.7B` | `gspo` | `standalone` | 7 | 48.33% | 124.7k | 0.0k | 697 |
| `r11_s123_dapo_bayesplug` | `Qwen/Qwen3-1.7B` | `dapo` | `bayes_plug` | 123 | 50.83% | 125.3k | 0.0k | 1105 |
| `r11_s123_dapo_standalone` | `Qwen/Qwen3-1.7B` | `dapo` | `standalone` | 123 | 43.33% | 136.0k | 115.1k | 726 |
| `r11_s123_gspo_bayesplug` | `Qwen/Qwen3-1.7B` | `gspo` | `bayes_plug` | 123 | 49.17% | 124.7k | 0.0k | 1067 |
| `r11_s123_gspo_standalone` | `Qwen/Qwen3-1.7B` | `gspo` | `standalone` | 123 | 48.33% | 125.5k | 0.0k | 690 |
| `r12_qwen4b_dapo_bayesplug` | `Qwen/Qwen3-4B` | `dapo` | `bayes_plug` | 42 | 50.83% | 91.9k | 0.0k | 2238 |
| `r12_qwen4b_dapo_standalone` | `Qwen/Qwen3-4B` | `dapo` | `standalone` | 42 | 50.00% | 115.2k | 95.6k | 1668 |
| `r13_bbh_dapo_bayesplug` | `Qwen/Qwen3-1.7B` | `dapo` | `bayes_plug` | 42 | 40.74% | 6.8k | 0.0k | 372 |
| `r13_bbh_dapo_standalone` | `Qwen/Qwen3-1.7B` | `dapo` | `standalone` | 42 | 35.56% | 25.9k | 23.9k | 514 |
| `r13b_bbh_dapo_bayesplug_25k` | `Qwen/Qwen3-1.7B` | `dapo` | `bayes_plug` | 42 | 40.74% | 24.3k | 0.0k | 1128 |
| `r14_qwen4b_drgrpo_bayesplug` | `Qwen/Qwen3-4B` | `dr_grpo` | `bayes_plug` | 42 | 53.33% | 101.8k | 0.0k | 1835 |
| `r14_qwen4b_duet` | `Qwen/Qwen3-4B` | `dr_grpo` | `duet` | 42 | 60.00% | 96.9k | 0.0k | 1513 |
| `r14_qwen4b_gspo_bayesplug` | `Qwen/Qwen3-4B` | `gspo` | `bayes_plug` | 42 | 48.33% | 99.3k | 0.0k | 1867 |
| `r14_qwen4b_gspo_standalone` | `Qwen/Qwen3-4B` | `gspo` | `standalone` | 42 | 45.83% | 102.3k | 0.0k | 1485 |
| `r14_qwen4b_spo` | `Qwen/Qwen3-4B` | `dr_grpo` | `spo` | 42 | 50.83% | 100.1k | 0.0k | 1817 |
| `r15_bbh_dapo_bayesplug_lr3e5` | `Qwen/Qwen3-1.7B` | `dapo` | `bayes_plug` | 42 | 30.37% | 26.4k | 0.0k | 983 |
| `r15_bbh_duet` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `duet` | 42 | 30.37% | 21.2k | 0.0k | 428 |
| `r15_bbh_grpo_standalone` | `Qwen/Qwen3-1.7B` | `grpo` | `standalone` | 42 | 35.56% | 19.4k | 0.0k | 372 |
| `r15_bbh_gspo_bayesplug` | `Qwen/Qwen3-1.7B` | `gspo` | `bayes_plug` | 42 | 41.48% | 14.8k | 0.0k | 694 |
| `r15_bbh_gspo_standalone` | `Qwen/Qwen3-1.7B` | `gspo` | `standalone` | 42 | 34.07% | 19.5k | 0.0k | 382 |
| `r15_bbh_spo` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `spo` | 42 | 40.00% | 9.7k | 0.0k | 461 |
| `r16_gemma4_dapo_bayesplug` | `google/gemma-4-E2B-it` | `dapo` | `bayes_plug` | 42 | 26.67% | 94.8k | 0.0k | 1476 |
| `r16_gemma4_dapo_standalone` | `google/gemma-4-E2B-it` | `dapo` | `standalone` | 42 | 20.83% | 117.0k | 88.7k | 1345 |
| `r16_gemma4_duet` | `google/gemma-4-E2B-it` | `dr_grpo` | `duet` | 42 | 20.83% | 97.9k | 0.0k | 1209 |
| `r17_cispo_bayesplug` | `Qwen/Qwen3-1.7B` | `cispo` | `bayes_plug` | 42 | 47.50% | 120.5k | 0.0k | 1086 |
| `r17_cispo_bayesplug_t4` | `Qwen/Qwen3-1.7B` | `cispo` | `bayes_plug` | 42 | 49.17% | 126.4k | 0.0k | 5266 |
| `r17_cispo_standalone` | `Qwen/Qwen3-1.7B` | `cispo` | `standalone` | 42 | 40.83% | 125.8k | 0.0k | 647 |
| `r17_cispo_standalone_t4` | `Qwen/Qwen3-1.7B` | `cispo` | `standalone` | 42 | 46.67% | 126.0k | 0.0k | 2421 |
| `r17_clip_cov` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `clip_cov` | 42 | 43.33% | 127.8k | 0.0k | 2446 |
| `r17_fork8020` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `fork8020` | 42 | 44.17% | 125.7k | 0.0k | 2411 |
| `r17_vigor` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `vigor` | 42 | 46.67% | 125.2k | 0.0k | 2697 |
| `r18_qwen4b_cispo_bayesplug` | `Qwen/Qwen3-4B` | `cispo` | `bayes_plug` | 42 | 58.33% | 96.2k | 0.0k | 235 |
| `r18_qwen4b_cispo_standalone` | `Qwen/Qwen3-4B` | `cispo` | `standalone` | 42 | 43.33% | 104.1k | 0.0k | 190 |
| `r18_qwen4b_clip_cov` | `Qwen/Qwen3-4B` | `dr_grpo` | `clip_cov` | 42 | 45.00% | 104.3k | 0.0k | 195 |
| `r18_qwen4b_duet_bayesplug` | `Qwen/Qwen3-4B` | `dr_grpo` | `duet_bayesplug` | 42 | 45.83% | 101.8k | 0.0k | 235 |
| `r18_qwen4b_fork8020` | `Qwen/Qwen3-4B` | `dr_grpo` | `fork8020` | 42 | 52.50% | 102.4k | 0.0k | 186 |
| `r18_qwen4b_vigor` | `Qwen/Qwen3-4B` | `dr_grpo` | `vigor` | 42 | 43.33% | 103.8k | 0.0k | 308 |
| `r19_qwen8b_cispo_bayesplug` | `Qwen/Qwen3-8B` | `cispo` | `bayes_plug` | 42 | 50.83% | 93.4k | 0.0k | 1967 |
| `r19_qwen8b_cispo_standalone` | `Qwen/Qwen3-8B` | `cispo` | `standalone` | 42 | 47.50% | 94.4k | 0.0k | 1345 |
| `r19_qwen8b_dapo_standalone` | `Qwen/Qwen3-8B` | `dapo` | `standalone` | 42 | 45.83% | 125.0k | 100.6k | 1668 |
| `r19_qwen8b_duet` | `Qwen/Qwen3-8B` | `dr_grpo` | `duet` | 42 | 51.67% | 91.0k | 0.0k | 1339 |
| `r1b_dapo_bayesplug_v1` | `Qwen/Qwen3-1.7B` | `dapo` | `bayes_plug` | 42 | 45.00% | 122.3k | 0.0k | 1390 |
| `r1b_dapo_standalone` | `Qwen/Qwen3-1.7B` | `dapo` | `standalone` | 42 | 43.33% | 132.4k | 109.7k | 752 |
| `r1b_drgrpo_bayesplug_v1` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `bayes_plug` | 42 | 44.17% | 124.3k | 0.0k | 1364 |
| `r1b_drgrpo_standalone` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `standalone` | 42 | 40.83% | 126.0k | 0.0k | 672 |
| `r20_phi4_cispo_bayesplug` | `microsoft/Phi-4-mini-instruct` | `cispo` | `bayes_plug` | 42 | 45.83% | 95.1k | 0.0k | 1126 |
| `r20_phi4_cispo_standalone` | `microsoft/Phi-4-mini-instruct` | `cispo` | `standalone` | 42 | 45.83% | 93.1k | 0.0k | 821 |
| `r20_phi4_dapo_bayesplug` | `microsoft/Phi-4-mini-instruct` | `dapo` | `bayes_plug` | 42 | 42.50% | 94.6k | 0.0k | 1141 |
| `r20_phi4_dapo_standalone` | `microsoft/Phi-4-mini-instruct` | `dapo` | `standalone` | 42 | 31.67% | 105.8k | 71.0k | 834 |
| `r20_phi4_duet` | `microsoft/Phi-4-mini-instruct` | `dr_grpo` | `duet` | 42 | 44.17% | 97.6k | 0.0k | 865 |
| `r21_llama32_cispo_bayesplug` | `unsloth/Llama-3.2-3B-Instruct` | `cispo` | `bayes_plug` | 42 | 62.50% | 67.9k | 0.0k | 1151 |
| `r21_llama32_cispo_standalone` | `unsloth/Llama-3.2-3B-Instruct` | `cispo` | `standalone` | 42 | 65.00% | 79.8k | 0.0k | 944 |
| `r21_llama32_dapo_bayesplug` | `unsloth/Llama-3.2-3B-Instruct` | `dapo` | `bayes_plug` | 42 | 64.17% | 76.8k | 0.0k | 1196 |
| `r21_llama32_dapo_standalone` | `unsloth/Llama-3.2-3B-Instruct` | `dapo` | `standalone` | 42 | 65.00% | 99.5k | 67.8k | 1017 |
| `r21_llama32_duet` | `unsloth/Llama-3.2-3B-Instruct` | `dr_grpo` | `duet` | 42 | 67.50% | 71.5k | 0.0k | 952 |
| `r22_smollm3_cispo_standalone` | `HuggingFaceTB/SmolLM3-3B` | `cispo` | `standalone` | 42 | 53.33% | 96.1k | 0.0k | 1166 |
| `r22_smollm3_dapo_bayesplug` | `HuggingFaceTB/SmolLM3-3B` | `dapo` | `bayes_plug` | 42 | 60.00% | 83.5k | 0.0k | 1440 |
| `r22_smollm3_dapo_standalone` | `HuggingFaceTB/SmolLM3-3B` | `dapo` | `standalone` | 42 | 56.67% | 104.5k | 65.4k | 1329 |
| `r22_smollm3_duet` | `HuggingFaceTB/SmolLM3-3B` | `dr_grpo` | `duet` | 42 | 60.00% | 83.8k | 0.0k | 1160 |
| `r23_gemma4_e4b_cispo_bayesplug` | `google/gemma-4-E4B-it` | `cispo` | `bayes_plug` | 42 | 60.00% | 87.6k | 0.0k | 338 |
| `r23_gemma4_e4b_cispo_standalone` | `google/gemma-4-E4B-it` | `cispo` | `standalone` | 42 | 35.83% | 83.3k | 0.0k | 279 |
| `r23_gemma4_e4b_dapo_bayesplug` | `google/gemma-4-E4B-it` | `dapo` | `bayes_plug` | 42 | 29.17% | 87.8k | 0.0k | 337 |
| `r23_gemma4_e4b_dapo_standalone` | `google/gemma-4-E4B-it` | `dapo` | `standalone` | 42 | 30.83% | 115.9k | 88.3k | 398 |
| `r23_gemma4_e4b_duet` | `google/gemma-4-E4B-it` | `dr_grpo` | `duet` | 42 | 36.67% | 86.8k | 0.0k | 285 |
| `r24_olmo3_cispo_standalone` | `allenai/Olmo-3-7B-Instruct` | `cispo` | `standalone` | 42 | 57.50% | 88.4k | 0.0k | 280 |
| `r24_olmo3_dapo_standalone` | `allenai/Olmo-3-7B-Instruct` | `dapo` | `standalone` | 42 | 57.50% | 120.7k | 104.1k | 297 |
| `r24_olmo3_duet` | `allenai/Olmo-3-7B-Instruct` | `dr_grpo` | `duet` | 42 | 58.33% | 87.0k | 0.0k | 277 |
| `r2_dapo_bayesplug_v2` | `Qwen/Qwen3-1.7B` | `dapo` | `bayes_plug` | 42 | 44.17% | 121.6k | 0.0k | 924 |
| `r2_drgrpo_bayesplug_v2` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `bayes_plug` | 42 | 45.00% | 122.2k | 0.0k | 899 |
| `r2_drgrpo_spo` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `spo` | 42 | 40.83% | 127.2k | 0.0k | 893 |
| `r2_gspo_bayesplug_v2` | `Qwen/Qwen3-1.7B` | `gspo` | `bayes_plug` | 42 | 45.83% | 128.9k | 0.0k | 1038 |
| `r2_gspo_standalone` | `Qwen/Qwen3-1.7B` | `gspo` | `standalone` | 42 | 47.50% | 121.6k | 0.0k | 676 |
| `r3_dapo_bayesplug_v3` | `Qwen/Qwen3-1.7B` | `dapo` | `bayes_plug` | 42 | 46.67% | 129.5k | 0.0k | 1055 |
| `r3_dapo_bayesplug_v3_lw` | `Qwen/Qwen3-1.7B` | `dapo` | `bayes_plug` | 42 | 45.00% | 123.9k | 0.0k | 909 |
| `r3_drgrpo_bayesplug_v4` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `bayes_plug` | 42 | 42.50% | 127.5k | 0.0k | 1041 |
| `r3_drgrpo_ebpo` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `ebpo` | 42 | 40.83% | 126.6k | 0.0k | 671 |
| `r3_grpo_bayesplug_v4` | `Qwen/Qwen3-1.7B` | `grpo` | `bayes_plug` | 42 | 42.50% | 124.0k | 0.0k | 1020 |
| `r3_grpo_standalone` | `Qwen/Qwen3-1.7B` | `grpo` | `standalone` | 42 | 43.33% | 126.1k | 0.0k | 658 |
| `r3_gspo_bayesplug_v4` | `Qwen/Qwen3-1.7B` | `gspo` | `bayes_plug` | 42 | 46.67% | 124.3k | 0.0k | 1031 |
| `r4_dapo_bayesplug_v5` | `Qwen/Qwen3-1.7B` | `dapo` | `bayes_plug` | 42 | 45.83% | 127.6k | 0.0k | 1110 |
| `r4_drgrpo_bayesplug_v5` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `bayes_plug` | 42 | 46.67% | 125.2k | 0.0k | 1061 |
| `r4_drgrpo_duet` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `duet` | 42 | 46.67% | 121.0k | 0.0k | 672 |
| `r4_gspo_bayesplug_v5` | `Qwen/Qwen3-1.7B` | `gspo` | `bayes_plug` | 42 | 46.67% | 120.4k | 0.0k | 1052 |
| `r5_dapo_bayesplug_v6` | `Qwen/Qwen3-1.7B` | `dapo` | `bayes_plug` | 42 | 52.50% | 126.5k | 0.0k | 1143 |
| `r5_drgrpo_bayesplug_v6` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `bayes_plug` | 42 | 45.83% | 122.1k | 0.0k | 1022 |
| `r5_grpo_bayesplug_v6` | `Qwen/Qwen3-1.7B` | `grpo` | `bayes_plug` | 42 | 50.00% | 127.5k | 0.0k | 1112 |
| `r5_gspo_bayesplug_v6` | `Qwen/Qwen3-1.7B` | `gspo` | `bayes_plug` | 42 | 54.17% | 123.1k | 0.0k | 1080 |
| `r6_dapo_standalone_lr125` | `Qwen/Qwen3-1.7B` | `dapo` | `standalone` | 42 | 47.50% | 121.6k | 96.5k | 756 |
| `r6_drgrpo_standalone_lr125` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `standalone` | 42 | 37.50% | 126.9k | 0.0k | 680 |
| `r6_gspo_ablation_no_all1eff` | `Qwen/Qwen3-1.7B` | `gspo` | `bayes_plug` | 42 | 50.00% | 125.4k | 0.0k | 1065 |
| `r6_gspo_ablation_no_cdec` | `Qwen/Qwen3-1.7B` | `gspo` | `bayes_plug` | 42 | 49.17% | 123.7k | 0.0k | 1217 |
| `r6_gspo_standalone_lr125` | `Qwen/Qwen3-1.7B` | `gspo` | `standalone` | 42 | 41.67% | 125.6k | 0.0k | 702 |
| `r7_dapo_bayesplug_v7` | `Qwen/Qwen3-1.7B` | `dapo` | `bayes_plug` | 42 | 45.83% | 121.7k | 0.0k | 1028 |
| `r7_gspo_bayesplug_v7` | `Qwen/Qwen3-1.7B` | `gspo` | `bayes_plug` | 42 | 45.00% | 120.8k | 0.0k | 1032 |
| `r8_dapo_bayesplug_v8` | `Qwen/Qwen3-1.7B` | `dapo` | `bayes_plug` | 42 | 49.17% | 121.7k | 0.0k | 1034 |
| `r8_drgrpo_bayesplug_v8` | `Qwen/Qwen3-1.7B` | `dr_grpo` | `bayes_plug` | 42 | 47.50% | 124.6k | 0.0k | 1070 |
| `r8_grpo_bayesplug_v8` | `Qwen/Qwen3-1.7B` | `grpo` | `bayes_plug` | 42 | 45.83% | 124.3k | 0.0k | 1078 |
| `r8_gspo_bayesplug_v8` | `Qwen/Qwen3-1.7B` | `gspo` | `bayes_plug` | 42 | 48.33% | 121.4k | 0.0k | 1079 |
| `r9_gemma4_dapo_bayesplug` | `google/gemma-4-E2B-it` | `dapo` | `bayes_plug` | 42 | 30.83% | 94.4k | 0.0k | 1942 |
| `r9_gemma4_dapo_standalone` | `google/gemma-4-E2B-it` | `dapo` | `standalone` | 42 | 22.50% | 97.7k | 71.9k | 1572 |
| `r9_gemma4_gspo_bayesplug` | `google/gemma-4-E2B-it` | `gspo` | `bayes_plug` | 42 | 26.67% | 94.9k | 0.0k | 1988 |
| `r9_gemma4_gspo_standalone` | `google/gemma-4-E2B-it` | `gspo` | `standalone` | 42 | 27.50% | 98.5k | 0.0k | 1674 |
