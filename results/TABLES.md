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
| Qwen3-8B: DAPO + BayesPlug vs Base | `math500` | +15.00 | [+11.40, +18.80] | 7.5e-15 |
| Qwen3-8B: DAPO + BayesPlug vs Base | `combined` | +9.16 | [+6.62, +11.81] | 7.8e-12 |
| Qwen3-8B: DAPO + BayesPlug vs DAPO Standalone | `math500` | +14.80 | [+11.20, +18.60] | 2.8e-14 |
| Qwen3-8B: DAPO + BayesPlug vs DAPO Standalone | `combined` | +8.92 | [+6.39, +11.57] | 2.0e-11 |
| Qwen3-8B: DAPO + BayesPlug vs CISPO Standalone | `math500` | +8.40 | [+5.20, +11.80] | 4.3e-07 |
| Qwen3-8B: DAPO + BayesPlug vs CISPO Standalone | `combined` | +4.82 | [+2.65, +7.11] | 2.4e-05 |
| Qwen3-8B: DAPO + BayesPlug vs DUET (2026) | `math500` | +10.40 | [+7.00, +13.80] | 3.1e-09 |
| Qwen3-8B: DAPO + BayesPlug vs DUET (2026) | `combined` | +6.27 | [+3.98, +8.67] | 5.6e-07 |
| Qwen3-8B: CISPO + BayesPlug vs Base | `math500` | +6.60 | [+4.00, +9.40] | 5.6e-06 |
| Qwen3-8B: CISPO + BayesPlug vs Base | `combined` | +3.98 | [+1.81, +6.14] | 0.0004 |
| Qwen3-14B: CISPO + BayesPlug vs Base | `math500` | +11.40 | [+8.40, +14.60] | 4.5e-13 |
| Qwen3-14B: CISPO + BayesPlug vs Base | `combined` | +7.35 | [+5.18, +9.64] | 5.5e-11 |
| Qwen3-14B: CISPO + BayesPlug vs DAPO Standalone | `math500` | +7.60 | [+4.80, +10.40] | 2.6e-07 |
| Qwen3-14B: CISPO + BayesPlug vs DAPO Standalone | `combined` | +4.94 | [+2.89, +7.11] | 4.2e-06 |
| Qwen3-14B: CISPO + BayesPlug vs CISPO Standalone | `math500` | +7.20 | [+4.40, +10.20] | 1.2e-06 |
| Qwen3-14B: CISPO + BayesPlug vs CISPO Standalone | `combined` | +4.22 | [+2.17, +6.39] | 0.0001 |
| Qwen3-14B: CISPO + BayesPlug vs DUET (2026) | `math500` | +7.60 | [+4.60, +10.60] | 1.9e-06 |
| Qwen3-14B: CISPO + BayesPlug vs DUET (2026) | `combined` | +4.82 | [+2.65, +6.99] | 1.9e-05 |
| Qwen3-14B: DAPO + BayesPlug vs Base | `math500` | +4.80 | [+2.20, +7.40] | 0.0005 |
| Qwen3-14B: DAPO + BayesPlug vs Base | `combined` | +2.53 | [+0.60, +4.58] | 0.017 |
| OLMo-3-7B: CISPO + BayesPlug vs Base | `math500` | +5.00 | [+1.20, +8.80] | 0.013 |
| OLMo-3-7B: CISPO + BayesPlug vs Base | `combined` | +3.49 | [+0.84, +6.14] | 0.011 |
| OLMo-3-7B: CISPO + BayesPlug vs DAPO Standalone | `combined` | +2.53 | [-0.12, +5.06] | 0.066 |
| OLMo-3-7B: CISPO + BayesPlug vs CISPO Standalone | `combined` | +1.69 | [-0.36, +3.73] | 0.141 |
| OLMo-3-7B: CISPO + BayesPlug vs DUET (2026) | `combined` | +0.96 | [-1.57, +3.49] | 0.501 |
| OLMo-3-7B: DAPO + BayesPlug vs Base | `math500` | +4.60 | [+1.60, +7.60] | 0.0052 |
| OLMo-3-7B: DAPO + BayesPlug vs DAPO Standalone | `combined` | +1.57 | [-0.72, +3.73] | 0.198 |
| SmolLM3-3B: DAPO + BayesPlug vs Base | `math500` | +4.20 | [+0.80, +7.60] | 0.022 |
| SmolLM3-3B: DAPO + BayesPlug vs Base | `combined` | +3.61 | [+1.20, +6.02] | 0.0039 |
| SmolLM3-3B: DAPO + BayesPlug vs DAPO Standalone | `combined` | +2.65 | [+0.24, +5.06] | 0.037 |
| SmolLM3-3B: DAPO + BayesPlug vs CISPO Standalone | `gsm8k` | +6.33 | [+2.00, +10.67] | 0.0066 |
| SmolLM3-3B: DAPO + BayesPlug vs CISPO Standalone | `combined` | +3.13 | [+0.72, +5.54] | 0.015 |
| SmolLM3-3B: DAPO + BayesPlug vs DUET (2026) | `combined` | +1.45 | [-0.84, +3.73] | 0.266 |
| SmolLM3-3B: CISPO + BayesPlug vs CISPO Standalone | `combined` | +1.08 | [-1.33, +3.37] | 0.422 |
| Qwen2.5-3B: CISPO + BayesPlug vs Base | `math500` | +3.00 | [-0.80, +6.80] | 0.137 |
| Qwen2.5-3B: CISPO + BayesPlug vs Base | `combined` | +1.33 | [-1.45, +4.10] | 0.396 |
| Qwen2.5-3B: CISPO + BayesPlug vs DAPO Standalone | `math500` | +5.80 | [+2.20, +9.40] | 0.0035 |
| Qwen2.5-3B: CISPO + BayesPlug vs CISPO Standalone | `math500` | +3.60 | [+0.20, +7.00] | 0.050 |
| Qwen2.5-3B: CISPO + BayesPlug vs DUET (2026) | `combined` | +0.12 | [-2.41, +2.65] | 1.000 |
| Qwen2.5-3B: DAPO + BayesPlug vs DAPO Standalone | `math500` | +0.80 | [-2.80, +4.40] | 0.749 |
| Llama-3.2-3B: CISPO + BayesPlug (lr=2e-5) vs CISPO Standalone | `combined` | +1.08 | [-1.45, +3.49] | 0.444 |
| Llama-3.2-3B: CISPO + BayesPlug (lr=2e-5) vs CISPO + BP (lr=5e-5) | `math500` | +1.40 | [-2.80, +5.60] | 0.569 |
| Llama-3.2-3B: DAPO + BayesPlug (lr=2e-5) vs Base | `gsm8k` | -1.67 | [-5.33, +2.00] | 0.487 |
| BBH (Matched 25.8k): DAPO + BayesPlug vs DAPO Standalone | `bbh_unseen` | +3.00 | [+0.60, +5.60] | 0.032 |
| BBH (Matched 25.8k): DAPO + BayesPlug vs SPO (ICLR 2026) | `bbh_unseen` | +3.40 | [+1.40, +5.40] | 0.0015 |
| BBH (Matched 25.8k): DAPO + BayesPlug vs GRPO Standalone | `bbh_unseen` | +3.00 | [+0.40, +5.60] | 0.036 |
| BBH (Matched 25.8k): DAPO + BayesPlug vs GSPO Standalone | `bbh_unseen` | +10.80 | [+7.80, +14.00] | 2.7e-12 |
| BBH (Matched 25.8k): DAPO + BayesPlug vs DUET (2026) | `bbh_unseen` | +13.00 | [+9.60, +16.40] | 4.2e-13 |
| BBH: GSPO + BayesPlug vs GSPO Standalone | `bbh_unseen` | +7.80 | [+5.20, +10.60] | 1.8e-08 |
| BBH: GSPO + BayesPlug vs GSPO Standalone | `combined` | +4.50 | [+2.90, +6.20] | 6.3e-08 |
| BBH: GSPO + BayesPlug vs DUET (2026) | `combined` | +8.50 | [+6.50, +10.60] | 2.9e-16 |
| Qwen3-8B OOD: DAPO + BayesPlug vs Base | `gpqa_diamond` | +19.19 | [+13.13, +25.25] | 5.1e-09 |
| Qwen3-8B OOD: DAPO + BayesPlug vs Base | `mmlu_pro` | +10.24 | [+5.95, +14.52] | 4.3e-06 |
| Qwen3-8B OOD: DAPO + BayesPlug vs Base | `arc_challenge` | +2.60 | [+0.60, +4.80] | 0.024 |
| Qwen3-8B OOD: DAPO + BayesPlug vs Base | `combined` | +8.28 | [+6.18, +10.37] | 7.0e-14 |
| Qwen3-8B OOD: DAPO + BayesPlug vs DAPO Standalone | `gpqa_diamond` | +17.17 | [+11.11, +23.23] | 5.7e-08 |
| Qwen3-8B OOD: DAPO + BayesPlug vs DAPO Standalone | `mmlu_pro` | +7.62 | [+3.33, +12.14] | 0.0010 |
| Qwen3-8B OOD: DAPO + BayesPlug vs DAPO Standalone | `combined` | +6.36 | [+4.18, +8.45] | 9.7e-09 |
| Qwen3-8B OOD: DAPO + BayesPlug vs CISPO Standalone | `gpqa_diamond` | +10.10 | [+3.54, +16.67] | 0.0045 |
| Qwen3-8B OOD: DAPO + BayesPlug vs CISPO Standalone | `combined` | +3.40 | [+1.48, +5.40] | 0.0010 |
| Qwen3-8B OOD: DAPO + BayesPlug vs DUET (2026) | `gpqa_diamond` | +13.13 | [+7.07, +19.70] | 0.0002 |
| Qwen3-8B OOD: DAPO + BayesPlug vs DUET (2026) | `mmlu_pro` | +5.00 | [+0.95, +9.05] | 0.022 |
| Qwen3-8B OOD: DAPO + BayesPlug vs DUET (2026) | `combined` | +4.70 | [+2.61, +6.71] | 1.4e-05 |
| Qwen3-14B OOD: CISPO + BayesPlug vs Base | `gpqa_diamond` | +18.18 | [+11.62, +24.75] | 1.0e-07 |
| Qwen3-14B OOD: CISPO + BayesPlug vs Base | `combined` | +4.36 | [+2.61, +6.18] | 3.1e-06 |
| Qwen3-14B OOD: CISPO + BayesPlug vs DAPO Standalone | `gpqa_diamond` | +12.12 | [+6.57, +17.68] | 7.0e-05 |
| Qwen3-14B OOD: CISPO + BayesPlug vs DAPO Standalone | `combined` | +2.26 | [+0.61, +4.01] | 0.014 |
| Qwen3-14B OOD: CISPO + BayesPlug vs CISPO Standalone | `gpqa_diamond` | +14.14 | [+8.08, +20.20] | 1.5e-05 |
| Qwen3-14B OOD: CISPO + BayesPlug vs CISPO Standalone | `combined` | +2.87 | [+1.13, +4.70] | 0.0032 |
| Qwen3-14B OOD: CISPO + BayesPlug vs DUET (2026) | `gpqa_diamond` | +12.63 | [+6.57, +18.69] | 7.0e-05 |
| Qwen3-14B OOD: CISPO + BayesPlug vs DUET (2026) | `combined` | +2.96 | [+1.22, +4.79] | 0.0017 |
| Qwen3-14B OOD: DAPO + BayesPlug vs Base | `mmlu_pro` | +5.00 | [+1.90, +8.10] | 0.0038 |
| Qwen3-14B OOD: DAPO + BayesPlug vs Base | `combined` | +4.27 | [+2.61, +5.92] | 4.8e-07 |
| Qwen3-14B OOD: DAPO + BayesPlug vs DUET (2026) | `mmlu_pro` | +3.81 | [+0.48, +7.14] | 0.036 |
| Qwen3-14B OOD: DAPO + BayesPlug vs DUET (2026) | `combined` | +2.87 | [+1.22, +4.53] | 0.0009 |

## Table 1C: Complete 3-Seed Confirmation (`Qwen/Qwen3-1.7B`, Matched ~120k Tok)

| Host & Arm | Seed 42 (M500 / GSM / Comb) | Seed 7 (M500 / GSM / Comb) | Seed 123 (M500 / GSM / Comb) | MATH-500 Mean ± Std | Combined Mean ± Std |
|---|---|---|---|---:|---:|
| DAPO Standalone (81.6% disc.) | 48.8 / 78.0 / **61.65%** | 47.2 / 77.0 / **60.39%** | 46.0 / 78.0 / **60.19%** | 47.33% ± 1.15% | 60.74% ± 0.65% |
| **DAPO + BayesPlug (strict v8, 0% disc.)** | 50.2 / 77.2 / **61.94%** | 51.2 / 79.6 / **63.59%** | 55.4 / 79.6 / **65.63%** | 52.27% ± 2.25% | 63.72% ± 1.51% |
| **DAPO + BayesPlug (v6 s42 / v8 s7,123)** | 53.8 / 78.2 / **64.17%** | 51.2 / 79.6 / **63.59%** | 55.4 / 79.6 / **65.63%** | 53.47% ± 1.73% | 64.47% ± 0.86% |
| GSPO Standalone | 50.4 / 76.8 / **61.84%** | 51.6 / 77.2 / **62.52%** | 50.4 / 76.6 / **61.75%** | 50.80% ± 0.57% | 62.04% ± 0.35% |
| **GSPO + BayesPlug (strict v8)** | 51.0 / 80.2 / **63.79%** | 50.8 / 77.2 / **62.23%** | 55.0 / 79.0 / **65.15%** | 52.27% ± 1.93% | 63.72% ± 1.19% |

## Table 1D: Cross-Scale (`1.7B → 32B`) & 7-Family Generalization (12 Models)

19/23 host pairs improved across 12/12 models. The best BayesPlug arm ranked first on 11/12 among RLVR methods and 10/12 including base models.

Combined accuracy compares DAPO and CISPO with and without BayesPlug, plus DUET and Base. Gemma 4 E2B has only a DAPO pair. Llama uses the default learning rate. Ties do not count as wins.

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

### Qwen/Qwen3-8B (`Qwen/Qwen3-8B`, 4.7× Scale, Untouched Frozen Test)

| Arm | Train Tok | Discarded | Max KL | MATH-500 (500) | GSM8K (300) | AIME 24 (30) | Combined (830) | Mean Test Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3-8B`) | 0 | 0.0% | — | 51.40% (397.2t) | 91.67% (230.1t) | 3.33% | **64.22%** | 340.9 |
| DAPO Standalone | 108.9k | 77.6% | 0.0004 | 51.60% (395.6t) | 92.00% (226.1t) | 3.33% | **64.46%** | 338.5 |
| DUET (2026) | 99.2k | 0.0% | 0.0006 | 56.00% (375.9t) | 92.00% (197.5t) | 3.33% | **67.11%** | 316.3 |
| CISPO Standalone | 97.8k | 0.0% | 0.0009 | 58.00% (361.3t) | 92.67% (140.8t) | 3.33% | **68.55%** | 286.9 |
| CISPO + BayesPlug (Ours) | 94.4k | 0.0% | 0.0434 | 58.00% (370.2t) | 91.67% (183.6t) | 3.33% | **68.19%** | 307.7 |
| **DAPO + BayesPlug (Ours, #1 Overall!)** | 86.9k | 0.0% | 0.0104 | 66.40% (308.2t) | 91.67% (123.4t) | 6.67% | **73.37%** | 248.2 |

### Qwen/Qwen3-14B (`Qwen/Qwen3-14B`, 8.2× Scale, Untouched Frozen Test)

| Arm | Train Tok | Discarded | Max KL | MATH-500 (500) | GSM8K (300) | AIME 24 (30) | Combined (830) | Mean Test Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3-14B`) | 0 | 0.0% | — | 56.60% (379.6t) | 92.33% (185.4t) | 0.00% | **67.47%** | 314.2 |
| DAPO Standalone | 107.7k | 74.9% | 0.0004 | 60.40% (365.5t) | 92.33% (165.9t) | 3.33% | **69.88%** | 298.5 |
| DUET (2026) | 96.9k | 0.0% | 0.0004 | 60.40% (368.3t) | 92.67% (174.0t) | 3.33% | **70.00%** | 303.1 |
| CISPO Standalone | 95.9k | 0.0% | 0.0005 | 60.80% (368.6t) | 93.67% (183.1t) | 3.33% | **70.60%** | 306.5 |
| DAPO + BayesPlug (Ours) | 90.0k | 0.0% | 0.0030 | 61.40% (341.0t) | 91.33% (146.5t) | 0.00% | **70.00%** | 276.9 |
| **CISPO + BayesPlug (Ours, #1 All-Time!)** | 85.3k | 0.0% | 0.0401 | 68.00% (301.6t) | 93.00% (129.5t) | 6.67% | **74.82%** | 246.8 |

### Qwen/Qwen3-32B (`Qwen/Qwen3-32B`, 18.8× Scale, Full Native BF16, Untouched Frozen Test)

| Arm | Train Tok | Discarded | Max KL | MATH-500 (500) | GSM8K (300) | AIME 24 (30) | Combined (830) | Mean Test Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3-32B`) | 0 | 0.0% | — | 56.60% (379.6t) | 92.33% (187.8t) | 0.00% | **67.47%** | 315.1 |
| DAPO Standalone | 112.5k | 81.9% | 0.0005 | 55.20% (379.5t) | 93.67% (186.9t) | 3.33% | **67.23%** | 314.6 |
| CISPO Standalone | 96.7k | 0.0% | 0.0017 | 57.80% (374.2t) | 92.67% (163.8t) | 0.00% | **68.31%** | 303.1 |
| DUET (2026) | 90.2k | 0.0% | 0.0009 | 57.80% (378.4t) | 93.33% (186.3t) | 3.33% | **68.67%** | 313.7 |
| **DAPO + BayesPlug (Ours, #2)** | 96.8k | 0.0% | 0.0244 | 60.60% (358.2t) | 93.67% (152.5t) | 3.33% | **70.48%** | 289.3 |
| **CISPO + BayesPlug (Ours, #1 Overall!)** | 93.9k | 0.0% | 0.0325 | 63.40% (352.3t) | 96.67% (131.3t) | 3.33% | **73.25%** | 277.9 |

### AllenAI OLMo-3-7B (`allenai/Olmo-3-7B-Instruct`, Untouched Frozen Test)

| Arm | Train Tok | Discarded | Max KL | MATH-500 (500) | GSM8K (300) | AIME 24 (30) | Combined (830) | Mean Test Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`OLMo-3-7B`) | 0 | 0.0% | — | 59.00% (342.5t) | 90.00% (156.8t) | 3.33% | **68.19%** | 281.3 |
| DAPO Standalone | 125.2k | 74.8% | 0.0003 | 61.00% (328.0t) | 89.33% (148.0t) | 3.33% | **69.16%** | 269.3 |
| CISPO Standalone | 83.2k | 0.0% | 0.0006 | 61.40% (265.1t) | 91.00% (99.0t) | 3.33% | **70.00%** | 213.1 |
| DUET (2026) | 86.8k | 0.0% | 0.0003 | 62.20% (325.6t) | 91.67% (135.8t) | 3.33% | **70.72%** | 263.5 |
| DAPO + BayesPlug (Ours) | 78.1k | 0.0% | 0.0006 | 63.60% (278.2t) | 89.33% (122.2t) | 3.33% | **70.72%** | 229.5 |
| **CISPO + BayesPlug (Ours, #1 Overall!)** | 79.5k | 0.0% | 0.0100 | 64.00% (247.1t) | 90.67% (97.3t) | 10.00% | **71.69%** | 199.6 |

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
| CISPO + BayesPlug (lr=5e-5) | 67.9k | 0.0% | 0.0235 | 40.40% (252.5t) | 83.00% (138.2t) | 0.00% | **54.34%** | 217.2 |
| **DAPO + BayesPlug (lr=5e-5, #1 GSM8K)** | 76.8k | 0.0% | 0.0010 | 39.40% (293.0t) | 84.67% (162.2t) | 0.00% | **54.34%** | 252.2 |
| DAPO + BayesPlug (lr=2e-5 ablation) | 71.7k | 0.0% | 0.0004 | 41.80% (278.4t) | 79.33% (152.2t) | 6.67% | **54.10%** | 239.1 |
| **CISPO + BayesPlug (lr=2e-5 ablation, +1.08pp vs CISPO)** | 69.9k | 0.0% | 0.0003 | 41.80% (281.6t) | 80.33% (144.0t) | 3.33% | **54.34%** | 237.9 |

### HuggingFace SmolLM3-3B (`HuggingFaceTB/SmolLM3-3B`, Untouched Frozen Test)

| Arm | Train Tok | Discarded | Max KL | MATH-500 (500) | GSM8K (300) | AIME 24 (30) | Combined (830) | Mean Test Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`SmolLM3-3B`) | 0 | 0.0% | — | 56.20% (368.7t) | 85.67% (153.4t) | 0.00% | **64.82%** | 295.8 |
| DAPO Standalone | 117.4k | 71.5% | 0.0004 | 57.20% (368.4t) | 86.67% (151.7t) | 0.00% | **65.78%** | 294.7 |
| CISPO Standalone | 87.4k | 0.0% | 0.0011 | 58.80% (333.1t) | 82.00% (109.3t) | 6.67% | **65.30%** | 258.2 |
| DUET (2026) | 88.1k | 0.0% | 0.0007 | 60.00% (332.5t) | 85.00% (157.3t) | 3.33% | **66.99%** | 275.0 |
| CISPO + BayesPlug (Ours) | 72.4k | 0.0% | 0.0060 | 59.80% (330.4t) | 83.67% (141.3t) | 3.33% | **66.39%** | 267.5 |
| **DAPO + BayesPlug (Ours, #1 Overall!)** | 86.8k | 0.0% | 0.0047 | 60.40% (305.5t) | 88.33% (164.7t) | 3.33% | **68.43%** | 260.7 |

### Qwen2.5-3B (`Qwen/Qwen2.5-3B-Instruct`, Untouched Frozen Test)

| Arm | Train Tok | Discarded | Max KL | MATH-500 (500) | GSM8K (300) | AIME 24 (30) | Combined (830) | Mean Test Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen2.5-3B`) | 0 | 0.0% | — | 48.80% (412.6t) | 83.67% (237.0t) | 3.33% | **59.76%** | 352.3 |
| DAPO Standalone | 118.6k | 76.3% | 0.0039 | 46.00% (415.8t) | 85.33% (246.6t) | 3.33% | **58.67%** | 357.6 |
| CISPO Standalone | 78.8k | 0.0% | 0.0069 | 48.20% (365.0t) | 85.00% (165.8t) | 0.00% | **59.76%** | 297.9 |
| DUET (2026) | 97.4k | 0.0% | 0.0011 | 51.20% (371.3t) | 83.00% (180.0t) | 3.33% | **60.96%** | 306.1 |
| DAPO + BayesPlug (Ours) | 97.8k | 0.0% | 2.5825 | 46.80% (383.6t) | 82.00% (224.2t) | 0.00% | **57.83%** | 330.0 |
| **CISPO + BayesPlug (Ours, #1 Overall!)** | 91.8k | 0.0% | 0.0079 | 51.80% (327.3t) | 82.33% (188.2t) | 3.33% | **61.08%** | 281.9 |

### Long-CoT `AIME 2024 @ 2,048 Tokens` Evaluation

| Model | Arm | Solved / 30 | Accuracy | Mean Tokens |
|---|---|---:|---:|---:|
| `Qwen/Qwen3-8B` | `qwen8b_base` | 6/30 | 20.00% | 1793.5 |
| `Qwen/Qwen3-8B` | `qwen8b_dapo_standalone` | 5/30 | 16.67% | 1730.0 |
| `Qwen/Qwen3-8B` | `qwen8b_cispo_standalone` | 9/30 | 30.00% | 1489.8 |
| `Qwen/Qwen3-8B` | `qwen8b_duet` | 6/30 | 20.00% | 1616.4 |
| `Qwen/Qwen3-8B` | `qwen8b_dapo_bayesplug` | 8/30 | 26.67% | 1066.1 |
| `Qwen/Qwen3-8B` | `qwen8b_cispo_bayesplug` | 8/30 | 26.67% | 1506.3 |
| `Qwen/Qwen3-14B` | `qwen14b_base` | 6/30 | 20.00% | 1736.6 |
| `Qwen/Qwen3-14B` | `qwen14b_dapo_standalone` | 10/30 | 33.33% | 1661.3 |
| `Qwen/Qwen3-14B` | `qwen14b_cispo_standalone` | 5/30 | 16.67% | 1665.8 |
| `Qwen/Qwen3-14B` | `qwen14b_duet` | 10/30 | 33.33% | 1410.0 |
| `Qwen/Qwen3-14B` | `qwen14b_dapo_bayesplug` | 8/30 | 26.67% | 1509.1 |
| `Qwen/Qwen3-14B` | `qwen14b_cispo_bayesplug` | 8/30 | 26.67% | 1346.1 |

### Suite 4: Zero-Shot Cross-Domain OOD Transfer (`GPQA-Diamond`, 14-Discipline `MMLU-Pro`, `ARC-Challenge`, `AIME 2025 @ 2,048`, $n=1,148$)

| Model | Arm | `GPQA-Diamond` (198) | `MMLU-Pro` 14-Disc (420) | `ARC-Challenge` (500) | `AIME 2025` @2048 (30) | **Combined OOD (1,148)** | Mean Tok |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-8B` | `qwen8b_base` | 11.11% (492.4t) | 46.19% (382.0t) | 92.20% (189.9t) | 16.67% (1578.5t) | **59.41%** | 348.7 |
| `Qwen3-8B` | `qwen8b_dapo_standalone` | 13.13% (491.2t) | 48.81% (376.3t) | 93.60% (188.5t) | 16.67% (1603.2t) | **61.32%** | 346.4 |
| `Qwen3-8B` | `qwen8b_cispo_standalone` | 20.20% (474.8t) | 53.10% (316.6t) | 93.80% (125.8t) | 20.00% (1424.9t) | **64.29%** | 289.8 |
| `Qwen3-8B` | `qwen8b_duet` | 17.17% (482.8t) | 51.43% (344.4t) | 93.60% (154.7t) | 16.67% (1557.7t) | **62.98%** | 317.4 |
| `Qwen3-8B` | `qwen8b_dapo_bayesplug` | 30.30% (412.7t) | 56.43% (237.8t) | 94.80% (79.8t) | 20.00% (1068.3t) | **67.68%** | 220.9 |
| `Qwen3-8B` | `qwen8b_cispo_bayesplug` | 19.19% (469.4t) | 55.95% (321.2t) | 94.00% (129.8t) | 13.33% (1438.0t) | **65.07%** | 292.6 |
| `Qwen3-14B` | `qwen14b_base` | 14.65% (477.3t) | 54.76% (289.6t) | 95.80% (121.3t) | 20.00% (1653.1t) | **64.81%** | 284.3 |
| `Qwen3-14B` | `qwen14b_dapo_standalone` | 20.71% (464.6t) | 57.86% (268.9t) | 95.80% (108.1t) | 16.67% (1592.4t) | **66.90%** | 267.2 |
| `Qwen3-14B` | `qwen14b_cispo_standalone` | 18.69% (469.7t) | 57.62% (285.2t) | 95.60% (121.3t) | 13.33% (1558.1t) | **66.29%** | 278.9 |
| `Qwen3-14B` | `qwen14b_duet` | 20.20% (464.6t) | 55.95% (275.9t) | 95.80% (113.7t) | 20.00% (1471.1t) | **66.20%** | 269.1 |
| `Qwen3-14B` | `qwen14b_dapo_bayesplug` | 27.78% (416.4t) | 59.76% (219.3t) | 96.20% (80.1t) | 20.00% (1414.5t) | **69.08%** | 223.9 |
| `Qwen3-14B` | `qwen14b_cispo_bayesplug` | 32.83% (382.3t) | 58.10% (195.7t) | 95.80% (72.1t) | 20.00% (1374.1t) | **69.16%** | 204.8 |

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

## Table 3: 4× Long-Horizon Compute Scaling (`0 → 400k` Tokens, `Qwen/Qwen3-4B`, Frozen `n=830`) & Hard KL Guard Ablation

| Method | 100k | 200k | 300k | 400k | Peak AIME24 | Mean Tok @400k |
|---|---:|---:|---:|---:|---:|---:|
| Base (`0k`) | 65.90% | 65.90% | 65.90% | 65.90% | 3.33% | 333.4 |
| DAPO Standalone (`77.6%` discarded) | 66.39% | 66.87% | 68.43% | 68.43% | 3.33% | 293.8 |
| DUET (2026) | 69.28% | 72.65% | 71.08% | 71.45% | 3.33% | 278.7 |
| **DAPO + BayesPlug (KL-Guarded)** | 69.28% | 70.96% | 71.69% | 72.53% | 3.33% | 265.1 |
| CISPO Standalone | 70.36% | 73.61% | 72.89% | 75.66% | 6.67% | 168.0 |
| CISPO + BayesPlug (Loose Guard `cap=0.50`) | 72.77% | 73.49% | 72.17% | 73.01% | 3.33% | 262.0 |
| **CISPO + BayesPlug (Tight Guard `cap=0.05`)** | 72.41% | 74.34% | 74.46% | 74.22% | 13.33% | 236.2 |

## Table 4 (Qwen/Qwen3-4B): Suite 4 Executable Python Code RLVR (`MBPP-sanitized n=257` + Zero-Shot `HumanEval n=164`, `n=421`)

| Method | MBPP-San. (257) | MBPP Tok | HumanEval (164) | HE Tok | Combined (421) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|
| Base | 68.09% | 78.2 | 79.88% | 155.9 | **72.68%** | 108.5 |
| DAPO Standalone | 68.87% | 75.3 | 76.22% | 150.6 | **71.73%** | 104.6 |
| CISPO Standalone | 70.04% | 96.6 | 79.88% | 156.1 | **73.87%** | 119.8 |
| DUET (2026) | 68.87% | 68.8 | 81.10% | 149.2 | **73.63%** | 100.2 |
| **DAPO + BayesPlug (Ours)** | 73.93% | 62.7 | 79.27% | 137.2 | **76.01%** | 91.7 |
| **CISPO + BayesPlug (Ours, best)** | 70.82% | 65.7 | 79.27% | 140.3 | **74.11%** | 94.8 |
| **CISPO + BayesPlug (Ours, final)** | 73.54% | 56.6 | 77.44% | 134.3 | **75.06%** | 86.9 |

## Table 4 (Qwen/Qwen2.5-Coder-7B-Instruct): Suite 4 Executable Python Code RLVR (`MBPP-sanitized n=257` + Zero-Shot `HumanEval n=164`, `n=421`)

| Method | MBPP-San. (257) | MBPP Tok | HumanEval (164) | HE Tok | Combined (421) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|
| Base | 82.49% | 100.2 | 84.15% | 108.6 | **83.14%** | 103.4 |
| DAPO Standalone | 81.32% | 105.5 | 84.76% | 123.7 | **82.66%** | 112.6 |
| CISPO Standalone | 80.93% | 88.2 | 86.59% | 109.8 | **83.14%** | 96.6 |
| DUET (2026) | 82.10% | 82.5 | 86.59% | 110.3 | **83.85%** | 93.3 |
| **DAPO + BayesPlug (Ours)** | 79.38% | 115.0 | 84.15% | 116.6 | **81.24%** | 115.6 |
| **CISPO + BayesPlug (Ours, best)** | 82.49% | 80.6 | 85.37% | 117.5 | **83.61%** | 95.0 |

## Table 5: Suite 3 Multi-Family Zero-Shot Cross-Domain OOD Transfer (`GPQA-D 198 + MMLU-Pro 420 + ARC-C 500 + AIME25 30`, `n=1,148`)


### HuggingFace SmolLM3-3B

| Method | GPQA-D (198) | MMLU-Pro (420) | ARC-C (500) | AIME25 (30) | Combined (1,148) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|
| Base | 15.66% | 34.05% | 75.40% | 10.00% | **48.26%** | 269.4 |
| DAPO Standalone | 16.67% | 34.52% | 76.80% | 6.67% | **49.13%** | 238.5 |
| CISPO Standalone | 17.17% | 34.52% | 78.40% | 13.33% | **50.09%** | 267.8 |
| DUET (2026) | 16.67% | 37.86% | 78.40% | 13.33% | **51.22%** | 261.3 |
| **DAPO + BayesPlug (Ours)** | 24.24% | 34.76% | 68.20% | 10.00% | **46.86%** | 232.7 |
| **CISPO + BayesPlug (Ours)** | 21.21% | 37.86% | 77.60% | 6.67% | **51.48%** | 226.2 |

### Google Gemma 4 E4B

| Method | GPQA-D (198) | MMLU-Pro (420) | ARC-C (500) | AIME25 (30) | Combined (1,148) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|
| Base | 8.08% | 39.52% | 87.80% | 20.00% | **54.62%** | 439.0 |
| DAPO Standalone | 8.59% | 40.00% | 86.00% | 23.33% | **54.18%** | 444.1 |
| CISPO Standalone | 10.61% | 41.67% | 87.60% | 20.00% | **55.75%** | 427.3 |
| DUET (2026) | 5.56% | 40.24% | 86.80% | 23.33% | **54.09%** | 433.6 |
| **DAPO + BayesPlug (Ours)** | 6.57% | 41.19% | 89.00% | 20.00% | **55.49%** | 423.3 |
| **CISPO + BayesPlug (Ours)** | 14.14% | 43.33% | 90.20% | 16.67% | **58.01%** | 386.1 |

### Qwen/Qwen3-8B

| Method | GPQA-D (198) | MMLU-Pro (420) | ARC-C (500) | AIME25 (30) | Combined (1,148) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|
| Base | 11.11% | 46.19% | 92.20% | 16.67% | **59.41%** | 348.7 |
| DAPO Standalone | 13.13% | 48.81% | 93.60% | 16.67% | **61.32%** | 346.4 |
| CISPO Standalone | 20.20% | 53.10% | 93.80% | 20.00% | **64.29%** | 289.8 |
| DUET (2026) | 17.17% | 51.43% | 93.60% | 16.67% | **62.98%** | 317.4 |
| **DAPO + BayesPlug (Ours)** | 30.30% | 56.43% | 94.80% | 20.00% | **67.68%** | 220.9 |
| **CISPO + BayesPlug (Ours)** | 19.19% | 55.95% | 94.00% | 13.33% | **65.07%** | 292.6 |

### Qwen/Qwen3-14B

| Method | GPQA-D (198) | MMLU-Pro (420) | ARC-C (500) | AIME25 (30) | Combined (1,148) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|
| Base | 14.65% | 54.76% | 95.80% | 20.00% | **64.81%** | 284.3 |
| DAPO Standalone | 20.71% | 57.86% | 95.80% | 16.67% | **66.90%** | 267.2 |
| CISPO Standalone | 18.69% | 57.62% | 95.60% | 13.33% | **66.29%** | 278.9 |
| DUET (2026) | 20.20% | 55.95% | 95.80% | 20.00% | **66.20%** | 269.1 |
| **DAPO + BayesPlug (Ours)** | 27.78% | 59.76% | 96.20% | 20.00% | **69.08%** | 223.9 |
| **CISPO + BayesPlug (Ours)** | 32.83% | 58.10% | 95.80% | 20.00% | **69.16%** | 204.8 |

### Qwen/Qwen3-32B (Full BF16)

| Method | GPQA-D (198) | MMLU-Pro (420) | ARC-C (500) | AIME25 (30) | Combined (1,148) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|
| Base | 21.21% | 60.00% | 96.00% | 13.33% | **67.77%** | 281.3 |
| DAPO Standalone | 21.72% | 59.76% | 96.00% | 26.67% | **68.12%** | 281.0 |
| CISPO Standalone | 21.72% | 61.19% | 96.20% | 23.33% | **68.64%** | 272.1 |
| DUET (2026) | 18.18% | 58.57% | 95.40% | 26.67% | **66.81%** | 280.6 |
| **DAPO + BayesPlug (Ours)** | 23.23% | 63.10% | 96.20% | 16.67% | **69.43%** | 264.6 |
| **CISPO + BayesPlug (Ours)** | 27.27% | 61.43% | 95.60% | 20.00% | **69.34%** | 251.5 |

The displayed arms contain 34,440 predictions. Each arm for a model answers the same questions.

### Best BayesPlug arm versus strongest baseline by combined accuracy

Both arms are selected by observed accuracy. The two-sided exact McNemar p-values are exploratory and unadjusted for selection or multiple comparisons.

| Model | BayesPlug host | Baseline | Gain (pp) | Paired p |
|---|---|---|---:|---:|
| HuggingFace SmolLM3-3B | CISPO | DUET | +0.26 | 0.884 |
| Google Gemma 4 E4B | CISPO | CISPO | +2.26 | 0.028 |
| Qwen/Qwen3-8B | DAPO | CISPO | +3.40 | 0.0010 |
| Qwen/Qwen3-14B | CISPO | DAPO | +2.26 | 0.014 |
| Qwen/Qwen3-32B (Full BF16) | DAPO | CISPO | +0.78 | 0.356 |

## Complete Training Run Inventory

| Run | Model | Host | Preset | Seed | Best Dev | Gen Tok | Discarded Tok | Wall (s) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `code_q25coder7b_code_cispo_bayesplug` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `cispo` | `bayes_plug` | 42 | 72.22% | 55.2k | 0.0k | 1475 |
| `code_q25coder7b_code_cispo_standalone` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `cispo` | `standalone` | 42 | 68.89% | 62.9k | 0.0k | 1378 |
| `code_q25coder7b_code_dapo_bayesplug` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `dapo` | `bayes_plug` | 42 | 66.67% | 94.1k | 0.0k | 1984 |
| `code_q25coder7b_code_dapo_standalone` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `dapo` | `standalone` | 42 | 70.00% | 95.0k | 54.0k | 1824 |
| `code_q25coder7b_code_duet` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `dapo` | `duet` | 42 | 67.78% | 75.8k | 0.0k | 1632 |
| `code_qwen4b_code_cispo_bayesplug` | `Qwen/Qwen3-4B` | `cispo` | `bayes_plug` | 42 | 58.89% | 52.4k | 0.0k | 2154 |
| `code_qwen4b_code_cispo_bayesplug_guarded` | `Qwen/Qwen3-4B` | `cispo` | `bayes_plug` | 42 | 60.00% | 57.4k | 0.0k | 2342 |
| `code_qwen4b_code_cispo_standalone` | `Qwen/Qwen3-4B` | `cispo` | `standalone` | 42 | 62.22% | 86.6k | 0.0k | 2113 |
| `code_qwen4b_code_dapo_bayesplug` | `Qwen/Qwen3-4B` | `dapo` | `bayes_plug` | 42 | 61.11% | 50.2k | 0.0k | 2180 |
| `code_qwen4b_code_dapo_standalone` | `Qwen/Qwen3-4B` | `dapo` | `standalone` | 42 | 61.11% | 96.1k | 77.0k | 2145 |
| `code_qwen4b_code_duet` | `Qwen/Qwen3-4B` | `dapo` | `duet` | 42 | 61.11% | 59.2k | 0.0k | 1907 |
| `gemma4_e4b_ood_cispo_bayesplug` | `google/gemma-4-E4B-it` | `cispo` | `bayes_plug` | 42 | 60.00% | 125.2k | 0.0k | 2839 |
| `gemma4_e4b_ood_cispo_standalone` | `google/gemma-4-E4B-it` | `cispo` | `standalone` | 42 | 36.67% | 122.4k | 0.0k | 2344 |
| `gemma4_e4b_ood_dapo_bayesplug` | `google/gemma-4-E4B-it` | `dapo` | `bayes_plug` | 42 | 49.17% | 125.9k | 0.0k | 2878 |
| `gemma4_e4b_ood_dapo_standalone` | `google/gemma-4-E4B-it` | `dapo` | `standalone` | 42 | 36.67% | 142.6k | 127.2k | 2178 |
| `gemma4_e4b_ood_duet` | `google/gemma-4-E4B-it` | `dapo` | `duet` | 42 | 38.33% | 120.4k | 0.0k | 2409 |
| `horizon400k_qwen4b_cispo_bayesplug` | `Qwen/Qwen3-4B` | `cispo` | `bayes_plug` | 42 | 71.67% | 405.6k | 0.0k | 8525 |
| `horizon400k_qwen4b_cispo_bayesplug_calguard` | `Qwen/Qwen3-4B` | `cispo` | `bayes_plug` | 42 | 72.50% | 400.0k | 0.0k | 7954 |
| `horizon400k_qwen4b_cispo_standalone` | `Qwen/Qwen3-4B` | `cispo` | `standalone` | 42 | 72.50% | 403.1k | 0.0k | 7760 |
| `horizon400k_qwen4b_dapo_bayesplug` | `Qwen/Qwen3-4B` | `dapo` | `bayes_plug` | 42 | 67.50% | 406.7k | 0.0k | 7457 |
| `horizon400k_qwen4b_dapo_standalone` | `Qwen/Qwen3-4B` | `dapo` | `standalone` | 42 | 59.17% | 417.5k | 319.4k | 5153 |
| `horizon400k_qwen4b_duet` | `Qwen/Qwen3-4B` | `dapo` | `duet` | 42 | 70.00% | 401.2k | 0.0k | 6451 |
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
| `r19_qwen8b_cispo_bayesplug` | `Qwen/Qwen3-8B` | `cispo` | `bayes_plug` | 42 | 61.00% | 94.4k | 0.0k | 387 |
| `r19_qwen8b_cispo_standalone` | `Qwen/Qwen3-8B` | `cispo` | `standalone` | 42 | 65.00% | 97.8k | 0.0k | 290 |
| `r19_qwen8b_dapo_bayesplug` | `Qwen/Qwen3-8B` | `dapo` | `bayes_plug` | 42 | 71.50% | 86.9k | 0.0k | 385 |
| `r19_qwen8b_dapo_standalone` | `Qwen/Qwen3-8B` | `dapo` | `standalone` | 42 | 57.50% | 108.9k | 84.5k | 286 |
| `r19_qwen8b_duet` | `Qwen/Qwen3-8B` | `dr_grpo` | `duet` | 42 | 61.50% | 99.2k | 0.0k | 287 |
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
| `r21b_llama32_cispo_bp_lr2e5` | `unsloth/Llama-3.2-3B-Instruct` | `cispo` | `bayes_plug` | 42 | 70.00% | 69.9k | 0.0k | 228 |
| `r21b_llama32_dapo_bp_lr2e5` | `unsloth/Llama-3.2-3B-Instruct` | `dapo` | `bayes_plug` | 42 | 73.50% | 71.7k | 0.0k | 227 |
| `r22_smollm3_cispo_bayesplug` | `HuggingFaceTB/SmolLM3-3B` | `cispo` | `bayes_plug` | 42 | 69.00% | 72.4k | 0.0k | 1865 |
| `r22_smollm3_cispo_standalone` | `HuggingFaceTB/SmolLM3-3B` | `cispo` | `standalone` | 42 | 65.50% | 87.4k | 0.0k | 1669 |
| `r22_smollm3_dapo_bayesplug` | `HuggingFaceTB/SmolLM3-3B` | `dapo` | `bayes_plug` | 42 | 68.00% | 86.8k | 0.0k | 2010 |
| `r22_smollm3_dapo_standalone` | `HuggingFaceTB/SmolLM3-3B` | `dapo` | `standalone` | 42 | 67.00% | 117.4k | 83.9k | 1776 |
| `r22_smollm3_duet` | `HuggingFaceTB/SmolLM3-3B` | `dr_grpo` | `duet` | 42 | 68.50% | 88.1k | 0.0k | 1690 |
| `r23_gemma4_e4b_cispo_bayesplug` | `google/gemma-4-E4B-it` | `cispo` | `bayes_plug` | 42 | 60.00% | 87.6k | 0.0k | 338 |
| `r23_gemma4_e4b_cispo_standalone` | `google/gemma-4-E4B-it` | `cispo` | `standalone` | 42 | 35.83% | 83.3k | 0.0k | 279 |
| `r23_gemma4_e4b_dapo_bayesplug` | `google/gemma-4-E4B-it` | `dapo` | `bayes_plug` | 42 | 29.17% | 87.8k | 0.0k | 337 |
| `r23_gemma4_e4b_dapo_standalone` | `google/gemma-4-E4B-it` | `dapo` | `standalone` | 42 | 30.83% | 115.9k | 88.3k | 398 |
| `r23_gemma4_e4b_duet` | `google/gemma-4-E4B-it` | `dr_grpo` | `duet` | 42 | 36.67% | 86.8k | 0.0k | 285 |
| `r24_olmo3_cispo_bayesplug` | `allenai/Olmo-3-7B-Instruct` | `cispo` | `bayes_plug` | 42 | 70.50% | 79.5k | 0.0k | 489 |
| `r24_olmo3_cispo_standalone` | `allenai/Olmo-3-7B-Instruct` | `cispo` | `standalone` | 42 | 68.00% | 83.2k | 0.0k | 402 |
| `r24_olmo3_dapo_bayesplug` | `allenai/Olmo-3-7B-Instruct` | `dapo` | `bayes_plug` | 42 | 68.50% | 78.1k | 0.0k | 489 |
| `r24_olmo3_dapo_standalone` | `allenai/Olmo-3-7B-Instruct` | `dapo` | `standalone` | 42 | 65.00% | 125.2k | 93.7k | 405 |
| `r24_olmo3_duet` | `allenai/Olmo-3-7B-Instruct` | `dr_grpo` | `duet` | 42 | 64.50% | 86.8k | 0.0k | 391 |
| `r25_qwen25_3b_cispo_bayesplug` | `Qwen/Qwen2.5-3B-Instruct` | `cispo` | `bayes_plug` | 42 | 62.00% | 91.8k | 0.0k | 1985 |
| `r25_qwen25_3b_cispo_standalone` | `Qwen/Qwen2.5-3B-Instruct` | `cispo` | `standalone` | 42 | 59.00% | 78.8k | 0.0k | 1616 |
| `r25_qwen25_3b_dapo_bayesplug` | `Qwen/Qwen2.5-3B-Instruct` | `dapo` | `bayes_plug` | 42 | 61.00% | 97.8k | 0.0k | 2039 |
| `r25_qwen25_3b_dapo_standalone` | `Qwen/Qwen2.5-3B-Instruct` | `dapo` | `standalone` | 42 | 52.50% | 118.6k | 90.5k | 1595 |
| `r25_qwen25_3b_duet` | `Qwen/Qwen2.5-3B-Instruct` | `dr_grpo` | `duet` | 42 | 61.50% | 97.4k | 0.0k | 1753 |
| `r26_qwen14b_cispo_bayesplug` | `Qwen/Qwen3-14B` | `cispo` | `bayes_plug` | 42 | 74.00% | 85.3k | 0.0k | 782 |
| `r26_qwen14b_cispo_standalone` | `Qwen/Qwen3-14B` | `cispo` | `standalone` | 42 | 64.50% | 95.9k | 0.0k | 662 |
| `r26_qwen14b_dapo_bayesplug` | `Qwen/Qwen3-14B` | `dapo` | `bayes_plug` | 42 | 63.50% | 90.0k | 0.0k | 790 |
| `r26_qwen14b_dapo_standalone` | `Qwen/Qwen3-14B` | `dapo` | `standalone` | 42 | 63.50% | 107.7k | 80.6k | 593 |
| `r26_qwen14b_duet` | `Qwen/Qwen3-14B` | `dr_grpo` | `duet` | 42 | 63.50% | 96.9k | 0.0k | 648 |
| `r27_qwen32b_cispo_bayesplug` | `Qwen/Qwen3-32B` | `cispo` | `bayes_plug` | 42 | 68.50% | 93.9k | 0.0k | 1843 |
| `r27_qwen32b_cispo_standalone` | `Qwen/Qwen3-32B` | `cispo` | `standalone` | 42 | 64.00% | 96.7k | 0.0k | 1531 |
| `r27_qwen32b_dapo_bayesplug` | `Qwen/Qwen3-32B` | `dapo` | `bayes_plug` | 42 | 64.50% | 96.8k | 0.0k | 1847 |
| `r27_qwen32b_dapo_standalone` | `Qwen/Qwen3-32B` | `dapo` | `standalone` | 42 | 63.50% | 112.5k | 92.1k | 1349 |
| `r27_qwen32b_duet` | `Qwen/Qwen3-32B` | `dapo` | `duet` | 42 | 64.50% | 90.2k | 0.0k | 1451 |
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
| `smollm3_3b_ood_cispo_bayesplug` | `HuggingFaceTB/SmolLM3-3B` | `cispo` | `bayes_plug` | 42 | 65.00% | 86.5k | 0.0k | 1971 |
| `smollm3_3b_ood_cispo_standalone` | `HuggingFaceTB/SmolLM3-3B` | `cispo` | `standalone` | 42 | 65.00% | 110.8k | 0.0k | 1807 |
| `smollm3_3b_ood_dapo_bayesplug` | `HuggingFaceTB/SmolLM3-3B` | `dapo` | `bayes_plug` | 42 | 65.00% | 89.5k | 0.0k | 1996 |
| `smollm3_3b_ood_dapo_standalone` | `HuggingFaceTB/SmolLM3-3B` | `dapo` | `standalone` | 42 | 65.00% | 131.9k | 89.5k | 2099 |
| `smollm3_3b_ood_duet` | `HuggingFaceTB/SmolLM3-3B` | `dapo` | `duet` | 42 | 65.00% | 107.0k | 0.0k | 1690 |
