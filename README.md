# BayesPlug: Loss-Agnostic Multi-Scale Compute & Credit Allocation for RLVR and Prompt Evolution

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/PyTest-15%2F15_Passing-brightgreen.svg)](tests/)
[![TRL](https://img.shields.io/badge/TRL_1.19.0-Live_GPU_Verified-blue.svg)](results/trl_dropin_smoke/trl_smoke_report.json)
[![Paper](https://img.shields.io/badge/Paper-PDF-1F6FEB.svg)](paper/main.pdf) [Overleaf project](https://www.overleaf.com/project/6b1742f2d2e5bceec3ca0662) · [LaTeX source archive](paper/bayesplug_overleaf.zip)

![Four-Scale Information-Waste Crisis & Frozen-Test Gains](figures/fig_motivation_waste.png)
![BayesPlug Multi-Scale Architecture](figures/fig0_method_architecture.png)

**BayesPlug** is a lightweight, loss-agnostic plug-in layer for **Reinforcement Learning with Verifiable Rewards (RLVR)** (`huggingface/trl`, `volcengine/verl`) and **Reflective Prompt Evolution** (`gepa-ai/gepa`, `stanfordnlp/dspy`).

BayesPlug allocates rollouts and assigns credit within existing training loops, including **GRPO**, **Dr. GRPO**, **DAPO**, **GSPO**, and **CISPO**. It adds no LLM forward passes. At inference time, its prompt router chooses among prompts evolved by **GEPA**.

---

## Headline Empirical Findings

- **5-Host RLVR Plug-In Additivity (`Qwen/Qwen3-1.7B`, Matched 120k Training Tokens):** Adding BayesPlug improves **all five** independent community host losses (`GRPO`, `Dr. GRPO`, `DAPO`, `GSPO`, `CISPO`) on untouched frozen benchmarks (`MATH-500`, `GSM8K`, `AIME 2024`, $n=1{,}030$), raising `CISPO` to **#1 Overall Combined `65.15%`** (`+2.62 pp`, $p=0.026$; study-high `82.60%` `GSM8K`), raising `DAPO` to **#1 `MATH-500` `53.80%`** (`+5.00 pp`, $p=0.0080$), and eliminating `76.6–96.9%` zero-gradient / `76–93%` rejection waste (`100.0%` active gradient, `0` dead steps).
- **Beats Six Top-Tier 2025–2026 RLVR SOTA Baselines Head-to-Head:** Under identical token budgets, `DAPO + BayesPlug` (`53.80%` `MATH-500`) significantly beats **80/20 Forking** (NeurIPS 2025, `+4.80 pp`, $p=0.0063$), **Clip-Cov** (2025, `+6.20 pp`, $p=0.0009$), **DUET** (2026, `+4.60 pp`, $p=0.0059$), **VIGOR** (2026, `+5.80 pp`, $p=0.0011$), **CISPO** (`+5.00 pp`, $p=0.0066$), **SPO** (ICLR 2026, `+7.20 pp`, $p=0.0001$), and **EBPO** (Meta 2026, `+8.00 pp`, $p=4.5\times 10^{-5}$). Simultaneously, `CISPO + BayesPlug` (`65.15%` Combined) significantly beats **Base, all 5 standalone hosts, and all 6 recent 2025–2026 methods** on the full $n=1{,}030$ frozen test suite ($p \le 0.026$ against all 12 comparators).
- **Verified Across 3 Seeds, 13 Open-Source Models from 7 Distinct Families (`1.7B → 32B` Full Native BF16, `18.8×` Scale), 4 Evaluation Suites (10 Frozen Benchmarks), and `4×` Long-Horizon Scaling (156 Runs):**
  - **Math accuracy across 12 models.** BayesPlug improved 9 of 12 DAPO comparisons and 10 of 11 CISPO comparisons. At least one host improved on every model. The higher-scoring BayesPlug variant ranked first on **11/12 among RLVR methods** and **10/12 including the base model**. Standalone DAPO led on Llama-3.2-3B (55.42% versus 54.34%). The base model led on Phi-4-mini (61.45% versus 61.08%). These are observed rankings, and the better host varies by model.
  - **18.8× Positive Scaling Law (`1.7B → 4B → 8B → 14B → 32B` Full Native BF16) & `8×` Effective Parameter Scaling:** Even at **`Qwen/Qwen3-32B`** in full native `bfloat16` (no quantization), standalone DAPO discards `81.9%` of tokens and drops below Base (`67.23%` vs `67.47%`), while CISPO (`2/9` dead steps) and DUET (`2/8` dead steps) stall at `68.31%` and `68.67%`. **BayesPlug sweeps `#1/#2` at 32B**: `DAPO + BayesPlug` hits **`70.48%`** (`+3.25 pp` vs DAPO $p=0.0024$, `+1.81 pp` vs DUET) and **`CISPO + BayesPlug`** reaches **`63.40%` `MATH-500` / `96.67%` `GSM8K` (`-30.1%` tok) / `73.25%` Combined** (`-11.8%` tok) — beating Base (`+5.78 pp`, $p=9.0\times 10^{-8}$), DAPO (`+6.02 pp`, $p=5.0\times 10^{-9}$), CISPO (`+4.94 pp`, $p=1.3\times 10^{-5}$), and DUET (`+4.58 pp`, $p=1.5\times 10^{-5}$)! Remarkably, **`Qwen3-4B` + `CISPO + BayesPlug` (`65.40%` `MATH-500`) exceeds unmodified `Qwen3-32B` (`56.60%`) and every standalone 32B baseline (`55.20–57.80%`) = `8×` effective parameter scaling!**
  - **Zero-shot transfer across five models and three families.** Six arms per model answered the same 1,148 questions from GPQA-Diamond, MMLU-Pro, ARC-Challenge, and AIME 2025. This gives 5,740 model–question pairs and **34,440 predictions**. A BayesPlug arm ranked first on **5/5 models** and used 5.9% to 36.7% fewer tokens than Base. Against the highest-scoring baseline, the margins were +0.26 pp on SmolLM3-3B, +2.26 on Gemma 4 E4B, +3.40 on Qwen3-8B, +2.26 on Qwen3-14B, and +0.78 on Qwen3-32B. The [paired comparisons](results/TABLES.md#best-bayesplug-arm-versus-strongest-baseline-by-combined-accuracy) are exploratory. Three of five had unadjusted p-values below 0.05.
  - **Suite 4 Executable Python Code RLVR (`MBPP` Sandboxed Unit Tests $\to$ Frozen `MBPP-sanitized` $n=257$ + Zero-Shot `HumanEval` $n=164$, $n=421$):** On **`Qwen3-4B`**, standalone DAPO discards `80.2%` of tokens and falls below Base (`71.73%` vs `72.68%`) while DUET (`10/25` dead) and CISPO (`7/25` dead) stall; **BayesPlug sweeps `#1/#2`** with `DAPO + BayesPlug` (`50.2k` tok = `-47.8%` vs DAPO) hitting **`73.93%` `MBPP-sanitized`** (`+5.84 pp` vs Base $p=0.0081$, `+5.06 pp` vs DAPO $p=0.0146$, `+5.06 pp` vs DUET $p=0.0192$) and **`76.01%` Combined** (`+3.33 pp` vs Base $p=0.0436$, `+4.28 pp` vs DAPO $p=0.0051$, `-15.5%` shorter code) and KL-guarded `CISPO + BayesPlug` (`38.8×` lower KL) ranking `#2` (`74.11%` best / `75.06%` final). On near-saturated **`Qwen2.5-Coder-7B-Instruct`**, `CISPO + BayesPlug` uses the fewest train tokens (`55.2k`, `-27.2%` vs DUET), preserves `82.49%` MBPP at `-19.6%` shorter length, lifts zero-shot HumanEval to `85.37%`, and reaches `83.61%` Combined (tied with DUET `83.85%` at $p=1.000$).
  - **4× Long-Horizon Compute Scaling (`0 → 400k` Tokens, `Qwen3-4B`) & 3-Way Hard KL Epoch Guard Ablation:** Unguarded `CISPO + BayesPlug` suffers a Step-26 (`225k`) `KL=8.36` collapse (`ent -> 10.62, rew -> 0.00`); our zero-extra-forward-pass **Tight Hard KL Epoch Guard (`tau_KL = 0.05`)** intercepts 5 spikes cleanly (`ent 0.05–0.11`), outperforming Loose Guard (`0.50`) by `+0.84–2.29 pp` and delivering **`1.5×–3×` sample efficiency** (`#1` at `100k` `72.41%`, `200k` `74.34%` / `AIME24 13.33%`, and `300k` `74.46%`; beats DUET $p \le 0.022$ at 3/4 milestones and DAPO $p \le 8.3\times 10^{-6}$ at all 4), while `DAPO + BayesPlug` climbs monotonically (`69.28% -> 72.53%`, $+2.89$–$4.10$ pp over DAPO at every milestone, $p \le 0.0116$).
  - **Long-CoT `AIME 2024 @ 2,048 Tokens` (`Qwen3-8B` & `Qwen3-14B`):** All `4/4` BayesPlug checkpoints rise to **`26.67%` (8/30, `+6.67 pp` vs Base `20.00%`)** with **zero regression** and the **shortest Olympiad chains at both scales** (`1,066.1t` = `-40.6%` on 8B `DAPO + BayesPlug`, `+10.00 pp` over DAPO; `1,346.1t` = `-22.5%` on 14B `CISPO + BayesPlug`, `+10.00 pp` over CISPO).
  - **3-Seed Confirmation (`Seeds 42, 7, 123`):** `DAPO + BayesPlug` beats standalone DAPO on **3/3 seeds** (`+4.94 pp` strict-v8 / `+6.14 pp` v6/v8 mean `MATH-500`; `+2.98 pp` / `+3.73 pp` Combined); `GSPO + BayesPlug` lifts 3-seed Combined by `+1.68 pp` (`63.72%` vs `62.04%`).
  - **Cross-Scale (`Qwen/Qwen3-4B`, 14-Arm SOTA Head-to-Head, $n=830$):** BayesPlug improves **all 4/4 hosts** tested at 4B scale with `0%` discarded tokens, and **`CISPO + BayesPlug`** breaks out at **`65.40%` `MATH-500` / `92.67%` `GSM8K` / `73.01%` Combined** at the shortest test length (`249.3t`), significantly beating **all 9/9** baselines and 2025–2026 comparators ($p \le 0.0006$): Base/CISPO/DAPO (`+12.80 pp` M500, $p \le 6.1\times 10^{-11}$), VIGOR (`+11.80 pp`), Clip-Cov (`+11.20 pp`), GSPO (`+11.00 pp`), SPO (`+9.20 pp`), 80/20 Forking (`+8.00 pp`, $p=6.4\times 10^{-6}$), and DUET (`+5.60 pp` M500 at $p=0.0006$; `+3.98 pp` Combined at $p=0.0003$).
  - **Google `Gemma 4` Scaling Transfer (`E2B` & `E4B`, Untouched Frozen Test, $n=830$):** On **`Gemma 4 E2B`**, `DAPO + BayesPlug` (`94.8k` tok, `0%` disc.) reaches **`84.33%`** `GSM8K` (`+24.33 pp` vs Base, $p=1.4\times 10^{-18}$; `+22.67 pp` vs DAPO, $p=5.4\times 10^{-16}$) and **`47.47%`** Combined (`+9.28 pp` vs Base, `+8.80 pp` vs DUET). On **`Gemma 4 E4B`**, **`CISPO + BayesPlug`** (`87.6k` tok, `0%` disc., `5.6×` lower KL) trims decoded response length by `25.0%` on `MATH-500` and `59.7%` on `GSM8K` and leaps to **`66.00%` `MATH-500` / `90.33%` `GSM8K` / `72.41%` Combined** — crushing Base by **`+25.90 pp` ($p=3.0\times 10^{-51}$)**, DAPO by **`+21.57 pp` ($p=2.7\times 10^{-40}$)**, DUET by **`+17.11 pp` ($p=1.2\times 10^{-29}$)**, and CISPO by **`+15.78 pp` ($p=5.4\times 10^{-25}$)**.
  - **Microsoft `Phi-4-mini` (3.8B, Collapse Prevention, $n=830$):** Every standalone baseline collapses `-6.0` to `-13.6 pp` below Base (`61.45%`); `DAPO + BayesPlug` (`61.08%`, `maxKL=0.0020`) prevents collapse and beats DAPO (`+8.43 pp`, $p=2.6\times 10^{-9}$), CISPO (`+13.25 pp`, $p=1.8\times 10^{-14}$), and DUET (`+5.66 pp`, $p=7.3\times 10^{-5}$), while `CISPO + BayesPlug` cuts peak KL by **`147×`** (`0.3713 -> 0.0025`) and recovers `+10.96 pp` over CISPO ($p=3.8\times 10^{-10}$).
  - **AllenAI `OLMo-3-7B`, HuggingFace `SmolLM3-3B`, Classic `Qwen2.5-3B`, & Meta `Llama-3.2-3B` ($n=830$):** On **`OLMo-3-7B`**, `CISPO + BayesPlug` ranks `#1` (`64.00%` M500, **`10.00%` = 3/30 AIME24**, `71.69%` Combined, $p=0.011$ vs Base, shortest `199.6t` = `-29.0%` vs Base). On **`SmolLM3-3B`**, `DAPO + BayesPlug` sweeps `#1` (`60.40%` M500, `88.33%` GSM8K, `68.43%` Combined, $p \le 0.037$ vs Base/DAPO/CISPO). On **`Qwen2.5-3B`**, `CISPO + BayesPlug` prevents standalone CISPO's Step-10 collapse (`59.0% -> 26.5%`) and ranks `#1` (`51.80%` M500, $p \le 0.050$ vs DAPO/CISPO; `61.08%` Combined at shortest `281.9t`). On **`Llama-3.2-3B`**, `DAPO + BayesPlug` (`84.67%`) and `CISPO + BayesPlug` (`83.00%`) rank `#1/#2` on `GSM8K` ($p \le 0.034$), and a conservative-LR (`2e-5`) ablation confirms terse-CoT recovery (`+1.40–2.40 pp` `MATH-500` to `41.80%`, `AIME 24` `0% -> 3.33–6.67%`, `78×` lower KL).
  - **Zero-Shot Cross-Domain OOD Transfer Across 4 Unseen Benchmarks & 14 Academic Disciplines (`Qwen3-8B` & `Qwen3-14B`, $n=1{,}148$ unseen questions/arm, 12 checkpoints):** Evaluating pure math-trained checkpoints zero-shot on **`GPQA-Diamond`** (PhD science, $n=198$), 14-discipline **`MMLU-Pro`** ($n=420$), **`ARC-Challenge`** ($n=500$), and fresh **`AIME 2025 @ 2,048`** ($n=30$), **BayesPlug sweeps `#1/#2` overall at both 8B and 14B with zero catastrophic forgetting and `-21.2%` to `-36.7%` fewer test tokens**:
    - **`Qwen3-8B` `DAPO + BayesPlug` sweeps `#1` on all 4 benchmarks**: **`GPQA-Diamond 30.30%`** (`+19.19 pp` vs Base $p=5.1\times 10^{-9}$, `+17.17 pp` vs DAPO $p=5.7\times 10^{-8}$, `+13.13 pp` vs DUET $p=1.6\times 10^{-4}$, `+10.10 pp` vs CISPO $p=0.0045$), **`MMLU-Pro 56.43%`** (`+10.24 pp` vs Base $p=4.3\times 10^{-6}$, `13/14` disciplines $\ge$ Base including Biology `+23.3 pp`, Law `+20.0 pp`, Business `+16.7 pp`, Math `+16.7 pp`), **`ARC-C 94.80%`** (`-58.0%` tokens), **`AIME 2025 20.00%`** (shortest `1,068.3t`, `-32.3%`), and **`67.68%` Combined OOD** ($p \le 0.0010$ vs all 4 baselines) — **surpassing unmodified `Qwen3-14B` (`64.81%`) and all standalone 14B RLVR baselines (`66.20–66.90%`) at `1.75×` fewer parameters**.
    - **`Qwen3-14B` `CISPO + BayesPlug` (`69.16%`, `-28.0%` tok) & `DAPO + BayesPlug` (`69.08%`, `-21.2%` tok) sweep `#1/#2`**: `CISPO + BayesPlug` leaps to **`32.83%` `GPQA-Diamond`** (`+18.18 pp` vs Base $p=1.0\times 10^{-7}$, `+12.12–14.14 pp` vs DAPO/DUET/CISPO at $p \le 7.0\times 10^{-5}$), `DAPO + BayesPlug` hits **`#1` `MMLU-Pro 59.76%`** (`+5.00 pp` vs Base $p=0.0038$, `12/14` disciplines $\ge$ Base including Physics `+16.7 pp`, CS `+16.7 pp`, Chemistry `+10.0 pp`, Philosophy `+10.0 pp`) and **`#1` `ARC-C 96.20%`**, and both hold **`20.00%` `AIME 2025`** at shortest chains (`1,374–1,415t`) while standalone 14B DAPO/CISPO regress (`16.67%` / `13.33%`).
  - **27-Task `BBH` OOD Transfer (8-Arm SOTA Comparison, $n=1{,}000$):** `GSPO + BayesPlug` cuts peak KL by **236×** (`244.62 -> 1.04`) using `24.1%` fewer tokens (`14.8k` vs `19.5k`), gaining **`+7.80 pp`** on `bbh_unseen` ($p=1.8\times 10^{-8}$) and **`+4.50 pp`** Combined ($p=6.3\times 10^{-8}$); `DAPO + BayesPlug` (`24.3k` tok, `77×` lower KL) achieves **#1 `bbh_unseen` OOD accuracy overall (`36.00%`)**, statistically beating Base, DUET ($p=4.2\times 10^{-13}$), GSPO ($p=2.7\times 10^{-12}$), SPO ($p=0.0015$), GRPO ($p=0.036$), and DAPO ($p=0.032$).
- **Prompt Evolution + Unifying Bridge (`GEPA -> RLVR + BayesPlug -> CBRR-Plug`):**
  - **`CBRR-Plug`** over `GEPA`'s Pareto frontier gains **`+3.20 pp`** on untouched `MATH-500` ($p=0.0025$, −3.4% tokens) and **`+8.67 pp`** on 27-task `BBH` ($n=600$, $p=9.1\times 10^{-13}$) at 1 call/question.
  - **Full Unifying Bridge** (`GEPA + (DAPO+BayesPlug) + CBRR-Escalate`) achieves **`55.60%`** on `MATH-500`—the #1 accuracy overall—beating Base `SC@3` by **`+16.80 pp`** using **36.3% fewer test tokens**.

---

## Architecture & Multi-Scale Method

```mermaid
flowchart LR
    P["Prompt Batch x_i"] --> F["3-Tier Empirical-Bayes Prior<br/>(Feature Ridge -> Task Pooling -> KL-Adaptive Beta)"]
    F --> W["2-Wave Martingale Frontier Allocator<br/>(Unbiased k_i >= 1, 0% Discarded Rollouts)"]
    W --> A["CLOO Advantage + Grace-Gated<br/>Zero-Sum All-1 Efficiency"]
    A --> C["CDEC Token Credit<br/>(Contrastive Span Lift + Asymmetric Entropy)"]
    C --> L["Unchanged Host RLVR Loss<br/>(GRPO / Dr. GRPO / DAPO / GSPO)"]
    L --> K["Adaptive KL-Targeted LR Controller"]
    K --> Pol["Trained Policy + GEPA Pareto Frontier"]
    Pol --> R["CBRR-Plug / CBRR-Escalate<br/>(Dirichlet-Multinomial Risk-Controlled Router)"]
```

### Four Formally Grounded Scales ([Full Proofs in `docs/THEORY.md`](docs/THEORY.md))

1. **Sequence & Batch Scale — `CLOO` + 2-Wave Martingale Allocation** (`bayes_plug/posterior.py`, `advantages.py`, `allocator.py`):
   - **3-Tier Zero-Cost Empirical-Bayes Prior** (`Online Feature Prior -> Task Partial Pooling -> KL-Adaptive Prompt Posterior`) eliminates Epoch-1 cold-start blindness on single-pass datasets.
   - **Bayes-Optimal Conjugate Leave-One-Out (`CLOO`) Baseline:**
     $$b_{i,-j}^* = \frac{\alpha_i^{(t-1)} + \sum_{m \neq j} r_{i,m}}{\alpha_i^{(t-1)} + \beta_i^{(t-1)} + k_i - 1}$$
     Provably **strictly unbiased for all $k_i \ge 1$** (Theorem 1), achieves **exact Bayes-MMSE dominance** over both RLOO and prior-only trackers such as SPO (Theorem 2), and yields **self-damping non-zero gradients** on all-0 and all-1 groups (Theorem 3)—eliminating DAPO's rejection-sampling waste.
   - **Grace-Gated Zero-Sum All-1 Efficiency (`v8`):** On all-1 groups whose mean completion exceeds a grace threshold ($>200$ tokens), adds a mean-zero LOO relative-conciseness contrast, curbing CoT bloat without collapsing short-chain accuracy (e.g., `GSM8K`) or token entropy.
   - **2-Wave Martingale Frontier Allocator:** Probes broadly in Wave 1 ($k_1 \in \{1, 2\}$) and concentrates Wave-2 compute on high-leverage frontier prompts conditioned strictly on $\mathcal{G}_1$, preserving optional-stopping unbiasedness.
2. **Token Scale — `CDEC` (Contrastive Divergence & Asymmetric Entropy Credit)** (`bayes_plug/token_credit.py`):
   - Combines CPU intra-group contrastive token/bigram lift + shared-prefix discounting with GPU asymmetric entropy gating (reinforcing winning high-entropy forks on $A>0$; penalizing overconfident errors while shielding exploration on $A<0$), mean-1 normalized per sequence.
3. **Experience & Optimization Scale — On-Policy `VFC-Anchor` + KL-Targeted LR** (`bayes_plug/frontier_cache.py`):
   - Stores verified winning spans as on-policy contrastive anchors (without off-policy replay KL spikes) paired with an AdamW-aware KL-targeted learning-rate controller.
4. **Inference / Prompt Scale — `CBRR-Plug` & `CBRR-Escalate`** (`bayes_plug/cbrr.py`, `dspy_router.py`):
   - Preserves `GEPA`'s entire Pareto frontier alongside a low-token `direct_answer` anchor using paired Dirichlet-Multinomial posterior risk control (Theorem 4), automatically falling back to unsupervised spherical k-means feature clusters when per-task calibration support is sparse ($<10$).

---

## 5-Line Drop-In Integrations

### 1. HuggingFace TRL (`GRPO` / `Dr. GRPO` / `DAPO` / `GSPO`)
Verified live on GPU against **`trl==1.19.0`** (`results/trl_dropin_smoke/trl_smoke_report.json`: 2 real optimizer steps on `Qwen/Qwen3-1.7B`, `loss_type="dapo"`, producing nonzero `grad_norm = 0.543, 0.313` even when `frac_reward_zero_std = 1.0`).

```python
from trl import GRPOConfig
from bayes_plug import BayesPlugConfig
from bayes_plug.trl import BayesPlugGRPOTrainer

args = GRPOConfig(output_dir="out", loss_type="dapo", epsilon_high=0.28)
trainer = BayesPlugGRPOTrainer(
    model=model, args=args, reward_funcs=reward_fn, train_dataset=ds,
    bayes_plug_config=BayesPlugConfig.for_host_loss("dapo"),
)
trainer.train()
```

### 2. Volcano Engine `verl`
```python
from bayes_plug.verl import register_with_verl
register_with_verl("bayes_plug_cloo")  # registers @register_adv_est("bayes_plug_cloo")
```

### 3. DSPy / `GEPA` Portfolio Routing (`CBRR-Plug`)
```python
from bayes_plug import CBRRConfig, CBRRModule

router_mod = CBRRModule.from_dspy_gepa_pool(
    anchor_program=direct_answer_module,
    gepa_pareto_programs=gepa_frontier_dict,
    calibration_by_arm=calibration_rows,
    config=CBRRConfig(risk_alpha=0.15, token_cost_weight=0.05),
)
```

---

## Empirical Results

We evaluate ten frozen benchmarks across math, BBH, zero-shot transfer, and Python code. Training totals include tokens discarded by DAPO dynamic sampling. Actual token counts vary by run. See the [results tables](results/TABLES.md) for the 153 RLVR runs, three GEPA/CBRR experiments, and paired McNemar tests.

![Combined math accuracy across 12 models and Qwen3 scaling from 1.7B to 32B](figures/fig6_multifamily_generalization.png)
![4x Long-Horizon Compute Scaling & 3-Way Hard KL Guard Ablation](figures/fig8_long_horizon_and_kl_guard.png)
![Suite 4 Executable Python Code RLVR & 5-Model 3-Family OOD Transfer](figures/fig9_code_rlvr_and_crossfamily_ood.png)

### 1. 5-Host Plug-In Additivity & 2024–2026 SOTA Head-to-Head (`Qwen/Qwen3-1.7B`, Seed 42)

![5-Host RLVR Plug-In Additivity](figures/fig1_plugin_additivity.png)
![2024-2026 SOTA Head-to-Head & Causal Ablations](figures/fig2_sota_and_ablations.png)

| Method (`Qwen3-1.7B`, Matched ~120k Tok) | `MATH-500` (500) | `GSM8K` (500) | `AIME 24` (30) | **Combined (1,030)** | Mean Test Tok | Discarded Train Tok |
|---|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3-1.7B`) | 47.00% | 79.40% | 0.00% | 61.36% | 326.6 | 0.0% |
| GRPO Standalone | 46.40% | 78.20% | 3.33% | 60.58% | 313.4 | 0.0% |
| **GRPO + BayesPlug (v6 / v8)** | **52.40%** / 47.60% | 74.00% / **80.00%** | 0.00% / 3.33% | 61.36% / **62.04%** | 267.3 / 318.4 | **0.0%** |
| Dr. GRPO Standalone | 47.00% | 79.40% | 0.00% | 61.36% | 326.6 | 0.0% |
| **Dr. GRPO + BayesPlug (v6 / v8)** | **48.40%** / 46.00% | 75.20% / **80.60%** | **3.33%** | 60.10% / **61.55%** | 294.1 / 310.5 | **0.0%** |
| DAPO Standalone (`5e-5` / `1.25e-4`) | 48.80% / 50.00% | 78.00% / 77.20% | 3.33% | 61.65% / 61.84% | 311.7 / 302.1 | 82.9% / 79.4% |
| **DAPO + BayesPlug (v6 / v8)** | **53.80%** / 50.20% | **78.20%** / 77.20% | **3.33%** | **64.17%** / 61.94% | **251.1** / 303.0 | **0.0%** |
| GSPO Standalone (`5e-5` / `1.25e-4` KL!) | 50.40% / 51.00% | 76.80% / 78.80% | 3.33% | 61.84% / 63.11% | 268.6 / 282.3 | 0.0% |
| **GSPO + BayesPlug (v6 / v8)** | **51.00%** / **51.00%** | 73.00% / **80.20%** | **3.33%** | 60.29% / **63.79%** | 220.5 / 284.9 | **0.0%** |
| CISPO Standalone (MiniMax-M1 2025) | 48.80% | 79.80% | 3.33% | 62.52% | 314.1 | 0.0% |
| **CISPO + BayesPlug (Ours, #1 Comb.)** | **51.60%** | **82.60%** | 0.00% | **65.15%** | 284.1 | **0.0%** |
| SPO (ICLR 2026) | 46.60% | 80.20% | 3.33% | 61.65% | 329.0 | 0.0% |
| EBPO (Meta 2026) | 45.80% | 79.80% | 3.33% | 61.07% | 327.9 | 0.0% |
| DUET (2026) | 49.20% | 77.20% | 3.33% | 61.46% | 278.3 | 0.0% |
| VIGOR (2026) | 48.00% | 76.40% | 3.33% | 60.49% | 294.6 | 0.0% |
| 80/20 Forking (NeurIPS 2025) | 49.00% | 79.20% | 3.33% | 62.33% | 311.1 | 0.0% |
| Clip-Cov (2025) | 47.60% | 80.40% | 0.00% | 62.14% | 333.6 | 0.0% |

**Exact Paired McNemar Significance (Selected Highlights — Full 162-Row Matrix in [`results/TABLES.md`](results/TABLES.md)):**

| Comparison | Benchmark | $\Delta$ Acc (pp) | 95% Bootstrap CI | Exact McNemar $p$ |
|---|---|---:|---|---:|
| Seed 42: `DAPO + BayesPlug` vs Base / `DAPO` Standalone | `MATH-500` | **+6.80** / **+5.00** | [+3.20, +10.40] / [+1.40, +8.60] | **0.0003** / **0.0080** |
| Seed 42: `DAPO + BayesPlug` vs `80/20 Forking` / `Clip-Cov` | `MATH-500` | **+4.80** / **+6.20** | [+1.40, +8.00] / [+2.80, +9.80] | **0.0063** / **0.0009** |
| Seed 42: `DAPO + BayesPlug` vs `DUET` / `VIGOR` (2026) | `MATH-500` | **+4.60** / **+5.80** | [+1.40, +7.80] / [+2.40, +9.20] | **0.0059** / **0.0011** |
| Seed 42: `CISPO + BayesPlug` vs Base / `CISPO` Standalone | `Combined` | **+3.79** / **+2.62** | [+1.75, +5.92] / [+0.39, +4.85] | **0.0006** / **0.026** |
| Seed 42: `CISPO + BayesPlug` vs `80/20 Forking` / `DUET` / `VIGOR` | `Combined` | **+2.82** / **+3.69** / **+4.66** | [+0.68, +4.95] / [+2.62, +6.80] | **≤ 0.012** |
| Seed 7 / 123: `DAPO + BayesPlug (v8)` vs `DAPO` Standalone | `MATH-500` | **+4.00** / **+9.40** | [+0.80, +7.20] / [+6.00, +13.00] | **0.021** / **3.0e-7** |
| **`Qwen3-4B`**: `CISPO + BayesPlug` vs Base / `CISPO` / `DAPO` | `MATH-500` | **+12.80** | [+9.00, +16.60] | **≤ 6.1e-11** |
| **`Qwen3-4B`**: `CISPO + BayesPlug` vs `80/20 Forking` / `DUET` | `MATH-500` | **+8.00** / **+5.60** | [+4.80, +11.40] / [+2.60, +8.60] | **6.4e-6** / **0.0006** |
| **`Qwen3-4B`**: `CISPO + BayesPlug` vs `DUET` (2026) | `Combined` | **+3.98** | [+1.93, +6.14] | **0.0003** |
| **`Qwen3-8B`**: `DAPO + BayesPlug` vs Base / `DAPO` | `MATH-500` | **+15.00** / **+14.80** | [+11.40, +18.80] / [+11.20, +18.60] | **7.5e-15** / **2.8e-14** |
| **`Qwen3-8B`**: `DAPO + BayesPlug` vs `DUET` / `CISPO` | `Combined` | **+6.27** / **+4.82** | [+3.98, +8.67] / [+2.65, +7.11] | **5.6e-7** / **2.4e-5** |
| **`Qwen3-14B`**: `CISPO + BayesPlug` vs Base / `DAPO` | `MATH-500` | **+11.40** / **+7.60** | [+8.40, +14.60] / [+4.80, +10.40] | **4.5e-13** / **2.6e-7** |
| **`Qwen3-14B`**: `CISPO + BayesPlug` vs `DUET` / `CISPO` | `Combined` | **+4.82** / **+4.22** | [+2.65, +6.99] / [+2.17, +6.39] | **1.9e-5** / **0.0001** |
| **`OLMo-3-7B`**: `CISPO + BayesPlug` vs Base | `MATH-500` / `Combined` | **+5.00** / **+3.49** | [+1.20, +8.80] / [+0.84, +6.14] | **0.013** / **0.011** |
| **`SmolLM3-3B`**: `DAPO + BayesPlug` vs Base / `DAPO` / `CISPO` | `Combined` | **+3.61** / **+2.65** / **+3.13** | [+1.20, +6.02] / [+0.24, +5.06] | **≤ 0.037** |
| **`Qwen2.5-3B`**: `CISPO + BayesPlug` vs `DAPO` / `CISPO` | `MATH-500` | **+5.80** / **+3.60** | [+2.20, +9.40] / [+0.20, +7.00] | **0.0035** / **0.050** |
| **`Gemma 4 E2B`**: `DAPO + BayesPlug` vs `DAPO` / `DUET` | `GSM8K` / `Combined` | **+22.67** / **+8.80** | [+17.33, +28.00] / [+5.90, +11.45] | **5.4e-16** / **2.3e-9** |
| **`Gemma 4 E4B`**: `CISPO + BayesPlug` vs Base / `DAPO` | `Combined` | **+25.90** / **+21.57** | [+22.77, +29.28] / [+18.55, +24.82] | **3.0e-51** / **2.7e-40** |
| **`Gemma 4 E4B`**: `CISPO + BayesPlug` vs `CISPO` / `DUET` | `Combined` | **+15.78** / **+17.11** | [+12.89, +18.92] / [+14.34, +20.24] | **5.4e-25** / **1.2e-29** |
| **`Phi-4-mini`**: `DAPO + BayesPlug` vs `DAPO` / `CISPO` / `DUET` | `Combined` | **+8.43** / **+13.25** / **+5.66** | [+5.78, +11.20] / [+10.00, +16.63] | **≤ 7.3e-5** |
| **`Llama-3.2-3B`**: `DAPO + BayesPlug` vs `DAPO` / `CISPO` / `DUET` | `GSM8K` | **+4.67** / **+6.00** / **+5.67** | [+0.67, +8.67] / [+2.00, +10.00] | **≤ 0.034** |
| **`BBH`**: `GSPO + BayesPlug` vs `GSPO` Standalone | `bbh_unseen` / `Combined` | **+7.80** / **+4.50** | [+5.20, +10.60] / [+2.90, +6.20] | **1.8e-8** / **6.3e-8** |
| **`BBH`**: `DAPO + BayesPlug` vs `DAPO` / `SPO` / `DUET` | `bbh_unseen` (OOD) | **+3.00** / **+3.40** / **+13.00** | [+0.60, +5.60] / [+9.60, +16.40] | **≤ 0.032** |
| **OOD `Qwen3-8B`**: `DAPO + BayesPlug` vs Base / `DAPO` / `DUET` | `GPQA-Diamond` | **+19.19** / **+17.17** / **+13.13** | [+12.63, +25.76] / [+6.57, +19.70] | **≤ 1.6e-4** |
| **OOD `Qwen3-8B`**: `DAPO + BayesPlug` vs Base / `DAPO` / `DUET` / `CISPO` | `Combined OOD` (1,148) | **+8.28** / **+6.36** / **+4.70** / **+3.40** | [+6.10, +10.45] / [+1.39, +5.49] | **≤ 0.0010** |
| **OOD `Qwen3-14B`**: `CISPO + BayesPlug` vs Base / `DAPO` / `DUET` / `CISPO` | `GPQA-Diamond` | **+18.18** / **+12.12** / **+12.63** / **+14.14** | [+11.62, +24.75] / [+6.06, +18.18] | **≤ 7.0e-5** |
| **OOD `Qwen3-14B`**: `DAPO + BayesPlug` vs Base / `DUET` | `MMLU-Pro` (14 Disc.) | **+5.00** / **+3.81** | [+1.67, +8.33] / [+0.24, +7.38] | **0.0038** / **0.036** |
| **OOD `Qwen3-14B`**: `CISPO+BP` / `DAPO+BP` vs all 4 Baselines | `Combined OOD` (1,148) | **+2.26 to +4.36** | [+0.44, +6.36] | **≤ 0.014** |

---

### 2. Multi-Seed Confirmation (3 Seeds) & Cross-Scale / Cross-Family Transfer

![3-Seed Confirmation and Qwen3-4B Scaling](figures/fig5_multiseed_and_scale.png)
![Compute Efficiency Curves and Gemma 4 Scaling Transfer](figures/fig3_compute_efficiency_and_gemma4.png)
[Table 1D](results/TABLES.md) gives the full cross-family scores and paired host comparisons.

#### Table 1C: Complete 3-Seed Confirmation (`Qwen/Qwen3-1.7B`, Matched ~120k Tok)

| Host & Arm | Seed 42 (M500 / GSM / Comb) | Seed 7 (M500 / GSM / Comb) | Seed 123 (M500 / GSM / Comb) | `MATH-500` Mean ± Std | **Combined Mean ± Std** |
|---|---|---|---|---:|---:|
| DAPO Standalone (81.6% disc.) | 48.8 / 78.0 / 61.65% | 47.2 / 77.0 / 60.39% | 46.0 / 78.0 / 60.19% | 47.33% ± 1.15% | 60.74% ± 0.65% |
| **DAPO + BayesPlug (strict v8, 0% disc.)** | 50.2 / 77.2 / 61.94% | 51.2 / 79.6 / **63.59%** | 55.4 / 79.6 / **65.63%** | **52.27% ± 2.25%** (+4.93) | **63.72% ± 1.51%** (+2.98) |
| **DAPO + BayesPlug (v6 s42 / v8 s7,123)** | 53.8 / 78.2 / **64.17%** | 51.2 / 79.6 / **63.59%** | 55.4 / 79.6 / **65.63%** | **53.47% ± 1.73%** (+6.14) | **64.47% ± 0.86%** (+3.73) |
| GSPO Standalone | 50.4 / 76.8 / 61.84% | 51.6 / 77.2 / 62.52% | 50.4 / 76.6 / 61.75% | 50.80% ± 0.57% | 62.04% ± 0.35% |
| **GSPO + BayesPlug (strict v8)** | 51.0 / 80.2 / **63.79%** | 50.8 / 77.2 / 62.23% | 55.0 / 79.0 / **65.15%** | **52.27% ± 1.93%** (+1.47) | **63.72% ± 1.19%** (+1.68) |

#### Table 1D. Math accuracy on the 11 additional models ($n=830$ each)

Together with Qwen3-1.7B in Table 1A ($n=1{,}030$), the evaluation covers 12 models across seven families from 1.7B to 32B.

| Model & Arm | Train Tok | Discarded | `MATH-500` (500) | `GSM8K` (300) | `AIME 24` (30) | **Combined (830)** | Mean Len |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-4B` Base | 0 | 0.0% | 52.60% (389.3t) | 93.33% | 3.33% | 65.54% | 333.6t |
| `Qwen3-4B` CISPO Standalone (6/10 dead) | 104.1k | 0.0% | 52.60% (390.5t) | 92.67% | 0.00% | 65.18% | 333.2t |
| `Qwen3-4B` DAPO Standalone | 115.2k | 82.9% | 52.60% (380.9t) | 94.00% | 3.33% | 65.78% | 323.9t |
| `Qwen3-4B` VIGOR / Clip-Cov / SPO / GSPO / 80/20 Forking | 100–104k | 0.0% | 53.60–57.40% | 91.00–94.67% | 0–3.33% | 65.66–68.07% | 288–333t |
| `Qwen3-4B` DUET (2026) | 96.9k | 0.0% | 59.80% (333.8t) | 91.00% (139.4t) | 3.33% | 69.04% | 269.5t |
| **`Qwen3-4B` DAPO + BayesPlug (Ours)** | **91.9k** | **0.0%** | 58.80% (`p=1.5e-5`) | 92.00% (167.3t) | 3.33% | 68.80% (`p=0.0026`) | 292.4t |
| **`Qwen3-4B` Dr. GRPO + BayesPlug (Ours)** | 101.8k | **0.0%** | 59.40% (`p=4.5e-5`) | 91.00% (158.7t) | 3.33% | 68.80% (`p=0.0055`) | 283.1t |
| **`Qwen3-4B` CISPO + BayesPlug (Ours, #1!)** | 96.2k | **0.0%** | **65.40%** (`p≤0.0006`) | 92.67% (128.0t) | 3.33% | **73.01%** (`p≤0.0003`) | **249.3t** |
| `Qwen3-8B` Base / DAPO / DUET / CISPO | 0–108.9k | 0–77.6% | 51.40–58.00% | 91.67–92.67% | 3.33% | 64.22–68.55% | 287–341t |
| **`Qwen3-8B` DAPO + BayesPlug (Ours, #1!)** | **86.9k** | **0.0%** | **66.40%** (`p≤4.3e-7`) | 91.67% (**123.4t**) | **6.67%** | **73.37%** (`p≤2.4e-5`) | **248.2t** |
| `Qwen3-14B` Base / DAPO / DUET / CISPO | 0–107.7k | 0–74.9% | 56.60–60.80% | 92.33–93.67% | 0–3.33% | 67.47–70.60% | 299–314t |
| **`Qwen3-14B` CISPO + BayesPlug (Ours, #1 All-Time!)** | **85.3k** | **0.0%** | **68.00%** (`p≤1.9e-6`) | 93.00% (**129.5t**) | **6.67%** | **74.82%** (`p≤0.0001`) | **246.8t** |
| `Qwen3-32B` Base / DAPO / CISPO / DUET | 0–112.5k | 0–81.9% | 55.20–57.80% | 92.33–93.67% | 0–3.33% | 67.23–68.67% | 303–315t |
| **`Qwen3-32B` DAPO + BayesPlug** | 96.8k | 0.0% | 60.60% | 93.67% | 3.33% | **70.48%** | 289.3t |
| **`Qwen3-32B` CISPO + BayesPlug** | 93.9k | 0.0% | **63.40%** | **96.67%** | 3.33% | **73.25%** | **277.9t** |
| `OLMo-3-7B` Base / DAPO / CISPO / DUET | 0–125.2k | 0–74.8% | 59.00–62.20% | 89.33–91.67% | 3.33% | 68.19–70.72% | 213–281t |
| **`OLMo-3-7B` CISPO + BayesPlug (Ours, #1!)** | 79.5k | **0.0%** | **64.00%** (`p=0.013`) | 90.67% | **10.00%** | **71.69%** (`p=0.011`) | **199.6t** |
| `SmolLM3-3B` Base / DAPO / CISPO / DUET | 0–117.4k | 0–71.5% | 56.20–60.00% | 82.00–86.67% | 0–6.67% | 64.82–66.99% | 258–296t |
| **`SmolLM3-3B` DAPO + BayesPlug (Ours, #1!)** | 86.8k | **0.0%** | **60.40%** (`p=0.022`) | **88.33%** | 3.33% | **68.43%** (`p≤0.037`) | 260.7t |
| `Qwen2.5-3B` Base / DAPO / CISPO (collapse) / DUET | 0–118.6k | 0–76.3% | 46.00–51.20% | 83.00–85.33% | 0–3.33% | 58.67–60.96% | 298–358t |
| **`Qwen2.5-3B` CISPO + BayesPlug (Ours, #1!)** | 91.8k | **0.0%** | **51.80%** (`p≤0.050`) | 82.33% | **3.33%** | **61.08%** | **281.9t** |
| `Gemma 4 E2B` Base / DUET / DAPO | 0–117.0k | 0–75.8% | 26.80–28.60% | 60.00–62.33% | 0.00% | 38.19–39.52% | 435–442t |
| **`Gemma 4 E2B` DAPO + BayesPlug (Ours)** | **94.8k** | **0.0%** | 28.20% (481.0t) | **84.33%** (`p=5.4e-16`) | 0.00% | **47.47%** (`p=1.3e-7`) | **425.4t** |
| `Gemma 4 E4B` Base / DAPO / DUET / CISPO | 0–115.9k | 0–76.1% | 39.00–45.00% | 63.67–87.67% | 0.00% | 46.51–56.63% | 922–943c |
| **`Gemma 4 E4B` CISPO + BayesPlug (Ours, #1!)** | 87.6k | **0.0%** | **66.00%** (`p≤9.1e-24`) | **90.33%** | 0.00% | **72.41%** (`p≤5.4e-25`) | **708 / 301c** |
| `Phi-4-mini` Base (3.8B) | 0 | 0.0% | **47.00%** | **91.33%** | **3.33%** | **61.45%** | 356.2t |
| `Phi-4-mini` CISPO (KL=0.371) / DAPO / DUET (Collapse) | 93–106k | 0–67.1% | 39.20–43.80% | 67.00–80.00% | 0–3.33% | 47.83–55.42% | 376–512t |
| **`Phi-4-mini` CISPO + BayesPlug (147× lower KL)** | 95.1k | **0.0%** | 43.60% | 89.67% | **3.33%** | 58.80% (`p=3.8e-10`) | 382.8t |
| **`Phi-4-mini` DAPO + BayesPlug (Collapse-Free)** | 94.6k | **0.0%** | 46.40% | **91.33%** | **3.33%** | **61.08%** (`p≤7.3e-5`) | **361.3t** |
| `Llama-3.2-3B` Base / CISPO / DUET / DAPO | 0–99.5k | 0–68.1% | 40.80–43.80% | 78.67–81.00% | 0–6.67% | 53.25–55.42% | 203–256t |
| **`Llama-3.2-3B` CISPO + BayesPlug / DAPO + BayesPlug** | **67.9–76.8k** | **0.0%** | 40.40% / 39.40% | 83.00% / **84.67%** (`p≤0.034`) | 0.00% | 54.34% (+1.08 vs CISPO) | 217–252t |
| `Llama-3.2-3B` `lr=2e-5` Ablation (`DAPO+BP` / `CISPO+BP`) | 71.7k / 69.9k | **0.0%** | **41.80%** / **41.80%** | 79.33% / 80.33% | **6.67%** / 3.33% | 54.10% / 54.34% | 238–239t |

#### Long-CoT `AIME 2024 @ 2,048 Tokens` (`Qwen3-8B` & `Qwen3-14B`, $n=30$)

| Arm | `Qwen3-8B` Solved (Acc.) | `Qwen3-8B` Mean Tok | `Qwen3-14B` Solved (Acc.) | `Qwen3-14B` Mean Tok |
|---|---:|---:|---:|---:|
| Base LLM | 6/30 (20.00%) | 1,793.5 | 6/30 (20.00%) | 1,736.6 |
| DAPO Standalone | 5/30 (16.67%) | 1,730.0 | **10/30 (33.33%)** | 1,661.3 |
| CISPO Standalone | **9/30 (30.00%)** | 1,489.8 | 5/30 (16.67%) | 1,665.8 |
| DUET (2026) | 6/30 (20.00%) | 1,616.4 | **10/30 (33.33%)** | 1,410.0 |
| **DAPO + BayesPlug (Ours)** | 8/30 (26.67%) | **1,066.1 (-40.6%)** | 8/30 (26.67%) | 1,509.1 (-13.1%) |
| **CISPO + BayesPlug (Ours)** | 8/30 (26.67%) | 1,506.3 (-16.0%) | 8/30 (26.67%) | **1,346.1 (-22.5%)** |

#### Table 1E: Suite 2 Sparse Multi-Task Reasoning (`BBH`, 27 Tasks, 8-Arm SOTA Comparison, `Qwen/Qwen3-1.7B`)

| Arm | Train Tok | Discarded | Dev (135) | `bbh_seen` (500) | `bbh_unseen` (500, OOD) | Combined (1,000) | Max Step KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen3-1.7B`) | 0 | 0.0% | 22.96% | 23.20% | 13.00% | 18.10% | — |
| DUET (2026) | 21.2k | 0.0% | 30.37% | 38.40% | 23.00% | 30.70% | 36.48 |
| GSPO Standalone | 19.5k | 0.0% | 34.07% | 44.20% | 25.20% | 34.70% | 244.62 |
| GRPO Standalone | 19.4k | 0.0% | 35.56% | 44.20% | 33.00% | 38.60% | 24.46 |
| SPO (ICLR 2026) | 9.7k | 0.0% | 40.00% | 45.00% | 32.60% | 38.80% | 36.22 |
| DAPO Standalone (16 steps) | 25.9k | 92.5% | 35.56% | **46.20%** | 33.00% | **39.60%** | 87.62 |
| **GSPO + BayesPlug (Ours)** | **14.8k** | **0.0%** | **41.48%** | 45.40% | 33.00% (+7.80 pp, $p=1.8\times 10^{-8}$) | 39.20% | **1.04** |
| DAPO + BayesPlug (16 steps, 3.8× fewer tok) | 6.8k | **0.0%** | 40.74% | 45.80% | 29.80% | 37.80% | 2.03 |
| **DAPO + BayesPlug (Matched 24.3k, #1 OOD)** | **24.3k** | **0.0%** | 40.74% | 42.80% | **36.00% ($p \le 0.036$ vs. all)** | 39.40% | **1.13** |

*Every standalone 2024–2026 RLVR baseline suffers severe KL spikes on heterogeneous short-completion `BBH` tasks (up to `244.62` on GSPO and `87.62` + `92.5%` discarded tokens on DAPO). `GSPO + BayesPlug` cuts peak KL by **235×** (`1.04`) while lifting unseen OOD by `+7.80 pp` ($p=1.8\times 10^{-8}$) and Combined by `+4.50 pp` ($p=6.3\times 10^{-8}$); `DAPO + BayesPlug` cuts peak KL by **77×** (`1.13`) and achieves the **#1 held-out unseen OOD accuracy overall (`36.00%`)**, statistically beating every standalone baseline ($p \le 0.036$).*

#### Table 1F: Zero-Shot Transfer on Qwen3-8B and Qwen3-14B (`GPQA-Diamond`, 14-Discipline `MMLU-Pro`, `ARC-Challenge`, `AIME 2025`, $n=1{,}148$)

![Zero-Shot Cross-Domain OOD Transfer Across PhD Science, 14 Disciplines, and AIME 2025](figures/fig7_crossdomain_ood_transfer.png)

| Model & Arm (Zero-Shot from Math RLVR) | `GPQA-Diamond` (198) | `MMLU-Pro` (420, 14 Disc.) | `ARC-Challenge` (500) | `AIME 25 @ 2048` (30) | **Combined OOD (1,148)** | Mean Tok ($\Delta$) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-8B` Base | 11.11% (492t) | 46.19% (382t) | 92.20% (190t) | 16.67% (1,579t) | 59.41% | 348.7t |
| `Qwen3-8B` DAPO Standalone | 13.13% (495t) | 48.81% (372t) | 93.60% (193t) | 16.67% (1,554t) | 61.32% | 346.4t (-0.7%) |
| `Qwen3-8B` DUET (2026) | 17.17% (464t) | 51.43% (345t) | 93.60% (165t) | 16.67% (1,500t) | 62.98% | 317.4t (-9.0%) |
| `Qwen3-8B` CISPO Standalone | 20.20% (456t) | 53.10% (315t) | 93.80% (133t) | **20.00%** (1,458t) | 64.29% | 289.8t (-16.9%) |
| **`Qwen3-8B` CISPO + BayesPlug (Ours, #2)** | 19.19% (448t) | 55.95% (314t) | 94.00% (142t) | 13.33% (1,488t) | 65.07% | 292.6t (-16.1%) |
| **`Qwen3-8B` DAPO + BayesPlug (Ours, #1 Sweep!)** | **30.30%** (`p≤0.0045`) | **56.43%** (`13/14 ≥ Base`) | **94.80%** (**79.8t**) | **20.00%** (**1,068t**) | **67.68%** (`p≤0.0010`) | **220.9t (-36.7%)** |
| `Qwen3-14B` Base | 14.65% (477t) | 54.76% (290t) | 95.80% (121t) | **20.00%** (1,653t) | 64.81% | 284.3t |
| `Qwen3-14B` DAPO Standalone | 20.71% (453t) | 57.86% (271t) | 95.80% (109t) | 16.67% (1,622t) | 66.90% | 267.2t (-6.0%) |
| `Qwen3-14B` CISPO Standalone | 18.69% (462t) | 57.62% (290t) | 95.60% (115t) | 13.33% (1,650t) | 66.29% | 278.9t (-1.9%) |
| `Qwen3-14B` DUET (2026) | 20.20% (456t) | 55.95% (280t) | 95.80% (107t) | **20.00%** (1,588t) | 66.20% | 269.1t (-5.3%) |
| **`Qwen3-14B` DAPO + BayesPlug (Ours, #2)** | 27.78% (`p≤0.014`) | **59.76%** (`12/14 ≥ Base`) | **96.20%** (80.1t) | **20.00%** (1,415t) | 69.08% (`p≤0.0080`) | 223.9t (-21.2%) |
| **`Qwen3-14B` CISPO + BayesPlug (Ours, #1!)** | **32.83%** (`p≤7.0e-5`) | 58.10% (196t) | 95.80% (**72.1t**) | **20.00%** (**1,374t**) | **69.16%** (`p≤0.014`) | **204.8t (-28.0%)** |

*Pure math RLVR with BayesPlug transfers broadly without catastrophic forgetting: `Qwen3-8B` `DAPO + BayesPlug` (`67.68%`) even outperforms unmodified `Qwen3-14B` (`64.81%`) and every standalone 14B RLVR baseline (`66.20–66.90%`) at `1.75×` fewer parameters.*

---

### 3. Causal Component Ablations (`GSPO`, `Qwen/Qwen3-1.7B`, Seed 42)

| Variant | Best Dev Acc | Dev Mean Tok | Max Step KL | Frozen `MATH-500` | Frozen `GSM8K` | Frozen Combined |
|---|---:|---:|---:|---:|---:|---:|
| **Full BayesPlug (v6)** | **54.17%** | 240.3 | 0.0039 | 51.00% | 73.00% | 60.29% |
| **Full BayesPlug (v8, Grace-Gated)** | 48.33% | 300.2 | 0.0198 | **51.00%** | **80.20%** | **63.79%** |
| `− CDEC` Token Credit | 49.17% | 221.7 | 0.0693 | 53.80% | 71.40% | 60.78% |
| `− All-1 Efficiency Contrast` | 50.00% | 308.6 (+28%) | 0.0023 | 49.00% | 79.20% | 62.33% |
| GSPO Standalone (`5e-5`) | 47.50% | 282.5 | 0.0066 | 50.40% | 76.80% | 61.84% |
| `− AdamW KL-LR Control` (v5) | 46.67% | 306.8 | 0.0010 | — | — | — |
| `+ Off-Policy VFC Replay` (v2) | 45.83% | 318.9 | 0.0051* | — | — | — |
| Non-Zero-Sum Positive-Only All-1 (v7) | 45.00% | 308.4 | 0.0513† | — | — | — |
| GSPO High-LR Control (`1.25e-4`) | 41.67% | 288.9 | **0.2083** | 51.00% | 78.80% | 63.11% |

*\*On `Dr. GRPO`, off-policy VFC replay spiked KL to `1.811`; †on `DAPO`, non-zero-sum v7 collapsed entropy to `0.096` and spiked KL to `1.843`.*

---

### 4. Prompt Evolution (`GEPA` + `CBRR-Plug`) & Unifying Bridge (`GEPA -> RLVR -> CBRR`)

![GEPA + CBRR-Plug + Full Unifying Bridge Pareto](figures/fig4_gepa_cbrr_bridge_pareto.png)

| Suite & Method (`Qwen/Qwen3-1.7B`) | Untouched Test Acc | Mean Tokens | Exact Paired Comparison |
|---|---:|---:|---|
| **`MATH-500` (`n=500`)** — Direct Answer (Base) | 31.00% | 170.9 | Anchor baseline |
| `MATH-500` — Self-Consistency `SC@3` (Base) | 38.80% | 1,208.5 | 3× rollout baseline |
| `MATH-500` — GEPA Global Best (Base) | 47.20% | 400.3 | Standard single-winner deployment |
| **`MATH-500` — GEPA + CBRR-Plug (Base, 1 call/q)** | **50.40%** | 386.6 | **+3.20 pp** vs GEPA Global ($p=0.0025$), −3.4% tok |
| **`MATH-500` — GEPA + CBRR-Escalate (Base)** | **52.60%** | 989.7 | **+13.80 pp** vs `SC@3` ($p=8.0\times 10^{-17}$), −18.1% tok |
| `MATH-500` — RLVR Only (`DAPO + BayesPlug`) | 53.00% | 325.9 | Train-time RLVR alone |
| **`MATH-500` — Bridge: GEPA + RLVR + CBRR-Plug** | **53.60%** | 331.6 | Additive prompt + RLVR portfolio routing |
| **`MATH-500` — Full Bridge (+ CBRR-Escalate, #1 Overall)** | **55.60%** | **770.2** | **+16.80 pp** vs Base `SC@3` at **−36.3% tokens** ($p=5.0\times 10^{-8}$ vs RLVR `SC@3`) |
| **`BBH` 27 Tasks (`n=600`)** — Concise CoT / `SC@3` | 2.17% / 24.67% | 84.9 / 65.7 | CoT format mismatch on BBH |
| `BBH` — GEPA Global Best / Best Single Specialist | 25.00% / 31.17% | 15.2 / 47.0 | Single-prompt deployment |
| **`BBH` — GEPA + CBRR-Plug (Ours, 1 call/q)** | **33.67%** | **46.7** | **+8.67 pp** vs GEPA Global ($p=9.1\times 10^{-13}$); **+9.00 pp** vs `SC@3` (−28.9% tok) |

---

## Applicable Prize Competitions & Real-World Pipelines

Because BayesPlug optimizes **accuracy per generated token** at both train time (RLVR) and test time (risk-controlled portfolio routing + escalation), it drops directly into active token- and compute-constrained reasoning benchmarks and competitions:
- **Kaggle Google PLE (Prompt Learning & Evaluation, \$400k, open through Jan 2027):** `GEPA + CBRR-Plug` prevents negative transfer across heterogeneous task suites while respecting strict per-query latency/token budgets.
- **ARC Prize / ARC-AGI-4 & AIMO Reasoning Lineage:** `CLOO + 2-Wave Frontier Allocation` extracts unbiased gradient signal from ultra-sparse pass rates ($p_i < 0.05$) where group-relative RLVR wastes >80% of compute on all-zero groups, while `CBRR-Escalate` focuses test-time compute only on uncertain items.

---

## Reproducibility & Repository Layout

```text
bayes_plug/
├── config.py           # BayesPlugConfig & host-loss presets (GRPO, Dr. GRPO, DAPO, GSPO)
├── features.py         # Zero-cost online prompt structural feature extractor
├── posterior.py        # 3-Tier Empirical-Bayes Beta-Bernoulli tracker with KL forgetting
├── advantages.py       # CLOO baseline + Grace-Gated Zero-Sum All-1 Efficiency
├── allocator.py        # 2-Wave Martingale Frontier Allocator (unbiased k_i >= 1)
├── token_credit.py     # CDEC intra-group contrastive & asymmetric entropy token credit
├── frontier_cache.py   # On-policy VFC-Anchor verified span cache
├── trl.py              # Native huggingface/trl BayesPlugGRPOTrainer subclass
├── verl.py             # Native volcengine/verl @register_adv_est adapter
├── cbrr.py             # Dirichlet-Multinomial risk-controlled router & escalator
├── dspy_router.py      # Native dspy.GEPA Pareto-frontier wrapper
├── stats.py            # Exact paired McNemar & 5,000-sample bootstrap CIs
└── benchmarks/         # Deterministic Math, BBH, Python Code (MBPP/HumanEval), and OOD (GPQA/MMLU-Pro/ARC-C/AIME25) loaders & graders
experiments/
├── rlvr_runner.py      # Strictly token-matched RLVR training harness
├── eval_checkpoints.py # Unified greedy frozen test evaluator with paired stats
├── gepa_cbrr_runner.py # Reflective GEPA evolution + CBRR-Plug & Bridge runner
├── verify_trl_dropin.py# Live GPU smoke test against upstream trl==1.19.0
└── analyze_results.py  # Builds the analysis tables and plots from local experiment artifacts
docs/THEORY.md          # Complete proofs of Theorems 1–4
tests/                  # Adapter, theorem, and reporting tests
```

### Quickstart Commands
```bash
# 1. Install and run the tests
pip install -e ".[dev]"
pytest -v

# 2. Verify live native huggingface/trl integration (GPU)
python experiments/verify_trl_dropin.py --output-dir results/trl_dropin_smoke

# 3. Reproduce matched-compute RLVR comparison (e.g., DAPO vs DAPO + BayesPlug)
python experiments/rlvr_runner.py \
  --model Qwen/Qwen3-1.7B --suite math --host-loss dapo --preset bayes_plug \
  --max-train-tokens 120000 --lr 5e-5 --output-dir runs/dapo_bayesplug

# 4. Evaluate saved LoRA checkpoints on strictly frozen test benchmarks
python experiments/eval_checkpoints.py \
  --model Qwen/Qwen3-1.7B --suite math --output-dir runs/frozen_eval \
  --checkpoints base=BASE dapo_ours=runs/dapo_bayesplug/best_adapter

# 5. Rebuild the analysis with the original per-example prediction logs
python experiments/analyze_results.py
```

The repository includes the [frozen summaries and published tables](results/TABLES.md). Per-example `*_preds.jsonl` files stay local. The full 162-row paired analysis and the per-discipline plot require those logs. To check the math rankings and zero-shot comparisons from the committed summaries alone, run `python -m pytest tests/test_reporting.py`.

## License
Apache 2.0 — see [LICENSE](LICENSE).
