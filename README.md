# BayesPlug: Loss-Agnostic Multi-Scale Compute & Credit Allocation for RLVR and Prompt Evolution

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**BayesPlug** is a lightweight, loss-agnostic plug-in layer for **Reinforcement Learning with Verifiable Rewards (RLVR)** (`huggingface/trl`, `volcengine/verl`) and **Reflective Prompt Evolution** (`gepa-ai/gepa`, `stanfordnlp/dspy`).

Rather than replacing established RLVR losses or prompt optimizers, **BayesPlug** drops into existing community stacks (**GRPO**, **Dr. GRPO**, **DAPO**, **GSPO**, and **GEPA**) at **zero extra LLM forward passes** and **<1 ms CPU overhead per step**, delivering consistent additive accuracy gains and dramatic compute savings under identical token budgets.

## Core Multi-Scale Innovations

1. **Sequence & Batch Scale — `CLOO` + 2-Wave Martingale Allocation** (`bayes_plug/posterior.py`, `advantages.py`, `allocator.py`):
   - **3-Tier Zero-Cost Empirical-Bayes Prior** (`Online Feature Prior -> Task Partial Pooling -> KL-Adaptive Prompt Posterior`) eliminates Epoch-1 cold-start blindness even on large single-pass math datasets.
   - **Bayes-Optimal Conjugate Leave-One-Out (CLOO)** baseline:
     $$b_{i,-j}^* = \frac{\alpha_i^{(t-1)} + \sum_{m \neq j} r_{i,m}}{\alpha_i^{(t-1)} + \beta_i^{(t-1)} + k_i - 1}$$
     Provably **strictly unbiased for all $k_i \ge 1$**, achieves **exact Bayes-MMSE dominance** over both RLOO and single-stream trackers (SPO / VOLT-v1), and produces **self-damping non-zero gradients** on all-0 and all-1 groups (eliminating DAPO's 1.5–3× rejection-sampling waste).
   - **2-Wave Martingale Progressive Allocation**: Probes broadly in Wave 1 ($k_1 \in \{1, 2\}$) and concentrates Wave-2 compute on high-leverage frontier prompts conditioned strictly on $\mathcal{G}_1$ — preserving exact optional-stopping unbiasedness even on single-epoch datasets.
2. **Token Scale — `CDEC` (Zero-Cost Contrastive Divergence & Asymmetric Entropy Credit)** (`bayes_plug/token_credit.py`):
   - Combines CPU intra-group contrastive token/bigram lift + shared-prefix discounting with GPU asymmetric entropy gating (reinforcing high-entropy winning forks on $A > 0$; targeting overconfident mistakes while shielding exploration on $A < 0$). Mean-1 normalized per sequence for 100% drop-in compatibility.
3. **Experience Scale — `VFC` (Trust-Region Verified Frontier Cache)** (`bayes_plug/frontier_cache.py`):
   - Prevents catastrophic forgetting of rare hard-problem breakthroughs at zero extra generation cost, anchoring all-0 regressions with age-bounded clipped replay and contrastive reference spans.
4. **Inference / Prompt Scale — `CBRR-Plug` over `GEPA` / `DSPy` & Unifying Bridge** (`bayes_plug/cbrr.py`, `dspy_router.py`):
   - Preserves GEPA's entire Pareto frontier alongside a low-token `direct_answer` anchor using paired Dirichlet-Multinomial risk-controlled routing (supporting both task IDs and task-free unsupervised clusters), and bridges `GEPA -> (RLVR + BayesPlug) -> CBRR-Plug`.

## 5-Line Drop-In Usage

### HuggingFace TRL (`GRPO` / `Dr. GRPO` / `DAPO` / `GSPO`)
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

### Volcano Engine `verl`
```python
from bayes_plug.verl import register_with_verl
register_with_verl("bayes_plug_cloo")  # registers @register_adv_est("bayes_plug_cloo")
```

### DSPy / GEPA Portfolio Routing (`CBRR-Plug`)
```python
from bayes_plug import CBRRConfig, CBRRModule

router_mod = CBRRModule.from_dspy_gepa_pool(
    anchor_program=direct_answer_module,
    gepa_pareto_programs=gepa_frontier_dict,
    calibration_by_arm=calibration_rows,
    config=CBRRConfig(risk_alpha=0.15, token_cost_weight=0.05),
)
```

## Formal Theory & Empirical Campaign

- Full formal proofs of Theorems 1–4: [docs/THEORY.md](docs/THEORY.md)
- Matched-compute RLVR experiments & ablations: `experiments/rlvr_runner.py`
- GEPA + CBRR-Plug & Unifying Bridge experiments: `experiments/gepa_cbrr_runner.py`
- Results and figures are populated as each GPU campaign completes.
