# Cost-Governed Closed-Loop Multi-Agent Decision-Support System for Marketing Budget Allocation support System

Master's Dissertation (M599) — *From Pilot to Production: Design and Evaluation of a Cost-Governed Closed-Loop Multi-Agent Decision-Support System for Marketing Budget Allocation in German Industries.*

# Overview 

when enterprice marketing campaign face extreme conversion sparsity (~99.1% zero spend outcomes), standard two stage "predict then optimze" pipline suffer from then **Optimizer Winner's curse**: Mixed-intger Linear Programming (MILP) solvers treat noisy cConditional average Treatment Effect (CATE) point estimates as deterministic truth , over-allocation capital to high variance cohorts.

This repository implements a **Closed loop, cost governed architecture** that  operationally decouples offline causal infernece from online multi-agent policy governance:

1. **offline Batch Casual Ml (CrossFittedDRLearner):** 5-fold cross fitted Doubly Robust estimation powered by LightGBM nusiance model on the HIllstrom MineThatData benchmark (N = 64000) , aggregated into $c = 200$ validation -calibrated behvioural cohhorts bootstrap epistemic standard errors.
2. **Uncertainty-Penalized MILP optimizer (scipy.optimize.milp)**: Allocates budget across cohorts and email treatment arms under contact-cost , budget-celing and arm-diversification constrints.
3. **Adverarial mutli agent Debate**: Role asymmetric negotiation between a **Growth CMO** and a **Risk CRO**, synthesized by a **Portfolio Mediator** and validated via **pydantic V2** (StrategicDecisionScema)
4. **Deterministic Safe Gate**: Non parametric 400-replicate bootstrap 5th percentile lower confidence bound verification that vetoes unsafe allocatiopn and feeed shortfall telematry back across deliberation round.

----------------

## Key Resullts (Held on Hillstrom BenchMark)


* **Pareto Risk–Return Frontier:** Unpenalized optimization ($\lambda = 0.00$) yields negative worst-case returns ($\text{LCB}_{95} \in [-\$0.3519, -\$0.0717]/\text{user}$ across budgets \$250–\$750). Strictly positive worst-case return emerges only at high risk aversion ($\lambda \ge 1.38$; $\lambda = 1.50$ in the benchmark grid) across high-SNR cohorts.
* **Architectural Ablation (`DACH_Growth_500`):** `Adversarial_Debate_MAS` converges in **2 rounds** (vs. 3 for `Single_LLM_Strategist`), achieving **\$55.60** active spend, **+\$1,163.41** ex-ante net lift, and **+\$0.02851/user** $\text{LCB}_{95}$.
* **Capital Preservation (`DACH_Strict_Margin_500`):** Under an unattainable $\tau_{\text{LCB}} = +\$0.150/\text{user}$ hurdle, the Safe Gate deterministically vetoes all candidate proposals across 6 rounds (`FAILED_TO_CONTROL_SAFE_MODE`, **\$0.00** authorized spend).


# Repository Sturcture

.
├── conftest.py                         # Adds project root to sys.path for pytest
├── requirements.txt                    # Python dependencies
├── data/
│   ├── raw/
│   │   └── hillstrom.csv               # Raw Hillstrom RCT dataset (64,000 rows)
│   └── processed/                      # Train/Val/Test splits, Cohort Matrix, DR caches
├── src/
│   ├── math/
│   │   ├── prepare_data.py             # Feature encoding & stratified train/val/test splits
│   │   ├── dr_uplift.py                # 5-fold CrossFittedDRLearner & 20x bootstrap ensemble
│   │   ├── cohorts.py                  # M=200 micro-cohort aggregation (Cohort_Matrix.parquet)
│   │   ├── optimizer.py                # HiGHS MILP solver over M micro-cohorts
│   │   ├── evaluators.py               # IPW, SNIPS, DR-OPE & incremental lift vs. control
│   │   └── safegate.py                 # Budget + 95% LCB statistical safety gate
│   ├── agents/
│   │   ├── orchestrator.py             # ClosedLoopOrchestrator & default rule strategist
│   │   ├── llm_agent.py                # BriefParserAgent, LLMStrategistAgent, GovernanceAuditorAgent
│   │   └── debate_agents.py            # MultiAgentDebateStrategist & ManagerCampaignConsole
│   └── experiments/
│       ├── run_benchmarks.py           # Baseline policy comparison & risk-return Pareto sweep
│       ├── run_agent_eval.py           # Rule vs. Single LLM/Telemetry strategist ablation
│       └── run_debate_eval.py          # 3-way agent ablation & interactive manager console
├── test/
│   ├── test_math_proofs.py             # Proofs 1–2: planted uplift recovery & EconML equivalence
│   └── test_solver_and_placebo.py      # Proofs 3–4: MILP invariants & 100x placebo permutation test
└── results/                            # Saved CSVs, executive memos, transcripts, Pareto plot


## Steup & Installation 

---

## Setup & Installation

Requires **Python 3.13** (tested on macOS `arm64`).

### 1. Create and activate the virtual environment
Using `uv` (recommended):
```zsh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Or using standard `venv`:
```zsh
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Optional: Live LLM Backend (OpenRouter)
Agents fall back to deterministic telemetry reasoning when no API key is present. To enable live OpenRouter calls, add a `.env` file in the project root (no quotes on the key name, no spaces around `=`):

```env
OPENROUTER_API_KEY=sk-or-...
# Optional model override:
# OPENROUTER_MODEL=qwen/qwen3.8-27b
```

---

## Data Pipeline (Optional Regeneration)

Pre-computed splits and cohort matrices are already saved in `data/processed/`. To regenerate them from `data/raw/hillstrom.csv`, run from the project root:

```zsh
python -m src.math.prepare_data
python -m src.math.dr_uplift
python -m src.math.cohorts
```

---

## Running Verification Tests

Run the 4 mathematical & statistical verification proofs:

```zsh
pytest -v -s test/
```

* **Proof 1 (`test_proof_1_planted_secret_bonus_recovery`)**: Verifies `CrossFittedDRLearner` recovers a semi-synthetic `+$15.00` treatment bonus on rural Women's E-Mail (`T=2`).
* **Proof 2 (`test_proof_2_ecoml_numerical_equivalance`)**: Verifies correlation against Microsoft `econml.dr.DRLearner`.
* **Proof 3 (`test_proof_3_milp_solver_invariants`)**: Verifies MILP budget adherence, mutual exclusivity, arm exposure caps, zero-budget boundary, and risk-aversion monotonicity.
* **Proof 4 (`test_proof_4_placebo_permutation_false_positive_control`)**: Verifies the 95% LCB Safe Gate rejects $\ge 90\%$ of 100 random treatment permutations.

---

## Running Experiments

Run all experiment scripts as modules from the project root:

### 1. Held-Out Benchmarks & Risk-Return Pareto Frontier
```zsh
python -m src.experiments.run_benchmarks
```
Outputs in `results/`: `test_baseline_comparison.csv`, `test_pareto_frontier.csv`, `pareto_frontier_test.png`.

### 2. Rule-Based vs. Single LLM/Telemetry Strategist Ablation
```zsh
python -m src.experiments.run_agent_eval
```
Outputs in `results/`: `multi_agent_ablation_test.csv`, `executive_decision_memos.md`.

### 3. 3-Way Multi-Agent Ablation & Manager Console
```zsh
# Run both ablation scenarios and manager console (default)
python -m src.experiments.run_debate_eval

# Run ablation table only
python -m src.experiments.run_debate_eval --mode scenarios

# Run manager console with a custom brief
python -m src.experiments.run_debate_eval \
  --mode manager \
  --name "Q1_Balanced_Campaign" \
  --query "We have \$800 for a balanced Q1 campaign. Maximize net profit without losing money (LCB >= 0.0)"
```
Outputs in `results/`: `three_way_agent_ablation_test.csv`, `debate_transcript_sample.json`, `manager_decision_memo.md`.
