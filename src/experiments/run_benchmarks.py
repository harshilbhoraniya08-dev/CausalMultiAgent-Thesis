from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestCentroid

from src.math.dr_uplift import CrossFittedDRLearner
from src.math.evaluators import evaluate_policy_off_policy, evaluate_incremental_lift_vs_control
from src.math.optimizer import solve_cohort_milp
from src.math.safegate import verify_policy_with_safe_gate
from src.agents.orchestrator import ClosedLoopOrchestrator, CampaignBrief

def assign_test_cohorts(
    val_df: pd.DataFrame,
    val_cohort_ids: np.ndarray,
    test_df: pd.DataFrame,
    feature_cols: list[str])-> np.ndarray:

    """Maps held-out test customer to fitted micro-cohorts in standardized feature space."""
    scaler = StandardScaler()
    X_val_std = scaler.fit_transform(val_df[feature_cols].to_numpy())
    X_test_std = scaler.transform(test_df[feature_cols].to_numpy())

    nc = NearestCentroid()
    nc.fit(X_val_std, val_cohort_ids)
    return nc.predict(X_test_std).astype(int)

def build_cohort_matrix(
    base_cohort_df: pd.DataFrame,
    test_cohort_ids: np.ndarray) -> pd.DataFrame:
    """Update cohort population counts N_m to reflect the held-out test split."""
    df = base_cohort_df.copy()
    counts = pd.Series(test_cohort_ids).value_counts().to_dict()
    df["N_m"] = df["cohort_id"].astype(int).map(lambda cid: int(counts.get(cid, 0)))
    return df

def run_all_benchmarks(data_dir: Path = Path("data/processed"), out_dir: Path = Path("results")) -> None:
  out_dir.mkdir(parents=True, exist_ok=True)

  
  train_df = pd.read_parquet(data_dir / "train.parquet")
  val_df = pd.read_parquet(data_dir / "val.parquet")
  test_df = pd.read_parquet(data_dir / "test.parquet")
  base_cohort_df = pd.read_parquet(data_dir / "Cohort_Matrix.parquet")
  val_cohort_ids = np.load(data_dir / "val_cohort_ids.npy")
  feature_cols = (data_dir / "feature_cols.txt").read_text().splitlines() 

  #1. Fit 5-fold Cross-Fitted Doubly-Robust CATE learner on train.parquet
  learner = CrossFittedDRLearner(n_splits=5, seed=42).fit(
      train_df[feature_cols].to_numpy(),
      train_df["T"].to_numpy(),
      train_df["Y_spend"].to_numpy(),
      )

  mu_hat_test = learner.predict_outcomes(test_df[feature_cols].to_numpy())
  T_test = test_df["T"].to_numpy()
  Y_test = test_df["Y_spend"].to_numpy()
  n_test = len(test_df)
  unit_costs = np.array([0.0, 0.05, 0.05], dtype=float)

  #2. Map held-out test customers into the M=200 micro-cohorts
  test_cohort_ids = assign_test_cohorts(val_df, val_cohort_ids, test_df, feature_cols)
  test_cohort_df = build_cohort_matrix(base_cohort_df, test_cohort_ids)


  #3 Head-to-Head Policy Comparison at B = $500.00 (max 10,000 impression at $0.05)
  budget = 500.0
  max_treadted = int(budget // 0.05)
  rng = np.random.default_rng(42)
  rand_idx = rng.choice(n_test, size=min(max_treadted, n_test), replace=False)

  pi_control = np.zeros(n_test, dtype=int)
  pi_mens = np.zeros(n_test, dtype=int)
  pi_mens[rand_idx] = 1
  pi_womens = np.zeros(n_test, dtype=int)
  pi_womens[rand_idx] = 2

  alloc_greedy = solve_cohort_milp(
      cohort_df=test_cohort_df,
      val_cohort_ids=test_cohort_ids,
      budget_limit=budget,
      risk_aversion_lambda = 0.0,
      unit_costs=(0.05,0.05),
      max_arm_share=(0.60, 0.60)
  )

  orchestrator = ClosedLoopOrchestrator(
      cohort_df=test_cohort_df,
      val_cohort_ids=test_cohort_ids,
      T_logged=T_test,
      Y_logged=Y_test,
      propensities=learner.propensities_,
      mu_hat=mu_hat_test,
      unit_costs=unit_costs,
      n_boot=500,
      seed=42
  )

  outcome_proposed = orchestrator.run(
      CampaignBrief(
          campaign_name="Test_Set_Proposed_500",
          total_budget=budget,
          risk_profile="balanced",
          max_arm_share=(0.60, 0.60),
          min_lcb_threshold=0.0
      )
  )

  policies = {
      "0. Zero-Spend COntrol": pi_control,
      "1. Blanket Mens E-mail (Capped)": pi_mens,
      "2. Blanket Womens E-Mail (Capped)":pi_womens,
      "3. Greedy MILP (lambda=0.0)":alloc_greedy.user_policy,
      "4. Proposed Risk-Aware MILP + SafeGate": outcome_proposed.final_policy
  }

  baseline_rows =[]
  for name, pi in policies.items():
    gate = verify_policy_with_safe_gate(
        T_logged=T_test,
        Y_logged=Y_test,
        pi_target=pi,
        propensities=learner.propensities_,
        mu_hat=mu_hat_test,
        budget_limit=budget,
        unit_costs = unit_costs,
        min_lcb_threshold=0.0,
        n_boot=500,
        seed=42
    )
    spend = float(np.sum(unit_costs[pi]))
    baseline_rows.append(
        {
            "Policy":name,
            "Treadted_Users":int(np.sum(pi > 0)),
            "Total_Spend ($)": round(spend,2),
            "DR_net_Lift ($)": round(gate.total_incremental_net_lift, 2),
            "Lift_Per_User ($)": round(gate.incremental_net_lift_per_user, 4),
            "LCB_95 ($/user)": round(gate.lcb_95, 4),
            "UCB_95 ($/user)": round(gate.ucb_95, 4),
            "SafeGate_Approved": gate.approved

        }
    )

  baseline_df = pd.DataFrame(baseline_rows)
  baseline_df.to_csv(out_dir / "test_baseline_comparison.csv", index=False)
  print("##### Held-Out Test set Policy Comparison (B = $500.00) #####")
  print(baseline_df.to_string(index=False))

  #4. Risk-Return Pareto Frontier Sweep across Budgets & Lambdas
  budgets = [250.0, 500.0, 750.0]
  lambdas = [0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.5]
  pareto_rows = []

  for b in budgets:
    for lam in lambdas:
      alloc = solve_cohort_milp(
          cohort_df=test_cohort_df,
          val_cohort_ids=test_cohort_ids,
          budget_limit=b,
          risk_aversion_lambda=lam,
          unit_costs=(0.05, 0.05),
          max_arm_share=(0.60, 0.60)
      )
      gate = verify_policy_with_safe_gate(
          T_logged=T_test,
          Y_logged=Y_test,
          pi_target=alloc.user_policy,
          propensities = learner.propensities_,
          mu_hat=mu_hat_test,
          budget_limit=b,
          unit_costs=unit_costs,
          min_lcb_threshold=0.0,
          n_boot=400,
          seed=42
      )
      pareto_rows.append(
          {
              "Budget ($)": b,
              "Lambda": lam,
              "Spend ($)": alloc.total_spend_cost,
              "ExAnte_Net_Lift ($)": alloc.expected_net_lift,
              "OPE_net_lift ($)": round(gate.total_incremental_net_lift, 2),
              "LCB_95 ($/user)": round(gate.lcb_95, 4),
              "UCB_95 ($/user)": round(gate.ucb_95, 4),
              "Approved": gate.approved 
          }
      )

  pareto_df = pd.DataFrame(pareto_rows)
  pareto_df.to_csv(out_dir / "test_pareto_frontier.csv", index=False)
  print("\n#### Risk-Return Pareto Frontier Summary ####")
  print(pareto_df.to_string(index=False))

  #5 Plot Publication-Ready Pareto Frontier Figure
  fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=180)
  for b in budgets:
    sub = pareto_df[pareto_df["Budget ($)"] == b]
    ax.plot(sub["LCB_95 ($/user)"], sub["OPE_net_lift ($)"], marker = "o", linewidth=2, label=f"Budget = ${int(b)}")
    for _, row in sub.iterrows():
      ax.annotate(
          f"λ = {row['Lambda']}",
          (row["LCB_95 ($/user)"], row["OPE_net_lift ($)"]),
          textcoords="offset points",
          xytext=(5,5),
          fontsize=8
      )
  ax.axvline(0.0, color="crimson", linestyle="--", linewidth=1.2, label="Safe Gate Threshold (LCB_95)= $0.00")
  ax.set_title("Out-of-sample Risk-Return Pareto Frontier (Held-Out test set)", fontsize=12, fontweight="bold")
  ax.set_xlabel("Worst-Case Downside Guarantee: 95% Lower Confidence Bound ($/user)", fontsize=10)
  ax.set_ylabel("Doubly-Robust Incremental Net Lift ($)", fontsize=10)
  ax.grid(True, linestyle=":", alpha=0.6)
  ax.legend(frameon=True)
  plt.tight_layout()
  fig.savefig(out_dir / "pareto_frontier_test.png")
  print(f"\nSaved benchmark CSVs and pareto plot to: {out_dir.resolve()}")


if __name__ == "__main__":
  run_all_benchmarks()
