import sys
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from src.math.optimizer import solve_cohort_milp
from src.math.evaluators import evaluate_incremental_lift_vs_control
from src.math.safegate import verify_policy_with_safe_gate


def test_proof_3_milp_solver_invariants():
  """
  Proof 3: Formal MILP solver invariants.
  Verifies budget adherence , mutual exclusivity  exposure caps , B=0edge case. and risk-aversion monotonicity (higer lambda -> more conservative allocation).
  """

  data_dir = Path("data/processed")
  cohort_df = pd.read_parquet(data_dir / "Cohort_Matrix.parquet")
  val_cohort = np.load(data_dir/"val_cohort_ids.npy")

  #1. standard budget B = $500, lambda = 0.5
  res_std = solve_cohort_milp(
      cohort_df = cohort_df,
      val_cohort_ids = val_cohort,
      budget_limit = 500.0,
      risk_aversion_lambda = 0.5,
      max_arm_share=(0.50, 0.50)
  )

  assert res_std.feasible, "MILP solver faild on feasible problem"
  assert res_std.total_spend_cost <= 500.0 + 1e-6, f"Budget violated: {res_std.total_spend_cost}"
  assert set(res_std.cohort_actions).issubset({0, 1, 2}), "Invalid cohort actions"
  n_total = len(val_cohort)
  assert res_std.arm_1_users  <= 0.50 * n_total + 1, "Arm 1 exposure cap violated"
  assert res_std.arm_2_users  <= 0.50 * n_total + 1, "Arm 2 exposure cap violated"

  #2. zero-budget boundry condition B = $0 => all Control (0)

  res_zero = solve_cohort_milp(
      cohort_df = cohort_df,
      val_cohort_ids=val_cohort,
      budget_limit=0.0,
      risk_aversion_lambda=0.5
  )

  assert res_zero.total_spend_cost == 0.0
  assert res_zero.arm_1_users == 0 and res_zero.arm_2_users == 0

  #3 Risk-aversion monotonicity: lambda = 2.0 must spend <= lambda = 0.0
  res_aggresive = solve_cohort_milp(cohort_df, val_cohort, budget_limit=500.0, risk_aversion_lambda=0.0)
  res_conservative = solve_cohort_milp(cohort_df, val_cohort, budget_limit=500.0, risk_aversion_lambda=2.0)
  assert res_conservative.total_spend_cost <= res_aggresive.total_spend_cost + 1e-6, (
      "Higher risk aversion lambda should not increase risk spen"
  )

  print(
      f"\n[Proof 3] MILP Optimal Spend: {res_std.total_spend_cost:.2f}/$500.0 | "
      f"Excepted Net Lift: +${res_std.expected_net_lift:.2f} | "
      f"Arm1={res_std.arm_1_users}, Arm2 = {res_std.arm_2_users}, Ctrl={res_std.control_users}"
  )

def test_proof_4_placebo_permutation_false_positive_control():
  """
  Proof 4: 100x Placebo Permutation Test.
  Randomly shuffle logged treatment T so true casual lift is identically zero,
  and verify the 95% LCB Safe Gate rejects fals-positive deployment >= 90% of the time.

  """
  data_dir = Path("data/processed")
  val_df = pd.read_parquet(data_dir / "val.parquet" )
  cohort_df = pd.read_parquet(data_dir / "Cohort_Matrix.parquet")
  val_cohort = np.load(data_dir/ "val_cohort_ids.npy")

  spend_col = "Y_spend" if "Y_spend" in val_df.columns else next(c for c in val_df.columns if "spend" in c.lower())
  Y_logged = val_df[spend_col].to_numpy(dtype=float)
  T_orig = val_df["T"].to_numpy(dtype=int)

  #Optimal $500 MILP Policy
  milp_res = solve_cohort_milp(cohort_df, val_cohort, budget_limit=500.0, risk_aversion_lambda=0.5)
  pi_target = milp_res.user_policy

  #Null baseline outcome predictions (no treatment effect)
  mean_y = float(np.mean(Y_logged))
  mu_null = np.full((len(Y_logged), 3), mean_y, dtype =float)
  propensities = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

  rng = np.random.default_rng(123)
  n_placebos = 100
  false_positives = 0

  for _ in range(n_placebos):
    T_perm = rng.permutation(T_orig)
    gate = verify_policy_with_safe_gate(
        T_logged = T_perm,
        Y_logged=Y_logged,
        pi_target=pi_target,
        propensities=propensities,
        mu_hat=mu_null,
        budget_limit=500.0,
        n_boot=150,
        seed=42
    )
    if gate.approved:
      false_positives += 1

  rejection_rate = 100.0 * (1.0 - false_positives/n_placebos)
  print(f"\n[Proof 4] 100x Placebo Permutation -> Safe Gate Rejection Rate: {rejection_rate:.1f}% (False Positive: {false_positives}/100)")
  assert rejection_rate >= 90.0, f"Expected >= 90% placebo rejection rate, got {rejection_rate:.1f}%"

