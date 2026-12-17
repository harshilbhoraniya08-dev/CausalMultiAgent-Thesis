from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

@dataclass
class AllocationResult:
  feasible: bool
  solver_status: str
  budget_limit: float
  risk_aversion_lambda: float
  total_spend_cost: float
  budget_utilization_pct: float
  expected_gross_lift: float
  expected_net_lift: float
  risk_adjusted_objective: float
  arm_1_users: int
  arm_2_users: int
  control_users: int
  cohort_actions: list[int]
  user_policy: np.ndarray


  def summary_dict(self) -> dict:
    d = asdict(self)
    d.pop("user_policy")
    d.pop("cohort_actions")
    return d

def solve_cohort_milp(
    cohort_df: pd.DataFrame,
    val_cohort_ids: np.ndarray,
    budget_limit: float =500.0,
    risk_aversion_lambda: float = 0.5,
    unit_costs: tuple[float, float] = (0.05, 0.05),
    max_arm_share: tuple[float, float] = (0.60, 0.60)) -> AllocationResult:

    """
    Solves exact MIexed integer liner program (MILP) via SciPy HIGHS over M micro-cohorts.

    Decision variable (2 * M binary variables):

      x = [z_{0,1}, z_{0,2}, z_{1,1}, z_{1,2}........z_{M-1,1}, z_{M-1,2}] in {0,1}^{2M}

    """
    m_cohorts = len(cohort_df)
    n_col = "N_m" if "N_m" in cohort_df.columns else "n_users"
    n_m = cohort_df[n_col].to_numpy(dtype=float)
    n_total = float(np.sum(n_m))

    mu_1 = cohort_df["mu_1" if "mu_1" in cohort_df.columns else "mu_arm1"].to_numpy(dtype=float)
    mu_2 = cohort_df["mu_2" if "mu_2" in cohort_df.columns else "mu_arm2"].to_numpy(dtype=float)
    sig_1 = cohort_df["sigma_1" if "sigma_1" in cohort_df.columns else "sigma_arm1"].to_numpy(dtype=float)
    sig_2 = cohort_df["sigma_2" if "sigma_2" in cohort_df.columns else "sigma_arm2"].to_numpy(dtype=float)

    if unit_costs is not None:
      c_1 = np.full(m_cohorts, float(unit_costs[0]), dtype=float)
      c_2 = np.full(m_cohorts, float(unit_costs[1]), dtype=float)
    elif "cost_1" in cohort_df.columns and "cost_2" in cohort_df.columns:
      c_1 = cohort_df["cost_1"].to_numpy(dtype=float)
      c_2 = cohort_df["cost_2"].to_numpy(dtype=float)
    else:
      c_1 = np.full(m_cohorts, 0.05, dtype=float)
      c_2 = np.full(m_cohorts, 0.05, dtype=float)


    # Risk-adjusted net utiility per cohort-arm: N_m * (mu_{m_t} - lambda * sigma_{m,t} - c_t)
    util_1 = n_m * (mu_1 - risk_aversion_lambda * sig_1 - c_1)
    util_2 = n_m * (mu_2 - risk_aversion_lambda * sig_2 - c_2)

    # SciPy milp minimizes c^T x, so negate utilities
    c_obj = np.empty(2 * m_cohorts, dtype=float)
    c_obj[0::2] = -util_1
    c_obj[1::2] = -util_2

    # Builiding the constrint matrix A with (M + 3) rows:
    # Rows 0.. M-1: Mutual exclusivity z_{m,1} + z_{m,2} <= 1
    # Rows M      : total spend budget sum_m N_m * (c_1 z_{m_2}) <= budget_limits
    # Row M+1     : Arm 1 exposure cap sum_m  N_m z_{m,1} <= max_arm_share[0] * n_total
    # Row M+2     : Arm 2 exposure cap sum_m  N_m z_{m,2} <= max_arm_share[1] * n_total

    n_constraints = m_cohorts + 3
    A = np.zeros((n_constraints, 2* m_cohorts), dtype=float)
    ub = np.zeros(n_constraints, dtype=float)
    lb = np.full(n_constraints, -np.inf, dtype=float)

    for m in range(m_cohorts):
      A[m, 2 * m] = 1.0
      A[m, 2 * m + 1] = 1.0
      ub[m] = 1.0

    #Budget row
    A[m_cohorts, 0::2] = n_m * c_1
    A[m_cohorts, 1::2] = n_m * c_2
    ub[m_cohorts] = float(budget_limit)

    #Arm 1 exposure cap
    A[m_cohorts + 1, 0::2] = n_m
    ub[m_cohorts + 1] = float(max_arm_share[0]) * n_total

    A[m_cohorts + 2, 1::2] = n_m
    ub[m_cohorts + 2] = float(max_arm_share[1]) * n_total

    constraints = LinearConstraint(A, lb=lb, ub=ub)
    bounds = Bounds(lb=np.zeros(2 * m_cohorts), ub = np.ones(2 * m_cohorts))
    integrality = np.ones(2 * m_cohorts, dtype=int)

    res = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=constraints)

    if not res.success or res.x is None:
      return AllocationResult(
          feasible=False,
          solver_status=str(res.message),
          budget_limit=round(budget_limit, 2),
          risk_aversion_lambda=risk_aversion_lambda,
          total_spend_cost=0.0,
          budget_utilization_pct=0.0,
          expected_gross_lift=0.0,
          expected_net_lift = 0.0,
          risk_adjusted_objective = 0.0,
          arm_1_users = 0,
          arm_2_users = 0 ,
          control_users = int(n_total),
          cohort_actions = [0] * m_cohorts,
          user_policy = np.zeros(len(val_cohort_ids), dtype=int)
          )

    z = np.rint(res.x).astype(int)
    z_1 = z[0::2]
    z_2 = z[1::2]

    #Map Cohort decisions {0,1,2} back to every customer in val_cohort_ids
    cohort_actions = np.where(z_1 == 1,1, np.where(z_2 == 1,2,0)).astype(int)
    ids = cohort_df["cohort_id"].to_numpy(dtype=int)
    if ids.min() == 1 and int(np.min(val_cohort_ids)) == 0:
      ids = ids - 1
    cohort_id_to_action = dict(zip(ids, cohort_actions))
    user_policy = np.array([cohort_id_to_action.get(int(cid),0) for cid in val_cohort_ids], dtype=int)

    total_cost = float(np.sum(n_m * (c_1 * z_1+ c_2 * z_2)))
    gross_lift = float(np.sum(n_m * (mu_1 * z_1 + mu_2 * z_2)))
    net_lift = gross_lift - total_cost
    risk_adj = float(-res.fun)

    arm_1_users = int(np.sum(n_m[z_1 == 1]))
    arm_2_users = int(np.sum(n_m[z_2 == 1]))

    control_users = int(n_total) - arm_1_users - arm_2_users

    return AllocationResult(
        feasible=True,
        solver_status="OPTIMAL",
        budget_limit=round(budget_limit, 2),
        risk_aversion_lambda=risk_aversion_lambda,
        total_spend_cost=round(total_cost, 2),
        budget_utilization_pct=round(100.0 * total_cost / max(budget_limit, 1e-9), 2),
        expected_gross_lift=round(gross_lift, 2),
        expected_net_lift = round(net_lift, 2),
        risk_adjusted_objective = round(risk_adj, 2),
        arm_1_users = arm_1_users,
        arm_2_users = arm_2_users ,
        control_users = control_users,
        cohort_actions = cohort_actions.tolist(),
        user_policy = user_policy
    )
