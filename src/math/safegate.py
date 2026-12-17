
from dataclasses import dataclass, asdict
import numpy as np
from src.math.evaluators import evaluate_incremental_lift_vs_control

@dataclass
class SafeGateReport:
  approved: bool
  status: str
  incremental_net_lift_per_user:float
  total_incremental_net_lift: float
  lcb_95: float
  ucb_95: float
  total_spend_cost: float
  budget_limit: float
  reason: str

  def to_dict(self) -> dict:
    return asdict(self)

def verify_policy_with_safe_gate(
  T_logged: np.ndarray,
  Y_logged: np.ndarray,
  pi_target: np.ndarray,
  propensities: np.ndarray,
  mu_hat: np.ndarray,
  budget_limit: float,
  unit_costs: np.ndarray | None = None,
  min_lcb_threshold: float = 0.0,
  n_boot:int = 300,
  seed: int = 42) -> SafeGateReport:
  """
  95% Lower confidenev bound (LCB) statical safe gate
  checks:
  1. Uudget feasibility: sum(unit_costs[üi_target]) <= budget_limit
  2. statical safety: 95% Lcb of doubly-robust increment net lift > min_lcb_threshold
  """
  if unit_costs is None:
    unit_costs = np.array([0.0, 0.05, 0.05], dtype=float)


  lift_stats = evaluate_incremental_lift_vs_control(
      T_logged = T_logged,
      Y_logged = Y_logged,
      pi_target = pi_target,
      propensities = propensities,
      mu_hat = mu_hat,
      unit_costs = unit_costs,
      n_boot= n_boot,
      seed = seed,)

  total_cost = float(lift_stats.get("total_spend_cost",lift_stats.get("total_cost", np.sum(unit_costs[pi_target]))))
  lcb = float(lift_stats["lcb_95"])

  if total_cost > budget_limit + 1e-9:
    return SafeGateReport(
        approved= False,
        status= "REJECTED_BUDGET_VIOLATION",
        incremental_net_lift_per_user= lift_stats["incremental_net_lift_per_user"],
        total_incremental_net_lift = lift_stats["total_incremental_net_lift"],
        lcb_95 = lcb,
        ucb_95 = lift_stats["ucb_95"],
        total_spend_cost = round(total_cost,2),
        budget_limit = round(budget_limit, 2),
        reason = f"Total cost ${total_cost: .2f} exceed budget limit ${budget_limit:.2f}"

    )

  if lcb <= min_lcb_threshold:
    return SafeGateReport(
          approved = False,
          status = "REJECTED_STATICAL_RISK",
          incremental_net_lift_per_user = lift_stats["incremental_net_lift_per_user"],
          total_incremental_net_lift = lift_stats["total_incremental_net_lift"],
          lcb_95 = lcb,
          ucb_95 = lift_stats["ucb_95"],
          total_spend_cost = total_cost,
          budget_limit = round(budget_limit, 2),
          reason = f"95% LCB (${lcb:.4f}/user) failed safety threshold (>${min_lcb_threshold:.4f}); reverting to safe baseline"

      )

  return SafeGateReport(
        approved = True,
        status = "APPROVED_FOR_DEPLOYMENT",
        incremental_net_lift_per_user = lift_stats["incremental_net_lift_per_user"],
        total_incremental_net_lift = lift_stats["total_incremental_net_lift"],
        lcb_95 = lcb,
        ucb_95 = lift_stats["ucb_95"],
        total_spend_cost = total_cost,
        budget_limit = round(budget_limit, 2),
        reason = f"Passed 95% LCB Safe gate (${lcb:.4f}/user > ${min_lcb_threshold:.4f}) within budget. "

      )
