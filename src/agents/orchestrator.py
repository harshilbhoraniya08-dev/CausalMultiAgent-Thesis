from __future__ import annotations
from dataclasses import dataclass, asdict, field
from typing import Callable
import pandas as pd
import numpy as np

from src.math.optimizer import solve_cohort_milp, AllocationResult
from src.math.safegate import verify_policy_with_safe_gate, SafeGateReport

@dataclass
class CampaignBrief:
  campaign_name: str
  total_budget: float
  risk_profile: str = "balanced"
  max_arm_share: tuple[float, float] = (0.60, 0.60)
  min_lcb_threshold: float = 0.0
  max_rounds: int = 4

@dataclass
class StrategistProposal:
  round_idx: int
  budget_limit: float
  risk_aversion_lambda: float
  max_arm_share: tuple[float, float]
  rationale: str


@dataclass
class RoundTrace:
  round_idx: int
  proposal: int
  allocation: dict
  safe_gate: dict

@dataclass
class OrchestrationOutcome:
  campaign_name: str
  deployed: bool
  final_status: str
  round_executed: int
  selected_round: int | None
  final_policy: np.ndarray
  final_cohort_actions: list[int]
  final_spend: float
  final_expected_net_lift: float
  final_lcb_95: float
  audit_trail: list[RoundTrace] = field(default_factory=list)

  def to_summary_dict(self) -> dict:
    return {
        "campaign_name": self.campaign_name,
        "deployed": self.deployed,
        "final_status": self.final_status,
        "round_executed": self.round_executed,
        "selected_round": self.selected_round,
        "final_spend": self.final_spend,
        "final_expected_net_lift": self.final_expected_net_lift,
        "final_lcb_95": self.final_lcb_95,
        "audit_trail": [asdict(r) for r in self.audit_trail]
        }

class ClosedLoopOrchestrator:

  """
  Cloed-Loop multi-agent decision engine:
    Stratagies -> MILP Optimizer -> 95% LCB Statistical Safe gate -> FeedBack Refinement
  """
  def __init__(
        self,
        cohort_df: pd.DataFrame,
        val_cohort_ids: np.ndarray,
        T_logged: np.ndarray,
        Y_logged: np.ndarray,
        propensities: np.ndarray,
      mu_hat: np.ndarray,
      unit_costs: np.ndarray | None = None,
      strategiest_fn :  Callable[[CampaignBrief, list[RoundTrace]], StrategistProposal] | None = None,
      n_boot: int = 300,
      seed: int = 42):


    self.cohort_df = cohort_df
    self.val_cohort_ids= val_cohort_ids
    self.T_logged= T_logged
    self.Y_logged= Y_logged
    self.propensities= propensities
    self.mu_hat= mu_hat
    self.unit_costs= unit_costs if unit_costs is not None else np.array([0.0,0.05, 0.05],dtype=float)
    self.strategiest_fn =  strategiest_fn or self.default_strategist
    self.n_boot = n_boot
    self.seed = seed

  @staticmethod
  def default_strategist(brief: CampaignBrief, history: list[RoundTrace]) -> StrategistProposal:
        base_lambda_map = {
         "aggressive": 0.15,
         "balanced": 0.50,
         "conservative": 1.00,}

        base_lambda = base_lambda_map.get(brief.risk_profile.lower(), 0.50)

        if not history:
            return StrategistProposal(
                round_idx=1,
                budget_limit=brief.total_budget,
                risk_aversion_lambda=base_lambda,
                max_arm_share=brief.max_arm_share,
                rationale=(
                    f"Initial '{brief.risk_profile}' proposal: budget=${brief.total_budget:.2f},"
                    f"lamdba={base_lambda:.2f}, arm_caps={brief.max_arm_share}."
                )
            )
        last = history[-1]
        round_idx = len(history) + 1
        prev_lambda = float(last.proposal["risk_aversion_lambda"])
        prev_caps = tuple(last.proposal["max_arm_share"])
        prev_status = last.safe_gate["status"]
        prev_lcb = float(last.safe_gate["lcb_95"])

        if prev_status == "REJECTED_BUDGET_VIOLATION":
            new_budget = round(float(last.proposal["budget_limit"]) * 0.90, 2)
            new_lambda = prev_lambda,
            new_caps = prev_caps
            rationale = (
            f"Round {round_idx}: Auditor flagged budget overrun."
            f"Tightening solver budget celling to ${new_budget:.2f}.")
        else:
            new_budget = float(last.proposal["budget_limit"])
            new_lambda = round(prev_lambda * 1.75 + 0.25, 4)
            new_caps = (
                round(max(0.20, prev_caps[0] * 0.85), 3),
                round(max(0.20, prev_caps[1] * 0.85), 3),
            )
            rationale = (
                f"Rond {round_idx}: Auditor rejected policy (95% LCB-${prev_lcb:.4f} <= ${brief.min_lcb_threshold:.4f}). Escalating risk penatly Lambda"
                f"from {prev_lambda:.2f} -> {new_lambda:.2f} and tightening arm caps to {new_caps}."
            )

        return StrategistProposal(
            round_idx=round_idx,
            budget_limit= new_budget,
            risk_aversion_lambda=new_lambda,
            max_arm_share=new_caps,
            rationale=rationale)

  def run(self, brief: CampaignBrief) -> OrchestrationOutcome:
    history: list[RoundTrace] = []

    for _ in range(brief.max_rounds):
        proposal = self.strategiest_fn(brief, history)

        alloc: AllocationResult = solve_cohort_milp(
            cohort_df=self.cohort_df,
            val_cohort_ids=self.val_cohort_ids,
            budget_limit=proposal.budget_limit,
            risk_aversion_lambda=proposal.risk_aversion_lambda,
            unit_costs=(float(self.unit_costs[1]), float(self.unit_costs[2])),
            max_arm_share=proposal.max_arm_share
            )

        gate: SafeGateReport = verify_policy_with_safe_gate(
            T_logged=self.T_logged,
            Y_logged=self.Y_logged,
            pi_target=alloc.user_policy,
            propensities=self.propensities,
            mu_hat=self.mu_hat,
            budget_limit=brief.total_budget,
            unit_costs=self.unit_costs,
            min_lcb_threshold=brief.min_lcb_threshold,
            n_boot=self.n_boot,
            seed=self.seed + proposal.round_idx
            )

        trace = RoundTrace(
            round_idx = proposal.round_idx,
            proposal=asdict(proposal),
            allocation=alloc.summary_dict(),
            safe_gate=gate.to_dict()
            )
        history.append(trace)


        if alloc.feasible and gate.approved:
          return OrchestrationOutcome(
            campaign_name= brief.campaign_name,
            deployed= True,
            final_status= "APPROVED_AND_DEPLOYED",
            round_executed= len(history),
            selected_round= proposal.round_idx,
            final_policy= alloc.user_policy,
            final_cohort_actions= alloc.cohort_actions,
            final_spend= alloc.total_spend_cost,
            final_expected_net_lift= alloc.expected_net_lift,
            final_lcb_95= gate.lcb_95,
            audit_trail= history
          )

    return OrchestrationOutcome(
        campaign_name= brief.campaign_name,
        deployed= False,
        final_status= "FAILED_TO_CONTROL_SAFE_MODE",
        round_executed= len(history),
        selected_round= None,
        final_policy= np.zeros(len( self.val_cohort_ids), dtype=int),
        final_cohort_actions= [0] * len(self.cohort_df),
        final_spend= 0.0,
        final_expected_net_lift= 0.0,
        final_lcb_95= 0.0,
        audit_trail= history
        )

