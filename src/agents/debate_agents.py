from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass, asdict
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from src.agents.orchestrator import (
    CampaignBrief,
    StrategistProposal,
    RoundTrace,
    ClosedLoopOrchestrator,
    OrchestrationOutcome
)

from src.agents.llm_agent import( BriefParserAgent, GovernanceAuditorAgent, call_llm_json , summarize_cohorts)


#==================================================================================
# 1. Structured Debate Schemaa
#==================================================================================

class AgentTurnSchema(BaseModel):
  proposed_lambda: float = Field(...)
  proposed_cap_1: float = Field(...)
  proposed_cap_2: float = Field(...)
  argument: str = Field(..., min_length=10)

  @field_validator("proposed_cap_1", "proposed_cap_2", mode="before")
  @classmethod 
  def clamp_caps(cls, v: float) -> float:
    val = float(v)
    if val > 1.0:
      val = val/ 500.0 if val > 100.0 else val / 100.0
    return max(0.10, min(1.0, round(val, 4)))


class MediatorResolutionschema(BaseModel):
  final_lambda: float = Field(..., ge=0.0, le=5.0)
  final_cap_1: float = Field(...)
  final_cap_2: float = Field(...)
  budget_limit: float = Field(..., gt=0.0)
  synthesis_rationale: str = Field(..., min_length=10)

  @field_validator("final_cap_1", "final_cap_2", mode="before")
  @classmethod 
  def clamp_final_caps(cls, v: float) -> float:
    val = float(v)
    if val > 1.0:
      val = val/ 500.0 if val > 100.0 else val / 100.0
    return max(0.10, min(1.0, round(val, 4)))



@dataclass
class DebateTurnRecord:
  round_idx: int
  growth_cmo_proposal: dict
  risk_cro_critique: dict
  mediator_decision: dict




#===============================================================================
# 2. Adeversarial Multi-Agent Debate Engine (Growth CMO vs. Risk CRO -> Mediator)
#===============================================================================

class MultiAgentDebateStrategist:
  """
  True multi-agent deliberation:
   1. GrowthCMOAgent argues for reach, gross lift , and budget utilization.
   2. RiskCROAgent critiques epistemic uncertainty (sigma) and past Safe Gate rejections.
   3. MediatorStrategist synthesizes both positions into a calibrated MILP proposal.
  """

  def __init__(self, cohort_df: pd.DataFrame, manager_note: str = "", model:str | None = None):
    self.cohort_df = cohort_df
    self.manager_note = manager_note
    self.model = model
    self.telemetry = summarize_cohorts(cohort_df)
    self.debate_logs: list[DebateTurnRecord] = []

  def growth_cmo_turn(self, brief: CampaignBrief, history: list[RoundTrace]) -> AgentTurnSchema:
    sys_prompt = (
        "You are the Growth CMO Agent.In our MILP optimizer , cohort score = mu - lambda * sigma."
        "LOWER lambda(0.25-0.75) = MORE aggresive spend and reach; HIGHER lambda (0.90-1.42) = MORE conservative filterring. "
        "Your gola is to maximize incremental revenue lift and customer reach within budget."
        "Propose JSON: {porposed_lambda, proposed_cap_1, proposed_cap_2, argument}. "
        "Favour lower lambda (0.25-0.75), nudging upward slightly only if prior rounds fails the Safe Gate. "
        "Keep lambda strictly <=1.42 (values >= 1.45 zero out all cohorts). "
        "all caps (cap_1, cap_2) must be fractional shares between 0.15 to 0.60 (never dollar amount )"
        )
    payload = {
        "brief": asdict(brief),
        "manager_note": self.manager_note,
        "telemetry":self.telemetry,
        "priory_rounds": [
            {
              "round": h.round_idx,
              "lambda":h.proposal["risk_aversion_lambda"],
              "lcb_95":h.safe_gate["lcb_95"],
              "status":h.safe_gate["status"]
            }
            for h in history 

        ],
    }
    out = call_llm_json(sys_prompt, json.dumps(payload), model=self.model)
    if out:
      return AgentTurnSchema(**out)

    if not history:
      lam = 0.20 if brief.risk_profile == "aggressive" else (0.40 if brief.risk_profile == "balanced" else 0.70)
      return AgentTurnSchema(
          proposed_lambda=lam,
          proposed_cap_1=brief.max_arm_share[0],
          proposed_cap_2=brief.max_arm_share[1],
          argument= (
            f"[Growth CMO] Mean uplift is +${self.telemetry['mean_mu_1']:.2f}/useron Arm 1. "
            f"Deploy brodly at lambda={lam:.2f} to capture maximum net revenue under ${brief.total_budget:.0f}. "
      )
    )
      
    last_lam = float(history[-1].proposal["risk_aversion_lambda"])
    new_lam = round((last_lam) + 0.25, 4)
    return AgentTurnSchema(
        proposed_lambda=new_lam,
        proposed_cap_2=round(max(0.30, brief.max_arm_share[0]* 0.90), 3),
        proposed_cap_1=round(max(0.30, brief.max_arm_share[1]* 0.90), 3),
        argument = (
            f"[Growth CMO] Acknowledge Safe Gate rejection but keep lambda moderate at {new_lam:.2f}"
            f"so we do not starve profitable mid-tier cohorts."
        )
    )

  
  def risk_cro_turn(self, brief:CampaignBrief, history: list[RoundTrace], growth_msg: AgentTurnSchema) -> AgentTurnSchema:
    sys_prompt = (
        "You are the Risk & Capital Preservation CRO Agent. IN our MILP Optimizer, cohort score = mu - lambda * sigma. "
        "HIGHER lambda (0.95 - 1.42) = MORE conservative (penalize epistemic uncertainty sigma and restricts spend to high-SNR cohorts); "
        "LOWER lambda = MORE reckless spend. Critique the Growth CMO's prosposal given Hillstorm's 99.1% zero-spend sparsity "
        "and epistemic unsertainty (sigma). Propose JSON: {proposed_lambda, proposed_cap_1, proposed_cap_2, argument} "
        "with HIGHER lambda (0.95-1.42, never >=1.45) and tighter caps so the 95% LCB clears min_lcb_threshold."
        "all caps (cap_1, cap_2) must be fractional shares between 0.15 to 0.60 (never dollar amount )" 
        )
    payload = {
        "brief": asdict(brief),
        "manager_note": self.manager_note,
        "telemetry": self.telemetry,
        "growth_cmo_proposal": growth_msg.model_dump(),
        "prior_rounds": [
            {
              "round": h.round_idx,
              "lambda": h.proposal["risk_aversion_lambda"],
              "lcb_95": h.safe_gate["lcb_95"],
              "status": h.safe_gate["status"]
            }
            for h in history
        ]
    }
    out = call_llm_json(sys_prompt, json.dumps(payload), model=self.model)
    if out:
      return AgentTurnSchema(**out)

    if not history:
      lam = 1.5 if brief.risk_profile != "conservative" else 1.45
      return AgentTurnSchema(
          proposed_lambda=lam,
          proposed_cap_1=0.45,
          proposed_cap_2=0.40,
          argument=(
              f"[Risk CRO] Epistemic uncertainity sigmy (${self.telemetry['mean_sigma_1']:.2f}) exceeds mean uplift "
              f"(${self.telemetry['mean_mu_1']:.2f}). Growth's lambda={growth_msg.proposed_lambda:.2f} risks a negative 95% LCB; "
              f"I counter with lambda={lam:.2f} to restrict spend to the {self.telemetry['high_snr_cohorts']} highest-SNR cohorts. " 
          )
      )
    prev_lcb = float(history[-1].safe_gate["lcb_95"])
    gap = max(brief.min_lcb_threshold - prev_lcb, 0.0)
    lam = round(float(history[-1].proposal["risk_aversion_lambda"]) + max(0.45, 0.40 + 1.5 * gap), 4)

    return AgentTurnSchema(
        proposed_lambda=lam,
        proposed_cap_1=0.35,
        proposed_cap_2=0.30,
        argument=(
            f"[Risk CRO] Prior round faild with 95% LCB=${prev_lcb:.4f}/user (shortfall ${gap:.4f}). "
            f"Growth's {growth_msg.proposed_lambda:.2f} is still too exposed; escalate to lambda={lam:.2f} immediately. "
        )
    )

  def mediator_turn(
      self,
      brief: CampaignBrief,
      history: list[RoundTrace],
      growth_msg: AgentTurnSchema,
      risk_msg: AgentTurnSchema) -> MediatorResolutionschema:

      sys_prompt= (
          "You are teh Protfolio Mediatoro Strategist. In our MILP optimizer, cohort score = mu - lambda * sigma "
          "(higher lambda = more conservative risk penalty; lower lambda = more aggressive spend). "
          "Synthesize the Growth CMO proposal and Risk CRO critique into a balanced, executable MILP paramter set. "
          "If prior rounds failed the Safe Gate (lcb_95 < min_lcb_threshold), INCREASE final lambda toward the CRO's higher value (up to 1.42). "
          "OutPut JSON: {final_lambda, final_cap_1, final_cap_2, budget_limit, synthesis_rationale}."
          "all caps (cap_1, cap_2) must be fractional shares between 0.15 to 0.60 (never dollar amount )")

      payload = {
          "brief": asdict(brief),
          "manager_note": self.manager_note,
          "growth_cmo": growth_msg.model_dump(),
          "risk_cro": risk_msg.model_dump()
      }

      out = call_llm_json(sys_prompt, json.dumps(payload), model=self.model)
      if out:
        return MediatorResolutionschema(**out)
      
      risk_weight = min(0.80, 0.55 + 0.12 * len(history))
      growth_weight = 1.0 - risk_weight
      final_lam = round(growth_weight * growth_msg.proposed_lambda + risk_weight * risk_msg.proposed_lambda, 4)
      cap_1 = round(growth_weight * growth_msg.proposed_cap_1 + risk_weight * risk_msg.proposed_cap_1, 3)
      cap_2 = round(growth_weight * growth_msg.proposed_cap_2 + risk_weight * risk_msg.proposed_cap_2, 3)
      return MediatorResolutionschema(
          final_lambda=final_lam,
          final_cap_1=cap_1,
          final_cap_2=cap_2,
          budget_limit=brief.total_budget,
          synthesis_rationale=(
              f"[Mediator] Weighted synthesis ({int(growth_weight*100)}% Growth / {int(risk_weight*100)}% Risk): "
              f"settled on lambda={final_lam:.2f}, caps=({cap_1}, {cap_2}) to balance upside lift against 95% LCB safety.")

      )

  def propose(self, brief: CampaignBrief, history: list[RoundTrace]) -> StrategistProposal:
    round_idx = len(history) + 1
    growth_msg = self.growth_cmo_turn(brief, history)
    risk_msg = self.risk_cro_turn(brief, history, growth_msg)
    mediator_msg = self.mediator_turn(brief, history, growth_msg, risk_msg)

    self.debate_logs.append(
        DebateTurnRecord(
            round_idx=round_idx,
            growth_cmo_proposal=growth_msg.model_dump(),
            risk_cro_critique=risk_msg.model_dump(),
            mediator_decision=mediator_msg.model_dump()
        )
    )

    full_rationale = f"{growth_msg.argument} | {risk_msg.argument} | {mediator_msg.synthesis_rationale}"

    return StrategistProposal(
        round_idx=round_idx,
        budget_limit = min(mediator_msg.budget_limit, brief.total_budget),
        risk_aversion_lambda= mediator_msg.final_lambda,
        max_arm_share=(mediator_msg.final_cap_1, mediator_msg.final_cap_2),
        rationale=full_rationale
    )

#===============================================================================
# 3. manager Console Interface (How a Business Manager Sends Instructions)
#===============================================================================

class ManagerCampaignConsole:
  """
  Human-in-the-loop entry point allowing a marketing manager to submit plain-English
  campaingn goals and strategic overrides, watch the Growth vy. Risk debate, and receive
  a plain-English executive decision memo.

  """

  def __init__(
      self, 
      cohort_df: pd.DataFrame,
      cohort_ids,
      T_logged,Y_logged,
      propensities,
      mu_hat,
      n_boot: int = 400,
      seed: int = 42):
    
    self.cohort_df = cohort_df
    self.cohort_ids = cohort_ids
    self.T_logged = T_logged
    self.Y_logged = Y_logged
    self.propensities = propensities
    self.mu_hat = mu_hat
    self.n_boot = n_boot
    self.seed = seed
    self.parser = BriefParserAgent()
    self.auditor = GovernanceAuditorAgent()

  def submit_manager_message(
      self,
      manager_message: str,
      campaign_name: str = "Manager_Campaign",
      startegic_note: str = "") -> dict:

      brief = self.parser.parse(manager_message, fallback_name=campaign_name)
      debate_engine = MultiAgentDebateStrategist(
          cohort_df=self.cohort_df,
          manager_note=startegic_note or manager_message
      )

      orch = ClosedLoopOrchestrator(
          cohort_df=self.cohort_df,
          val_cohort_ids=self.cohort_ids,
          T_logged=self.T_logged,
          Y_logged=self.Y_logged,
          propensities=self.propensities,
          mu_hat=self.mu_hat,
          strategiest_fn = debate_engine.propose,
          n_boot=self.n_boot,
          seed=self.seed
      )
      outcome: OrchestrationOutcome = orch.run(brief)
      memo_md = self.auditor.draft_memo(brief, outcome)

      return {
          "parsed_brief": asdict(brief),
          "outcome": outcome,
          "debate_transcript":[asdict(t) for t in debate_engine.debate_logs],
          "executive_memo_md": memo_md
      }





