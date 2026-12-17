
from __future__ import annotations
import json
import os
import re
from dataclasses import asdict
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv

from src.agents.orchestrator import (
    CampaignBrief,
    StrategistProposal,
    RoundTrace,
    OrchestrationOutcome
)

load_dotenv()
#===========================================================
# 1. Structured Pydantic Schemas for Agent I/O Governance
#===========================================================

class ParsedBriefSchema(BaseModel):
  campaign_name: str = Field(..., description="Short snake_case campaign identifier")
  total_budget: float = Field(..., gt=0.0, description="Maximum Campaign spend in USD")
  risk_profile: str = Field(..., pattern="^(aggressive|balanced|conservative)$")
  max_arm_share_1: float = Field(0.60, gt=0.0, le=1.0)
  max_arm_share_2: float = Field(0.60, gt=0.0, le=1.0)
  min_lcb_threshold: float = Field(0.0, ge=-0.05, description="Minimum 95% LCB $/user required")
  max_rounds: int = Field(6)

  @field_validator("max_rounds")
  @classmethod
  def clamp_rounds(cls, v: int) -> int:
    return max(1, min(8, int(v)))

class StrategistDecisionSchema(BaseModel):
  risk_aversion_lambda: float = Field(...)
  cap_arm_1: float = Field(...)
  cap_arm_2: float = Field(...)
  budget_limit: float = Field(...,ge=0.0)
  rationale: str = Field(..., min_length=10)

  @field_validator("risk_aversion_lambda")
  @classmethod
  def clamp_lambda(cls, v: float) -> float:
    return max(0.0, min(5.0, float(v)))
  @field_validator("cap_arm_1", "cap_arm_2")
  @classmethod
  def clam_caps(cls, v: float) -> float:
    return max(0.10, min(1.0, float(v)))

#=========================================================================
# 2. Live LLM Backend
#=========================================================================

def call_llm_json(system_prompt: str, user_prompt: str, model:str | None = None) -> dict | None:
  """Calling OpenRouter and parse structure Json"""
  api_key = os.getenv("OPENROUTER_API_KEY")
  if not api_key:
    return None

  base_url = "https://openrouter.ai/api/v1"
  chosen_model = os.environ.get("OPENROUTER_MODEL") or "qwen/qwen3.8-27b"

  try:
    from openai import OpenAI

    client = OpenAI(
        api_key = api_key,
        base_url=base_url,
        timeout=15.0,
        max_retries=0,
        default_headers={
            "HTTP-Referer": "https://github.com/MasterThesis_CasualMultiAgent",
            "X-Title": "CasualMultiAgent-Thesis"

        }
    )
    resp = client.chat.completions.create(
        model=chosen_model,
        temperature = 0.1,
        max_tokens=450,
        extra_body={"reasoning": {"effort": "none", "exclude":True}},
        messages=[
            {"role":"system", "content": system_prompt + " Respond ONLY with valid raw JSON, no markdown"},
            {"role":"user", "content": user_prompt}
        ]

    )
    print(f" [LIVE LLM: {resp.model}] response recieved", flush=True )
    content = resp.choices[0].message.content
    if not content:
      raise ValueError(f"Empty Content(finish_reason={resp.choices[0].finish_reason})")
    raw = content.strip()
    if raw.startswith("```"):
      raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    return json.loads(raw)
  except Exception as e:
    print(f"[OpenRouter Warning] Falling back to offline telemetry agent ({e})")
    return None


def summarize_cohorts(df: pd.DataFrame)->dict:
  active = df[df["N_m"] > 0]
  return {
        "active_cohorts": int(len(active)),
        "total_users": int(active["N_m"].sum()),
        "mean_mu_1": round(float(active["mu_1"].mean()), 4),
        "mean_mu_2": round(float(active["mu_2"].mean()), 4),
        "mean_sigma_1": round(float(active["sigma_1"].mean()), 4),
        "mean_sigma_2": round(float(active["sigma_2"].mean()), 4),
        "high_snr_cohorts": int(((active["mu_1"] - 1.2 * active["sigma_1"] > 0.05) | (active["mu_2"] - 1.2 * active["sigma_2"] > 0.05)).sum()),
        }
#====================================================================================
# 3. Agent 1: Executive Brief Intake & Constraint Parser Agent
#====================================================================================

class BriefParserAgent:
  """Translate Unstructured natural-language marketing briefs into validated CampaignBrief objects."""

  def __init__(self, model: str | None = None):
    self.model = model

  def parse(self, raw_brief: str, fallback_name:str = "DACH_Campaign") -> CampaignBrief:
    sys_prompt = (
        "You are a Marketing Givernance Intake Agent. Extract campaign constraint in static JSON"
        "matching keys: campaign_name, total_budget, risk_profile (aggressive | balanced | conservative),"
        "max_arm_share_1, max_arm_share_2, min_lcb_threshold, max_rounds."
    )

    llm_out = call_llm_json(sys_prompt, raw_brief)
    if llm_out:
      parsed = ParsedBriefSchema(**llm_out)
      return CampaignBrief(
          campaign_name=parsed.campaign_name,
          total_budget=parsed.total_budget,
          risk_profile=parsed.risk_profile,
          max_arm_share=(parsed.max_arm_share_1, parsed.max_arm_share_2),
          min_lcb_threshold=parsed.min_lcb_threshold,
          max_rounds=parsed.max_rounds
      )
    
    #Deterministic NLP rule parser when running offline without api

    text = raw_brief.lower()
    budget_match = re.search(r"\$\s*([0-9]+(?:\.[0-9]+)?)", text)
    budget = float(budget_match.group(1)) if budget_match else 0.0

    if any(w in text for w in ["aggressive", "growth", "maximize reach", "scale"]):
      profile = "aggressive"
    elif any(w in text for w in ["conservative", "cautious","protect margin", "stric", "capital preservation"]):
      profile = "conservative"
    else:
      profile = "balanced"

    lcb_match = re.search(r"lcb[^0-9\-]*([\-0-9]+\.[0-9]+)", text)
    min_lcb = float(lcb_match.group(1)) if lcb_match else 0.0

    cap = 0.50 if "diversif" in text or "cap" in text else 0.60
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", fallback_name).strip("_")

    return CampaignBrief(
        campaign_name=slug,
        total_budget=budget,
        risk_profile=profile,
        max_arm_share=(cap, cap),
        min_lcb_threshold=min_lcb,
        max_rounds=6
    )

  

#====================================================================================
# 4. Agent 2: Casual Portfolio Stratagist Agent (Plugs into ClosedLoopOrchestrator)
#====================================================================================

class LLMStrategistAgent:
  """
  Adaptive Strategiest Agent that inspects cohort uplift/uncertainty telemetry and Safe gate audit feedback
  to propose risk-aversion (lambda) and arm-exposure caps for the MILP solver.
  """

  def __init__(self, cohort_df: pd.DataFrame, model: str = "meta/muse-ember-1.1:free"):
    self.cohort_df = cohort_df
    self.model = model
    self.telemetry = summarize_cohorts(cohort_df)

  
      
  def propose(self, brief: CampaignBrief, history: list[RoundTrace]) -> StrategistProposal:
    round_idx = len(history) + 1
    history_digest = [
        {
            "round":h.round_idx,
            "lambda": h.proposal["risk_aversion_lambda"],
            "caps": h.proposal["max_arm_share"],
            "spend": h.allocation["total_spend_cost"],
            "lcb_95": h.safe_gate["lcb_95"],
            "status": h.safe_gate["status"]
        }
        for h in history
    ]

    sys_prompt = (
        "You are a Quantitative Casual Campaign Strategist. In our MILP oprtimizer, cohort score = mu - risk_aversion_lambda * sigma. "
        "HIGHER risk_aversion_lambda (0.90-1.42) = MORE conservative (penalizes uncertainty sigma and prunes noisy cohorts); "
        "LOWER risk_aversion_lambda (0.20-0.75) = MORE aggressive spend. "
        "Givem cohort uplift/uncertainty telemetry and prior Safe Gate audit rejections, output JSON with keys: "
        "risk_aversion_lambda, cap_arm_1, cap_arm_2, budget_limit, rationale. "
        "IF prior rounds failed the Safe Gate (lcb <= threshold), INCREASE risk_aversion_lambda, keeping it <= 1.42 "
        "(values >= 1.45 zero out all cohorts).")

    user_prompt = json.dumps(
        {
            "brief": asdict(brief),
            "cohort_telemetry": self.telemetry,
            "audit_history": history_digest,
        }
    )
    llm_out = call_llm_json(sys_prompt, user_prompt, model=self.model)
    if llm_out:
      dec = StrategistDecisionSchema(**llm_out)
      return StrategistProposal(
          round_idx=round_idx,
          budget_limit=min(dec.budget_limit, brief.total_budget),
          risk_aversion_lambda=dec.risk_aversion_lambda,
          max_arm_share=(dec.cap_arm_1, dec.cap_arm_2),
          rationale=f"[LLM Strategist] {dec.rationale}"
      )

    # Telemetry- aware offline reasoing policy: uses SNR (mu / sigma) to jump to faster to high-conviction cohorts
    snr_ratio = max(self.telemetry["mean_mu_1"], self.telemetry["mean_mu_2"]) / max( self.telemetry["mean_sigma_1"], 1e-6)
    if not history:
      init_lambda = 0.25 if brief.risk_profile == "aggressive" else (0.65 if snr_ratio < 0.65 else 0.50)
      if brief.risk_profile == "conservative":
        init_lambda = 1.00
      return StrategistProposal(
          round_idx=1,
          budget_limit= brief.total_budget,
          risk_aversion_lambda=round(init_lambda, 4),
          max_arm_share=brief.max_arm_share,
          rationale=(
              f"[Telemetry Strategist R1] Cohort SNR={snr_ratio:.2f} ({self.telemetry['high_snr_cohorts']}"
              f"high-conviction cohorts). Setting initial lambda={init_lambda:.2f}.")
      )
    last = history[-1]
    prev_lambda = float(last.proposal["risk_aversion_lambda"])
    prev_lcb = float(last.safe_gate["lcb_95"])
    gap = brief.min_lcb_threshold - prev_lcb

    # Adaptive step proportional to LCB shortfall so it reaches high-conviction
    step = max(0.35, min(0.65, 0.35 + 1.5 * max(gap, 0.0)))
    new_lambda = round(prev_lambda + step, 4)
    prev_caps = tuple(last.proposal["max_arm_share"])
    new_caps = (
        round(max(0.25, prev_caps[0] * 0.90),3),
        round(max(0.25, prev_caps[1] * 0.90),3)
    )

    return StrategistProposal(
        round_idx=round_idx,
        budget_limit=float(last.proposal["budget_limit"]),
        risk_aversion_lambda=new_lambda,
        max_arm_share=new_caps,
        rationale=(
            f"[Telemetry Strategist R{round_idx}] Prior 95% LCB=${prev_lcb:.4f} missed hurdle "
            f"${brief.min_lcb_threshold:.4f} (gap=${gap:.4f}). Escalating lambda {prev_lambda:.2f} -> {new_lambda:.2f} "
            f"to isolate top SNR micro-cohorts. "
        )

    )

#========================================================================================================
# 5. Agent 3: Executive Governance & audit Memo agent
#========================================================================================================

class GovernanceAuditorAgent:
  """Synthesizes the closed-loop mathematical & Safe Gate trace into a board-ready executive memo."""

  def draft_memo(self, brief: CampaignBrief, outcome: OrchestrationOutcome) -> str:
    total_customer = int(len(outcome.final_policy))
    emailed_customers = int((outcome.final_policy > 0).sum()) 
    held_out = total_customer - emailed_customers

    if outcome.deployed:
      decision = "APPROVED - Ready to Launch"
      summary = (
          f"We recommend email **{emailed_customers:,} high-potential customers**"
          f"(holding back {held_out:,} low-return customers). This spends **${outcome.final_spend:.2f}**"
          f"of your **{brief.total_budget:.2f}** budget and is projected to generate "
          f"**+${outcome.final_expected_net_lift:.2f}** in net profit after email costs. "
      )
    else:
      decision = "BLOCKED -DO Not Send (Safe Mode Active)"
      summary = (
          f"NO campaign met your strict safety guarantee (minimum worst-case profit of "
          f"**${brief.min_lcb_threshold:.2f}/customer**). To protect your **${brief.total_budget:.2f}** "
          f"budget from losing money, the system automatically blocked all sends (**$0.00 spent**). "
      )

    lines = [
        f"### Campaign Decision Memo: {outcome.campaign_name}",
        f"**Decision:** {decision}",
        "",
        summary,
        "",
        "#### How the System Checked Safety (Setp-by-step)",
    ]

    for r in outcome.audit_trail:
      spend = r.allocation["total_spend_cost"]
      net_lift = r.safe_gate["total_incremental_net_lift"]
      worst_case = r.safe_gate["lcb_95"]
      lam = r.proposal["risk_aversion_lambda"]

      if r.safe_gate["approved"]:
        verdict = "PASSED - Profit guaranteed even in worst-case scenario"
      elif spend == 0:
        verdict = "STOPPED - Risk penalty too high; zero profitable customers left "
      else:
        verdict = f"REJECTED - too risky (worst-case outcome was ${worst_case:.4f}/customer)"

      lines.append(
          f"* **Attempt {r.round_idx}** (Caution Level '{lam}'): "
          f"Planned Spend **${spend:.2f}** | Estimated Net Profit **+{net_lift:.2f}** $\\rightarrow$ **{verdict}**"
      )
    return "\n".join(lines)
