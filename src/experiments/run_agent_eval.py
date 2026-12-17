
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

from src.math.dr_uplift import CrossFittedDRLearner
from src.agents.orchestrator import ClosedLoopOrchestrator
from src.agents.llm_agent import BriefParserAgent, LLMStrategistAgent, GovernanceAuditorAgent
from src.experiments.run_benchmarks import assign_test_cohorts, build_cohort_matrix


def run_multi_agent_evaluation(data_dir:Path = Path("data/processed"), out_dir: Path = Path("results")) -> None:
  out_dir.mkdir(parents=True, exist_ok= True)

  train_df = pd.read_parquet(data_dir / "train.parquet")
  val_df = pd.read_parquet(data_dir / "val.parquet")
  test_df = pd.read_parquet(data_dir / "test.parquet")
  base_cohort_df = pd.read_parquet(data_dir / "Cohort_Matrix.parquet")
  val_cohort_ids = np.load(data_dir / "val_cohort_ids.npy")
  feature_cols = (data_dir / "feature_cols.txt").read_text().splitlines()

  learner = CrossFittedDRLearner(n_splits=5, seed=42).fit(
      train_df[feature_cols].to_numpy(),
      train_df["T"].to_numpy(),
      train_df["Y_spend"].to_numpy()
  )

  mu_hat_test = learner.predict_outcomes(test_df[feature_cols].to_numpy())
  T_test = test_df["T"].to_numpy()
  Y_test = test_df["Y_spend"].to_numpy()

  test_cohort_ids = assign_test_cohorts(val_df, val_cohort_ids, test_df, feature_cols)
  test_cohort_df =build_cohort_matrix(base_cohort_df, test_cohort_ids)

  parser = BriefParserAgent()
  strategist = LLMStrategistAgent(cohort_df=test_cohort_df)
  auditor = GovernanceAuditorAgent()

  scenarios = [
      ("DACH_Growth_500", "Run an aggressive Q4 DACH growth campaign with $500 budget to scale reach."),
      ("DACH_Balanced_500", "Launch a balanced $500 retention email campaign wiht diversified arm caps."),
      ("DACH_Strict_Margin_500", "Run a conservative $500 capital preservation campaign requiring LCB >= 0.15.")
  ]

  eval_rows = []
  memos = []

  for slug, raw_text in scenarios:
    brief = parser.parse(raw_text, fallback_name=slug)

    #Agent A: Deterministic Rule-Based Strategist 
    orch_rule = ClosedLoopOrchestrator(
        cohort_df=test_cohort_df,
        val_cohort_ids=test_cohort_ids,
        T_logged=T_test,
        Y_logged=Y_test,
        propensities=learner.propensities_,
        mu_hat=mu_hat_test,
        n_boot=400,
        seed=42
    )
    out_rule = orch_rule.run(brief)

    #Agent B: Telemetry / LLM Strategist Agent
    orch_llm = ClosedLoopOrchestrator(
        cohort_df=test_cohort_df,
        val_cohort_ids=test_cohort_ids,
        T_logged=T_test,
        Y_logged=Y_test,
        propensities=learner.propensities_,
        mu_hat=mu_hat_test,
        strategiest_fn=strategist.propose,
        n_boot=400,
        seed=42
    )

    out_llm = orch_llm.run(brief)

    for agent_label, out in [("Rule_Strategist", out_rule), ("LLM_Telemetry_Strategist", out_llm)]:
      eval_rows.append(
          {
              "Scenario": slug,
              "Agent_Type": agent_label,
              "Deployed": out.deployed,
              "status": out.final_status,
              "Rounds": out.round_executed,
              "Authorized_Spend ($)": out.final_spend,
              "ExAnte_Net_Lift ($)": out.final_expected_net_lift,
              "Verified_LCB_95 ($/user)": out.final_lcb_95
          }
      )
    memos.append(auditor.draft_memo(brief, out_llm))

  eval_df = pd.DataFrame(eval_rows)
  eval_df.to_csv(out_dir / "multi_agent_ablation_test.csv", index=False)
  (out_dir / "executive_decision_memos.md").write_text("\n\n--\n\n".join(memos))

  print("=========== Multi-Agent Strategist Ablation On Held-Out Test Set ===============")
  print(eval_df.to_string(index=False))
  print("\n========= sameple Executive Decision Memo ========")
  print(memos[1])

if __name__ == "__main__":
  run_multi_agent_evaluation()
