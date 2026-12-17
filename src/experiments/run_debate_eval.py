from __future__ import annotations
import argparse
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore", message= "X does not have valid feature names")
from src.math.dr_uplift import CrossFittedDRLearner
from src.agents.orchestrator import ClosedLoopOrchestrator
from src.agents.llm_agent import BriefParserAgent, LLMStrategistAgent
from src.agents.debate_agents import MultiAgentDebateStrategist, ManagerCampaignConsole
from src.experiments.run_benchmarks import assign_test_cohorts, build_cohort_matrix


def load_test_environment(data_dir: Path = Path("data/processed")):
    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")
    base_cohort_df = pd.read_parquet(data_dir / "Cohort_Matrix.parquet")
    val_cohort_ids = np.load(data_dir / "val_cohort_ids.npy")
    feature_cols = (data_dir / "feature_cols.txt").read_text().splitlines()

    learner = CrossFittedDRLearner(n_splits=5, seed=42).fit(
      train_df[feature_cols].to_numpy(),
      train_df["T"].to_numpy(),
      train_df["Y_spend"].to_numpy())
    
    mu_hat_test = learner.predict_outcomes(test_df[feature_cols].to_numpy())
    T_test = test_df["T"].to_numpy()
    Y_test = test_df["Y_spend"].to_numpy()

    test_cohort_ids = assign_test_cohorts(val_df, val_cohort_ids, test_df, feature_cols)
    test_cohort_df =build_cohort_matrix(base_cohort_df, test_cohort_ids)

    return test_cohort_df, test_cohort_ids, T_test, Y_test, learner.propensities_, mu_hat_test

def run_scenarios(data_dir: Path = Path("data/processed"),out_dir: Path = Path("results")) -> None:

    out_dir.mkdir(exist_ok=True, parents=True)
    test_cohort_df , test_cohort_ids, T_test, Y_test, propensities, mu_hat_test = load_test_environment(data_dir)

    parser = BriefParserAgent()
    scenarios = [
      ("DACH_Growth_500", "Run an aggressive Q4 DACH growth campaign with $500 budget to scale reach without osing money (LCB >= 0.0)", 0.0, 6),
      ("DACH_Balanced_500", "Launch a balanced $500 retention email campaign wiht diversified arm caps amd positive net return (LCB >=0.001).", 0.001, 6),
      ("DACH_Strict_Margin_500", "Run a conservative $500 capital preservation campaign requiring LCB >= 0.15.", 0.15, 6),
      ("DACH_Highspend_Scale_500", "scale campaign spend aggresively across high-uplift and mid-tier cohorts with $500 budget,accepting up to -$0.025/user worst case LCB tail risk  maximize total net Profit.", -0.025, 6),]
    
    rows = []
    for slug, raw_text, target_lcb, round_cap in scenarios:
      brief = parser.parse(raw_text, fallback_name=slug)
      brief.min_lcb_threshold = target_lcb
      brief.max_rounds = round_cap


      single_agent = LLMStrategistAgent(cohort_df=test_cohort_df)
      debate_agent = MultiAgentDebateStrategist(cohort_df=test_cohort_df, manager_note=raw_text)

      configs = [
          ("1. Rule_Strategist", None),
          ("2. Single_LLM_Strategist", single_agent.propose),
          ("3. ADversial_Debate_MAS", debate_agent.propose)
      ]

      for label, strat_fn in configs:
        orch = ClosedLoopOrchestrator(
            cohort_df=test_cohort_df,
            val_cohort_ids=test_cohort_ids,
            T_logged=T_test,
            Y_logged=Y_test,
            propensities=propensities,
            mu_hat=mu_hat_test,
            strategiest_fn=strat_fn,
            n_boot=400,
            seed=42
        )
        out = orch.run(brief)
        rows.append(
            {
               "Scenario": slug,
               "Agent_Type":label,
               "Deployed": out.deployed,
               "Status": out.final_status,
               "Rounds": out.round_executed,
               "Authorized_Spend ($)": out.final_spend,
               "ExAnte_Net_Lift ($)": out.final_expected_net_lift,
               "Verified_LCB_95 ($/user)": out.final_lcb_95 
            }
        )
    
    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(out_dir / "three_way_agent_ablation_test.csv", index=False)
    print("######## 3-Way Multi-Agent Architecture Ablation (Held-Out Test Set) ########")
    print(ablation_df.to_string(index=False))

def run_manager_request(
    manager_message:str,
    campaign_name:str = "Live_Manager_Query",
    data_dir: Path = Path("data/processed"),
    out_dir: Path = Path("results")) -> None:

    out_dir.mkdir(parents=True, exist_ok=True)
    test_cohort_df, test_cohort_ids, T_test, Y_test, propensities, mu_hat_test = load_test_environment(data_dir)

    # Interavtive Manager Console Demonstration
    console = ManagerCampaignConsole(
        cohort_df=test_cohort_df,
        cohort_ids=test_cohort_ids,
        T_logged=T_test,
        Y_logged=Y_test,
        propensities=propensities,
        mu_hat=mu_hat_test,
        n_boot=400,
        seed=42
    )

    manager_result = console.submit_manager_message(
        manager_message = manager_message,
        campaign_name = campaign_name
    )

    (out_dir / "debate_transcript_sample.json").write_text(
        json.dumps(manager_result["debate_transcript"], indent=2)
    )

    (out_dir / "manager_decision_memo.md").write_text(manager_result["executive_memo_md"])

    print("\n########### Live Growth CMo vs. Risk CRO DEbate Transcript ##############")
    for turn in manager_result["debate_transcript"]:
      print(f"\n##### Round {turn['round_idx']} ######")
      print("Growth CMO: ", turn["growth_cmo_proposal"]["argument"])
      print("Risk CRO: ", turn["risk_cro_critique"]["argument"])
      print("MEdiator: ", turn["mediator_decision"]["synthesis_rationale"])

    print("\n####### Final Executive Memo Delivered to Manager #########")
    print(manager_result["executive_memo_md"])


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description= "Run 3-way Ablation Scenarios, Manager Console or Both ")
  parser.add_argument(
      "--mode",
      choices=["all","scenarios","manager"],
      default="all",
      help="Choose 'scenario' for ablation table only, 'manager' for manager console only , or 'all' for both. "
  )
  
  parser.add_argument(
      "--query",
      type=str,
      default="We have $800 for a balanced Q1 campaign . Maximize net profit without losing money (LCB >=0.0) ",
      help="Natural-language prompt for the manager console.",
  )
  
  parser.add_argument(
      "--name",
      type=str,
      default="Q1_Balanced_Campaign",
      help="Campaign name for the manager console memo. ",
  )

  args = parser.parse_args()

  if args.mode == "scenarios":
    run_scenarios()
  elif args.mode == "manager":
    run_manager_request(manager_message=args.query, campaign_name=args.name)
  else:
    run_scenarios()
    run_manager_request(manager_message=args.query, campaign_name=args.name)
