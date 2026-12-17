
from pathlib import Path
import numpy as np
import pandas as pd

def build_cohort_matrix(
    val_df: pd.DataFrame,
    mu_uplift: np.ndarray,
    sigma_uplift : np.ndarray,
    target_cohorts: int = 200,
    unit_cost_mens: float = 0.05,
    unit_cost_womens: float =0.05) ->  tuple[pd.DataFrame, pd.DataFrame]:

    """
    Aggregates Individual customer uplift (mu_uplift, sigma_uplift) of shape (N,2) into M=200 homogeneous micro-cohorts for fast MILPp portfolio optimization.

    Returns:
    - cohort_df: (M,...) Cohort_matrix with [cohort_id, n_m, mu_1, mu_2, sigma_1, sigma_2, cost_1, cost_2, ....]
    - val_assigned: val_df with assigned 'cohort_id' column
    """

    df = val_df.copy().reset_index(drop=True)
    df["mu_1"] = mu_uplift[:, 0]
    df["mu_2"] = mu_uplift[:, 1]
    df["sigma_1"] = sigma_uplift[:, 0]
    df["sigma_2"] = sigma_uplift[:, 1]
    df["best_mu"] = np.maximum(df["mu_1"], df["mu_2"])


    df["seg_key"] = (
        df["raw_history_segment"].astype(str) + "|" + df["raw_channel"].astype(str) + "|" + df["raw_zip_code"].astype(str)
    )

    df = df.sort_values(["seg_key", "best_mu", "customer_id"], ascending=[True, False, True]).reset_index(drop=True)
    split_size = [len(arr) for arr in np.array_split(np.arange(len(df)), target_cohorts )]
    df["cohort_id"] = np.repeat(np.arange(target_cohorts), split_size)

    grouped = df.groupby("cohort_id", as_index=False).agg(
        N_m=("customer_id", "count"),
        dominant_segment = ("seg_key", lambda s: s.mode().iloc[0]),
        history_segment=("raw_history_segment", lambda s: s.mode().iloc[0]),
        channel = ("raw_channel", lambda s: s.mode().iloc[0]),
        zip_code = ("raw_zip_code", lambda s: s.mode().iloc[0]),
        mu_1=("mu_1","mean"),
        mu_2 = ("mu_2", "mean"),
        sigma_1 = ("sigma_1", "mean"),
        sigma_2 = ("sigma_2", "mean"),
        empirical_arm0_count = ("T", lambda s: int((s == 0).sum())),
        empirical_arm1_count = ("T", lambda s: int((s == 1).sum())),
        empirical_arm2_count = ("T", lambda s: int((s == 2).sum())),

    )

    grouped["cost_1"] = float(unit_cost_mens)
    grouped["cost_2"] = float(unit_cost_womens)

    val_assigned = df.sort_values("customer_id").reset_index(drop=True)
    return grouped, val_assigned


if __name__ == "__main__":
  data_dir = Path("data/processed")
  val_df = pd.read_parquet(data_dir / "val.parquet" )
  mu_va = np.load(data_dir / "val_dr_mu.npy")
  sigma_va = np.load(data_dir / "val_dr_sigma.npy")

  cohort_df, val_assigned = build_cohort_matrix(val_df, mu_va, sigma_va, target_cohorts=200)
  cohort_df.to_parquet(data_dir / "Cohort_Matrix.parquet", index = False)
  val_assigned.to_parquet(data_dir / "val_with_cohorts.parqute", index=False)

  print("##### 200- Cohort Matrix Saved #####")
  print(f"Total Cohorts (M): {len(cohort_df)} | Customers per Cohort: min={cohort_df['N_m'].min()}, max={cohort_df['N_m'].max()}")
  print("\nTop 5 Cohorts by Men's Email Uplift (mu_1):")
  print(cohort_df.sort_values("mu_1", ascending=False)[["cohort_id", "N_m", "dominant_segment", "mu_1", "mu_2", "sigma_1"]].head(5).to_string(index=False))
