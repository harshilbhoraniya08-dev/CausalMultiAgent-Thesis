#writing and downloading the data and stratified splits
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/raw/hillstrom.csv")
PROCESSED_DIR = Path("data/processed")
SEED = 42


def encode_hillstrom(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
  data = df.copy()

  #mapping : 0 = Control (No Email), 1 = Men's Email, 2 = Women's email

  seg_clean = data["segment"].astype(str).str.strip().str.replace("'","", regex=False)
  treatment_map = {
      "No E-Mail": 0,
      "Mens E-Mail":1,
      "Womens E-Mail":2,
  }

  mapped = seg_clean.map(treatment_map)
  if mapped.isna().any():
    bad_vals = data.loc[mapped.isna(), "segment"].unique().tolist()
    raise ValueError(f"Unmapped segemnt labesl found: {bad_vals}")
  data["T"] = mapped.astype(int)
  #outcome

  data["Y_spend"] = data["spend"].astype(float)
  data["Y_conversion"] = data["conversion"].astype(int)
  data["Y_visit"] = data["visit"].astype(int)

  #keeping the raw categorical column for readable cohort grouping

  data["raw_history_segment"] = data["history_segment"].astype(str).str.strip()
  data["raw_zip_code"] = data["zip_code"].astype(str).str.strip()
  data["raw_channel"] = data["channel"].astype(str).str.strip()


  #one-hot encoder
  cat_cols = ["history_segment", "zip_code","channel" ]
  num_cols = ["recency","history","mens","womens","newbie"]
  encoded = pd.get_dummies(data[num_cols + cat_cols], columns = cat_cols, drop_first=False, dtype=float)

  feature_cols =list(encoded.columns)
  out_df = pd.concat(
      [
          encoded,
          data[["T", "Y_spend", "Y_conversion","Y_visit","raw_history_segment","raw_zip_code","raw_channel"]]
      ],
      axis = 1
  )

  out_df.insert(0, "customer_id", np.arange(len(out_df)))
  return out_df , feature_cols

def create_locked_splits(out_df: pd.DataFrame, feature_cols: list[str], out_dir: Path = PROCESSED_DIR) -> None:
  out_dir.mkdir(parents=True, exist_ok=True)

  strat_key = out_df["T"].astype(str) + "_" + out_df["Y_conversion"].astype(str)

  train_df, temp_df = train_test_split(
      out_df, test_size=0.40, random_state= SEED, stratify=strat_key
  )

  temp_start = temp_df["T"].astype(str) + "_" + temp_df["Y_conversion"].astype(str)
  val_df, test_df = train_test_split(
      temp_df, test_size = 0.50, random_state=SEED, stratify=temp_start
  )
  val_df.to_parquet(out_dir / "val.parquet",index=False)
  test_df.to_parquet(out_dir / "test.parquet",index=False)
  (out_dir / "feature_cols.txt").write_text("\n".join(feature_cols))

  print("== Locked Startified Split Saved to Google Drive ===")
  for name, split in [("Train (60%)", train_df), ("Val (20%)", val_df), ("Test (20%)", test_df)]:
    arm_pcts = (split["T"].value_counts(normalize=True).sort_index() * 100).round(2).to_dict()
    conv_rate = split["Y_conversion"].mean() * 100
    mean_spend =  split["Y_spend"].mean()
    print(f"{name}: n={len(split):,} | Arms %={arm_pcts} | Conv = {conv_rate: .3f}% | Mean Spend=${mean_spend: .3f}")

if __name__ == "__main__":
  raw_df = pd.read_csv(RAW_PATH)
  assert len(raw_df) == 64000
  clean_df, feat_cols = encode_hillstrom(raw_df)
  create_locked_splits(clean_df, feat_cols)
