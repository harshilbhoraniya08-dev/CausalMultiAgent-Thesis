from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

# custom 5-fold Cross-Fitted Doubly Robust and 20x Bootstrap Estimator

def make_lgb_regressor(seed: int = 42) -> lgb.LGBMRegressor:
  """Shallow , Regularized LightGBM regressor suited for spare (<1%) spend uplift."""
  return lgb.LGBMRegressor(
      n_estimators=120,
      learning_rate=0.03,
      max_depth=4,
      num_leaves=15,
      min_child_samples=50,
      subsample_for_bin=20000,
      colsample_bytree=0.8,
      subsample=0.8,
      random_state=seed,
      n_jobs=-1,
      verbose=-1
  )


def compute_cross_fitted_dr_pseudo_outcomes(
    X: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    """
    Compute 5-fold out-of-fold nuisance predictions mu_hat(x,t), propensities e_t(x) and the doubly-Roubst pseudo-outcome matrix
    Y_tilde of shape (N, K) for arms t in {1,2}.

    formula (kennedy 2023, Secc. 2 Eq. 3):
      Y_tilde_{i,t} = (mu_t(x_i) - mu_0(x_i)) + I(T_i ==t)/e_t(x_i) * (Y_i - mu_t(x_i)) - I(T_i == 0)/e_0(x_i) * (Y_i - mu_0(x_i)
    """

    n_samples = len(Y)
    arms =[0,1,2]
    mu_hat = np.zeros((n_samples, 3), dtype=float)
    e_hat = np.zeros((n_samples, 3), dtype=float)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, T)):
      X_tr, T_tr, Y_tr= X[train_idx], T[train_idx], Y[train_idx]
      X_va = X[val_idx]

      for t in arms:
        p_t = np.clip(np.mean(T_tr == t), 0.05, 0.90)
        e_hat[val_idx, t] = p_t

        mask_t = T_tr == t
        reg_t = make_lgb_regressor(seed=seed + fold_idx * 10 + t)
        reg_t.fit(X_tr[mask_t], Y_tr[mask_t])
        mu_hat[val_idx, t]  = reg_t.predict(X_va)
    Y_tilde = np.zeros((n_samples,2), dtype=float)
    ind_0 = (T == 0).astype(float)
    corr_0 = (ind_0/ e_hat[:, 0]) * (Y- mu_hat[:, 0])

    for idx, t in enumerate([1,2]):
      ind_t = (T == t).astype(float)
      corr_t = (ind_t / e_hat[:, t]) * (Y - mu_hat[:, t])
      Y_tilde[:, idx] = (mu_hat[:, t] - mu_hat[:, 0]) + corr_t - corr_0

    return Y_tilde, mu_hat, e_hat

class CrossFittedDRLearner:
    """Custom %-flod cross-fitted Doubly-Robust Learner"""

    def __init__(self, n_splits: int = 5, seed: int = 42):
      self.n_splits = n_splits
      self.seed = seed
      self.effect_models_ : dict[int, lgb.LGBMRegressor] = {}
      self.nuisance_models_ : dict[int, lgb.LGBMRegressor] = {}
      self.propensities_: np.ndarray = np.array([1/3, 1/3, 1/3])

    def fit(self, X:np.ndarray, T: np.ndarray, Y: np.ndarray) -> "CrossFittedDRLearner":
      Y_tilde, _, _  =  compute_cross_fitted_dr_pseudo_outcomes(
          X, T, Y , n_splits=self.n_splits, seed=self.seed
      )

      for idx, t in enumerate([1,2]):
        model = make_lgb_regressor(seed=self.seed + 100 + t)
        model.fit(X, Y_tilde[:, idx])
        self.effect_models_[t] = model

      for t in [0, 1, 2]:
        self.propensities_[t] = float(np.mean(T == t))
        reg_t = make_lgb_regressor(seed=self.seed + 200 + t)
        reg_t.fit(X[T == t], Y[T == t])
        self.nuisance_models_[t] = reg_t

      return self

    def predict_uplift(self, X: np.ndarray) -> np.ndarray:
      """Return (N, 2) matrix of predicted uplift [tau_1(x), tau_2(x)]"""
      tau_1 = self.effect_models_[1].predict(X)
      tau_2 = self.effect_models_[2].predict(X)
      return np.column_stack([tau_1, tau_2])

    def predict_outcomes(self, X: np.ndarray) -> np.ndarray:
      """Return (N, 3) matrix of predict basline/arm outcomes [mu_0, mu_1, mu_2]"""
      return np.column_stack([
          self.nuisance_models_[t].predict(X) for t in [0,1,2]
      ])

def fit_bootstrap_dr_ensemble(
    X_train : np.ndarray,
    T_train : np.ndarray,
    Y_train : np.ndarray,
    X_target: np.ndarray,
    n_bootstrap: int = 20,
    n_splits: int = 5,
    seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

  """
    Run B = 20 bootstrap resamples of CrossFittedDRLearner to produce:
      - mu_uplift :    (N_target, 2) mean predicted uplift across bootstrap runs
      - sigms_uplift : (N_target, 2) epistemuc standard deviation across bootstrap runs
      - all_draws:     (B, N_target, 2) raw bootstrap uplift draws
  """
  rng = np.random.default_rng(seed)
  n_train = len(Y_train)
  n_target = len(X_target)
  all_draws = np.zeros((n_bootstrap, n_target, 2), dtype=float)


  for b in range(n_bootstrap):
    boot_idx = rng.choice(n_train, size=n_train, replace=True)
    learner = CrossFittedDRLearner(n_splits=n_splits, seed=seed + b * 17)
    learner.fit(X_train[boot_idx], T_train[boot_idx], Y_train[boot_idx])
    all_draws[b] = learner.predict_uplift(X_target)
    if(b + 1) % 5 == 0:
      print(f" [Bootstrap DR] completed {b + 1}/{n_bootstrap} resamples...")

  mu_uplift = np.mean(all_draws, axis=0)
  sigma_uplift = np.std(all_draws, axis=0, ddof=1)
  return mu_uplift, sigma_uplift, all_draws

def fit_baseline_learners(X_train: np.ndarray, T_train: np.ndarray, Y_train: np.ndarray, X_target: np.ndarray, seed: int = 42) -> dict[str, np.ndarray]:
  """Fits peer-reviewed S-Learner and T-lerner baselines (kunzel et al. 2019)"""
  t_models = {}
  for t in [0,1,2]:
    m = make_lgb_regressor(seed=seed + 300 + t)
    m.fit(X_train[T_train == t], Y_train[T_train == t])
    t_models[t] = m
  tau_t = np.column_stack([
      t_models[1].predict(X_target) - t_models[0].predict(X_target),
      t_models[2].predict(X_target) - t_models[0].predict(X_target)
  ])

  X_s_tr = np.column_stack([X_train, (T_train == 1).astype(float), (T_train == 2).astype(float)])
  s_model = make_lgb_regressor(seed=seed + 400)
  s_model.fit(X_s_tr, Y_train)

  zeros = np.zeros(len(X_target))
  ones = np.ones(len(X_target))
  pred_0 = s_model.predict(np.column_stack([X_target, zeros, zeros]))
  pred_1 = s_model.predict(np.column_stack([X_target, ones, zeros]))
  pred_2 = s_model.predict(np.column_stack([X_target, zeros, ones]))
  tau_s = np.column_stack([pred_1 - pred_0, pred_2 - pred_0])

  return {"T_Learner": tau_t, "S_Learner":tau_s}

if __name__ == "__main__":

  data_dir = Path("data/processed")
  feature_cols = (data_dir /"feature_cols.txt").read_text().splitlines()
  train_df = pd.read_parquet(data_dir/ "train.parquet")
  val_df = pd.read_parquet(data_dir / "val.parquet")

  X_tr, T_tr, Y_tr = train_df[feature_cols].to_numpy(), train_df["T"].to_numpy(), train_df["Y_spend"].to_numpy()
  X_va = val_df[feature_cols].to_numpy()

  print(" Running 20x Bootstrap 5-fold Cross-Fitted DR-learner on Hillstrom....")
  mu_va, sigma_va, _ = fit_bootstrap_dr_ensemble(X_tr, T_tr,Y_tr, X_va, n_bootstrap=20, n_splits=5, seed=42)

  np.save(data_dir / "val_dr_mu.npy", mu_va)
  np.save(data_dir / "val_dr_sigma.npy", sigma_va)
  print(f"Saved val_dr_mu.npy & val_dr_sigma.npy | Mean Uplift (Mens, Womens): ${mu_va.mean(axis=0).round(3)}")
  print(f"Mean Epistemic Uncertainity Sigma (Mens, Women): ${sigma_va.mean(axis=0).round(3)}")




