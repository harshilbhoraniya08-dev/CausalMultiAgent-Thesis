
import numpy as np

def evaluate_policy_off_policy(
    T_logged: np.ndarray,
    Y_logged: np.ndarray,
    pi_target: np.ndarray,
    propensities: np.ndarray,
    mu_hat: np.ndarray,
    unit_costs: np.ndarray | None = None,
    n_boot: int = 500,
    seed: int =42) -> dict[str, dict[str, float]]:

    """
    Computes unbiased off-policy net value estimates (IPW, SNIPS and Doubly-Robust) for a deterministic target policy pi_target in {0,1,2} on logged RCT data.

    Parameter
    ==================
    T_logged      : (N,) inte array of logged RCT arms {0,1,2}
    Y_logged      : (N,) float array of observed spend outcomes
    pi_target     : (N,) int array of target policy arm assigemnts {0,1,2}
    propensities  : (3,) or (N,3) logging propensity score e_t(x)
    mu_hat        : (N,3) cross-fitted outcome predictions [mu_0, mu_1, mu_2]
    unit_costs    : (3,) cost per arm (default: [0.0, 0.05, 0.05])
    n_boot        : bootstrap resamples for standard errors and 95% CIs

    """

    if unit_costs is None:
      unit_costs = np.array([0.0, 0.05, 0.05], dtype=float)

    n = len(Y_logged)
    if propensities.ndim == 1:
      e_mat = np.broadcast_to(propensities, (n, 3))
    else:
      e_mat = propensities

    #Net loged reward = gross spend minus campaing send cost of logged arm

    net_Y_logged = Y_logged - unit_costs[T_logged]
    net_mu_hat = mu_hat - unit_costs[None, :]

    #Importanc weight w_i = I(T_i == pi(x_i))/ e_{pi(x_i)}(x_i)
    match = (T_logged == pi_target).astype(float)
    target_propensity = e_mat[np.arange(n), pi_target]
    weights = match / np.clip(target_propensity, 1e-4, 1.0)

    # 1: Horvitz thomson inverse propensity weighting (IPW)
    ipw_terms = weights * net_Y_logged
    v_ipw = float(np.mean(ipw_terms))

    #2 . self normalized IPW(SNIPS) - reduces variance on sparse ooutcomes
    weight_sum = float(np.sum(weights))
    v_snips = float(np.sum(ipw_terms) / weight_sum) if weight_sum > 0 else 0.0

    #3 Doubly-Robust Policy Evaluator (DR-OPE)
    direct_pred = net_mu_hat[np.arange(n), pi_target]
    logged_pred = net_mu_hat[np.arange(n), T_logged]
    dr_terms = direct_pred + weights * (net_Y_logged - logged_pred)
    v_dr = float(np.mean(dr_terms))

    # Paired bootstrap confidence intervals
    rng = np.random.default_rng(seed)
    boot_ipw = np.zeros(n_boot)
    boot_snips = np.zeros(n_boot)
    boot_dr = np.zeros(n_boot)

    for b in range(n_boot):
      idx = rng.choice(n, size=n, replace=True)
      w_b = weights[idx]
      ipw_b = ipw_terms[idx]
      boot_ipw[b] = np.mean(ipw_b)
      w_sum_b = np.sum(w_b)
      boot_snips[b] = np.sum(ipw_b) / w_sum_b if w_sum_b > 0 else 0.0
      boot_dr[b] = np.mean(dr_terms[idx])

    def summarize(point: float, dist: np.ndarray) -> dict[str, float]:
      return {
          "estimate": round(point, 5),
          "std_err": round(float(np.std(dist, ddof=1)), 5),
          "ci_lower_95": round(float(np.percentile(dist, 2.5)), 5),
          "ci_upper_95": round(float(np.percentile(dist, 97.5)), 5)

      }

    return {
        "IPW": summarize(v_ipw, boot_ipw),
        "SNIPS": summarize(v_snips, boot_snips),
        "DR": summarize(v_dr, boot_dr),
        "effective_sample_size": round(float((np.sum(weights) ** 2) / (np.sum(weights ** 2) + 1e-12)), 1)

    }

def evaluate_incremental_lift_vs_control(
    T_logged: np.ndarray,
    Y_logged: np.ndarray,
    pi_target: np.ndarray,
    propensities: np.ndarray,
    mu_hat: np.ndarray,
    unit_costs: np.ndarray | None = None,
    n_boot: int = 500,
    seed: int = 42) -> dict[str, float]:

    """
    Computes Doubly-robust incremental net lift Delta_V(pi) = V_DR(pi) - V_DR(pi_0)
    relative to the Do-Nothing (control = 0) baseline , plus 95% Lower confidence Bound (LCB).
    """

    if unit_costs is None:
      unit_costs = np.array([0.0, 0.05, 0.05], dtype=float)

    n = len(Y_logged)
    e_mat = np.broadcast_to(propensities, (n,3)) if propensities.ndim == 1 else propensities

    net_Y_logged = Y_logged - unit_costs[T_logged]
    net_mu_hat = mu_hat - unit_costs[None, :]

    #DR influence score for traget policy pi
    w_pi = (T_logged == pi_target).astype(float) / np.clip(e_mat[np.arange(n), pi_target], 1e-4, 1.0)
    psi_pi = net_mu_hat[np.arange(n), pi_target] + w_pi *(net_Y_logged - net_mu_hat[np.arange(n), T_logged])


    #DR influence score for contol policy (all 0)
    w_0 = (T_logged == 0).astype(float) / np.clip(e_mat[:, 0], 1e-4, 1.0)
    psi_0 = net_mu_hat[:, 0] + w_0 * (net_Y_logged - net_mu_hat[np.arange(n), T_logged])

    diff_terms = psi_pi - psi_0
    delta_point = float(np.mean(diff_terms))
    std_err = float(np.std(diff_terms, ddof=1)/ np.sqrt(n))

    rng = np.random.default_rng(seed)
    boot_deltas = np.array([np.mean(diff_terms[rng.choice(n, size=n, replace=True)]) for _ in range(n_boot)])

    return{
        "incremental_net_lift_per_user": round(delta_point, 5),
        "total_incremental_net_lift": round(delta_point * n, 2),
        "std_err": round(std_err,5),
        "lcb_95": round(float(np.percentile(boot_deltas, 5.0)), 5),
        "ucb_95": round(float(np.percentile(boot_deltas, 95.0)),5)
    }



