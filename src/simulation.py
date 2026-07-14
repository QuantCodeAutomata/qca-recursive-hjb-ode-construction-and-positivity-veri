import numpy as np
from scipy.interpolate import interp1d
from typing import Dict, Tuple, Optional, Callable

from .coefficients import ModelParams, compute_alpha
from .state_enum import (
    get_surviving_assets,
    get_post_default_state,
    state_to_index,
    index_to_state,
)
from .portfolio import (
    compute_optimal_portfolio_at_t,
    compute_optimal_consumption_at_t,
    precompute_optimal_controls,
)

_FLOOR = 1e-12


def _lookup_pi_precomp(
    t: float,
    i: int,
    h: Tuple,
    precomp: Dict[Tuple, Dict[str, object]],
) -> np.ndarray:
    """Fast pi^* lookup from precomputed table via linear interpolation."""
    entry = precomp[h]
    tg = entry['t_grid']
    pi_arr = entry['pi_star']   # (n_pts, m, n)
    idx = np.searchsorted(tg, t)
    idx = int(np.clip(idx, 0, len(tg) - 1))
    return pi_arr[idx, i, :]


def _lookup_c_precomp(
    t: float,
    i: int,
    h: Tuple,
    precomp: Dict[Tuple, Dict[str, object]],
) -> float:
    """Fast c^* lookup from precomputed table via nearest-neighbor."""
    entry = precomp[h]
    tg = entry['t_grid']
    c_arr = entry['c_star']   # (n_pts, m)
    idx = np.searchsorted(tg, t)
    idx = int(np.clip(idx, 0, len(tg) - 1))
    return float(c_arr[idx, i])


# ---------------------------------------------------------------------------
# Regime simulation
# ---------------------------------------------------------------------------

def simulate_regime_path(
    params: ModelParams,
    t0: float,
    T: float,
    i0: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate the regime process I_t via exact jump simulation.

    Uses exponential holding times and multinomial jump probabilities
    derived from the generator Q.

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    t0 : float
        Start time.
    T : float
        End time (horizon).
    i0 : int
        Initial regime index.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (jump_times, regimes) where jump_times[k] is the time of the k-th
        regime switch and regimes[k] is the regime active *after* that switch.
        regimes[0] = i0 always. If there are no switches, jump_times is empty
        and regimes = [i0].
    """
    jump_times_list = []
    regimes_list = [i0]
    current_t = t0
    current_i = i0

    while True:
        exit_rate = -params.Q[current_i, current_i]
        if exit_rate <= 0.0:
            # No exits from this state (absorbing or single-regime)
            break

        # Holding time
        hold = rng.exponential(1.0 / exit_rate)
        next_t = current_t + hold
        if next_t >= T:
            break

        # Choose destination state
        off_diag = params.Q[current_i].copy()
        off_diag[current_i] = 0.0
        probs = off_diag / exit_rate       # normalised transition probabilities
        candidates = np.arange(params.m)
        next_i = int(rng.choice(candidates, p=probs))

        jump_times_list.append(next_t)
        regimes_list.append(next_i)
        current_t = next_t
        current_i = next_i

    jump_times = np.array(jump_times_list, dtype=float)
    regimes = np.array(regimes_list, dtype=int)
    return jump_times, regimes


def _regime_at_t(
    t: float,
    jump_times: np.ndarray,
    regimes: np.ndarray,
) -> int:
    """Look up the regime active at time t given a pre-simulated path."""
    if len(jump_times) == 0:
        return int(regimes[0])
    idx = int(np.searchsorted(jump_times, t, side='right'))
    return int(regimes[idx])


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def compute_path_utility(
    t_path: np.ndarray,
    X_path: np.ndarray,
    c_path: np.ndarray,
    params: ModelParams,
) -> float:
    """Compute total path utility using trapezoidal integration.

    Total = integral_{t0}^{T} U_eta(c_t, X_t) dt + u(X_T)

    where:
        U_eta(c, x) = (c^eta * x^(1-eta))^(1-gamma) / (1-gamma)
        u(x)        = x^(1-gamma) / (1-gamma)

    c_path holds the consumption *amount* (not ratio), so U_eta is evaluated
    directly.

    Parameters
    ----------
    t_path : np.ndarray
        Time grid, shape (n_steps,).
    X_path : np.ndarray
        Wealth path, shape (n_steps,).
    c_path : np.ndarray
        Consumption amount path c_t = c_ratio_t * X_t, shape (n_steps,).
    params : ModelParams
        Model parameters.

    Returns
    -------
    float
        Total utility.
    """
    gamma = params.gamma
    eta = params.eta
    inv_coeff = 1.0 / (1.0 - gamma)

    # Running utility integrand: U_eta(c_t, X_t)
    c_safe = np.maximum(c_path, _FLOOR)
    X_safe = np.maximum(X_path, _FLOOR)
    integrand = ((c_safe ** eta) * (X_safe ** (1.0 - eta))) ** (1.0 - gamma) * inv_coeff

    running = float(np.trapz(integrand, t_path))
    terminal = float((X_safe[-1] ** (1.0 - gamma)) * inv_coeff)
    return running + terminal


# ---------------------------------------------------------------------------
# Wealth path simulation
# ---------------------------------------------------------------------------

def simulate_wealth_path(
    params: ModelParams,
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
    t0: float,
    x0: float,
    i0: int,
    h0: Tuple,
    strategy: str,
    rng: np.random.Generator,
    dt: float = 0.01,
    eps_pi: float = 1e-6,
    pi_override: Optional[Callable] = None,
    c_override: Optional[Callable] = None,
    precomp: Optional[Dict[Tuple, Dict[str, object]]] = None,
) -> Dict:
    """Simulate the controlled wealth process on [t0, T] using Euler-Maruyama.

    Log-wealth dynamics (Ito formula):

        d(log X) = [r(I) + pi^T(mu(I)-r(I)*1) - c_ratio
                    - 0.5*|Sigma^(H)(I)^T pi|^2] dt
                 + pi^T Sigma^(H)(I) dW

    Defaults are simulated via Bernoulli trials with prob lambda_j * dt.
    At default of asset j: log X -> log X + log(1 - pi_j).

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    phi_solutions : Dict[Tuple, Tuple[np.ndarray, np.ndarray]]
        Precomputed HJB solutions in original time.
    t0 : float
        Start time.
    x0 : float
        Initial wealth.
    i0 : int
        Initial regime.
    h0 : Tuple[int, ...]
        Initial default state.
    strategy : str
        One of 'optimal', 'riskless', 'perturbed', 'no_contagion', 'no_regime'.
    rng : np.random.Generator
        Random number generator.
    dt : float
        Euler-Maruyama step size.
    eps_pi : float
        Barrier slack for portfolio weights.
    pi_override : Callable, optional
        If provided, used instead of strategy-based pi. Signature: pi(t, i, h) -> (n,).
    c_override : Callable, optional
        If provided, used instead of strategy-based c_ratio. Signature: c(t, i, h) -> float.

    Returns
    -------
    Dict
        Keys: t_path, X_path, I_path, H_path, c_path, utility_path,
              total_utility, terminal_utility, intermediate_utility.
    """
    n_steps = max(int(np.ceil((params.T - t0) / dt)), 1)
    t_path = np.linspace(t0, params.T, n_steps + 1)
    dt_actual = t_path[1] - t_path[0]

    # Pre-simulate regime path
    jump_times, regimes = simulate_regime_path(params, t0, params.T, i0, rng)

    # Brownian increments: (n_steps, d+d_hat)
    total_d = params.d + params.d_hat
    dW = rng.standard_normal((n_steps, total_d)) * np.sqrt(dt_actual)

    logX = np.log(max(x0, _FLOOR))
    X_path = np.zeros(n_steps + 1)
    I_path = np.zeros(n_steps + 1, dtype=int)
    H_path = [h0] * (n_steps + 1)
    c_path = np.zeros(n_steps + 1)
    utility_path = np.zeros(n_steps + 1)

    X_path[0] = x0
    I_path[0] = i0
    H_path[0] = h0

    current_h = h0

    for step in range(n_steps):
        t = t_path[step]
        i_reg = _regime_at_t(t, jump_times, regimes)
        I_path[step] = i_reg

        surviving = get_surviving_assets(current_h)

        # --- Obtain controls ---
        if pi_override is not None:
            pi_full = np.asarray(pi_override(t, i_reg, current_h), dtype=float)
        elif precomp is not None and strategy in ('optimal', 'no_contagion', 'no_regime'):
            pi_full = _lookup_pi_precomp(t, i_reg if strategy != 'no_regime' else 0,
                                         current_h, precomp).copy()
        else:
            pi_full = _get_pi(
                t, i_reg, current_h, params, phi_solutions, strategy, eps_pi
            )

        if c_override is not None:
            c_ratio = float(c_override(t, i_reg, current_h))
        elif precomp is not None and strategy in ('optimal', 'no_contagion', 'no_regime'):
            c_ratio = _lookup_c_precomp(t, i_reg if strategy != 'no_regime' else 0,
                                        current_h, precomp)
        else:
            c_ratio = _get_c_ratio(
                t, i_reg, current_h, params, phi_solutions, strategy
            )

        X_now = np.exp(logX)
        c_amount = c_ratio * X_now
        c_path[step] = c_amount
        utility_path[step] = X_now

        # --- Continuous dynamics (Euler-Maruyama on log X) ---
        pi_surv = pi_full[surviving] if surviving else np.zeros(0)

        # Combined volatility matrix for surviving assets
        if surviving:
            sig_sys = params.sigma[i_reg][surviving, :]       # (|J|, d)
            sig_idio = params.sigma_hat[i_reg][surviving, :]  # (|J|, d_hat)
            Sigma = np.hstack([sig_sys, sig_idio])              # (|J|, d+d_hat)
            Sigma_T_pi = Sigma.T @ pi_surv                      # (d+d_hat,)
            vol_sq = float(Sigma_T_pi @ Sigma_T_pi)
            diffusion = float(pi_surv @ (Sigma @ dW[step]))
            mu_surv = params.mu[i_reg, surviving]
            excess_ret = float(pi_surv @ (mu_surv - params.r[i_reg]))
        else:
            vol_sq = 0.0
            diffusion = 0.0
            excess_ret = 0.0

        drift = params.r[i_reg] + excess_ret - c_ratio - 0.5 * vol_sq
        logX += drift * dt_actual + diffusion

        # --- Default events ---
        state_idx = state_to_index(current_h, params.n)
        for j in surviving:
            lam_j = params.lam[j, i_reg, state_idx]
            if rng.random() < lam_j * dt_actual:
                # Asset j defaults
                pi_j = float(pi_full[j])
                jump = np.log(max(1.0 - pi_j, _FLOOR))
                logX += jump
                current_h = get_post_default_state(current_h, j)
                # Update state_idx for remaining iterations within this step
                state_idx = state_to_index(current_h, params.n)
                # Re-check: if j is no longer in surviving after this, skip further
                surviving = get_surviving_assets(current_h)

        H_path[step + 1] = current_h
        X_path[step + 1] = np.exp(logX)

    # Terminal step
    i_term = _regime_at_t(params.T, jump_times, regimes)
    I_path[n_steps] = i_term
    X_T = X_path[n_steps]
    if c_override is not None:
        c_ratio_T = float(c_override(params.T, i_term, current_h))
    elif precomp is not None and strategy in ('optimal', 'no_contagion', 'no_regime'):
        c_ratio_T = _lookup_c_precomp(params.T,
                                      i_term if strategy != 'no_regime' else 0,
                                      current_h, precomp)
    else:
        c_ratio_T = _get_c_ratio(params.T, i_term, current_h, params, phi_solutions, strategy)
    c_path[n_steps] = c_ratio_T * X_T

    total_util = compute_path_utility(t_path, X_path, c_path, params)
    terminal_util = float((max(X_T, _FLOOR) ** (1.0 - params.gamma)) / (1.0 - params.gamma))
    gamma = params.gamma
    eta = params.eta
    inv_c = 1.0 / (1.0 - gamma)
    c_safe = np.maximum(c_path[:-1], _FLOOR)
    X_safe = np.maximum(X_path[:-1], _FLOOR)
    integrand = ((c_safe ** eta) * (X_safe ** (1.0 - eta))) ** (1.0 - gamma) * inv_c
    intermediate_util = float(np.trapz(integrand, t_path[:-1]))

    return {
        't_path': t_path,
        'X_path': X_path,
        'I_path': I_path,
        'H_path': H_path,
        'c_path': c_path,
        'utility_path': utility_path,
        'total_utility': total_util,
        'terminal_utility': terminal_util,
        'intermediate_utility': intermediate_util,
    }


def _get_pi(
    t: float,
    i: int,
    h: Tuple,
    params: ModelParams,
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
    strategy: str,
    eps: float,
) -> np.ndarray:
    """Return the full-length portfolio vector for the given strategy."""
    if strategy == 'riskless':
        return np.zeros(params.n)
    if strategy == 'no_regime':
        # Use regime 0 controls always
        pi_mat = compute_optimal_portfolio_at_t(t, params, h, phi_solutions, eps)
        return pi_mat[0]
    if strategy == 'perturbed':
        pi_mat = compute_optimal_portfolio_at_t(t, params, h, phi_solutions, eps)
        pi_base = pi_mat[i]
        surviving = get_surviving_assets(h)
        perturbed = pi_base.copy()
        for j in surviving:
            perturbed[j] = min(pi_base[j] * 0.9, 1.0 - eps)
        return perturbed
    # 'optimal', 'no_contagion', and default: use full optimal
    pi_mat = compute_optimal_portfolio_at_t(t, params, h, phi_solutions, eps)
    return pi_mat[i]


def _get_c_ratio(
    t: float,
    i: int,
    h: Tuple,
    params: ModelParams,
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
    strategy: str,
) -> float:
    """Return the consumption-wealth ratio for the given strategy."""
    if strategy == 'no_regime':
        c_arr = compute_optimal_consumption_at_t(t, params, h, phi_solutions)
        return float(max(c_arr[0], _FLOOR))
    c_arr = compute_optimal_consumption_at_t(t, params, h, phi_solutions)
    return float(max(c_arr[i], _FLOOR))


# ---------------------------------------------------------------------------
# Monte Carlo estimators
# ---------------------------------------------------------------------------

def monte_carlo_estimate(
    params: ModelParams,
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
    t0: float,
    x0: float,
    i0: int,
    h0: Tuple,
    strategy: str,
    n_paths: int = 1000,
    dt: float = 0.01,
    seed: int = 42,
    precomp: Optional[Dict[Tuple, Dict[str, object]]] = None,
) -> Dict:
    """Run Monte Carlo simulation for a given strategy.

    Simulates n_paths independent wealth trajectories and estimates the
    expected total utility.

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    phi_solutions : Dict[Tuple, Tuple[np.ndarray, np.ndarray]]
        Precomputed HJB solutions.
    t0, x0, i0, h0 : initial conditions.
    strategy : str
        Control strategy identifier.
    n_paths : int
        Number of Monte Carlo paths.
    dt : float
        Euler-Maruyama step size.
    seed : int
        Random seed.
    precomp : optional precomputed control tables for fast lookup.

    Returns
    -------
    Dict
        Keys: mean_utility, std_error, ci_95, path_utilities, failed_paths.
    """
    rng = np.random.default_rng(seed=seed)
    path_utilities = []
    failed = 0

    for _ in range(n_paths):
        try:
            result = simulate_wealth_path(
                params, phi_solutions, t0, x0, i0, h0, strategy, rng, dt,
                precomp=precomp,
            )
            path_utilities.append(result['total_utility'])
        except Exception:
            failed += 1

    if not path_utilities:
        raise RuntimeError("All Monte Carlo paths failed.")

    utils = np.array(path_utilities)
    mean_u = float(np.mean(utils))
    std_u = float(np.std(utils, ddof=1))
    se = std_u / np.sqrt(len(utils))
    ci = (mean_u - 1.96 * se, mean_u + 1.96 * se)

    return {
        'mean_utility': mean_u,
        'std_error': se,
        'ci_95': ci,
        'path_utilities': utils,
        'failed_paths': failed,
    }


def compute_verification_error(
    params: ModelParams,
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
    t0: float,
    x0: float,
    i0: int,
    h0: Tuple,
    n_paths: int = 2000,
    dt: float = 0.05,
    seed: int = 42,
    n_precomp_pts: int = 50,
) -> Dict:
    """Compute the verification error Delta_verify = J_hat(pi*, c*) - V_cand.

    V_cand = x0^(1-gamma) / (1-gamma) * phi(t0, i0, h0).

    Precomputes controls on a time grid (n_precomp_pts points) to accelerate
    Monte Carlo simulation -- avoids running optimisation at every step.

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    phi_solutions : Dict[Tuple, Tuple[np.ndarray, np.ndarray]]
        Precomputed HJB solutions.
    t0, x0, i0, h0 : initial conditions.
    n_paths : int
        Number of Monte Carlo paths.
    dt : float
        Euler-Maruyama step size.
    seed : int
        Random seed.
    n_precomp_pts : int
        Number of time grid points for control precomputation.

    Returns
    -------
    Dict
        Keys: verification_error, ci_95, V_cand, J_hat, std_error.
    """
    # Build precomputed control tables once (shared across all paths)
    print("    Precomputing optimal controls on time grid...", flush=True)
    precomp = precompute_optimal_controls(params, phi_solutions,
                                          n_time_points=n_precomp_pts)
    print("    Precomputation done. Running MC paths...", flush=True)

    # Candidate value V_cand = x0^(1-gamma)/(1-gamma) * phi(t0, i0, h0)
    t_grid, phi = phi_solutions[h0]
    f = interp1d(t_grid, phi[i0], kind='linear',
                 bounds_error=False, fill_value=(phi[i0, 0], phi[i0, -1]))
    phi_val = float(f(t0))
    V_cand = (x0 ** (1.0 - params.gamma)) / (1.0 - params.gamma) * phi_val

    mc = monte_carlo_estimate(
        params, phi_solutions, t0, x0, i0, h0,
        strategy='optimal',
        n_paths=n_paths,
        dt=dt,
        seed=seed,
        precomp=precomp,
    )

    J_hat = mc['mean_utility']
    se = mc['std_error']
    error = J_hat - V_cand
    ci_lo, ci_hi = mc['ci_95']

    return {
        'verification_error': float(error),
        'ci_95': (float(ci_lo - V_cand), float(ci_hi - V_cand)),
        'V_cand': float(V_cand),
        'J_hat': float(J_hat),
        'std_error': float(se),
    }
