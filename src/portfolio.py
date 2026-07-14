import numpy as np
from scipy.optimize import minimize
from scipy.interpolate import interp1d
from typing import Dict, Tuple, Optional

from .coefficients import ModelParams, build_mu_tilde, build_Sigma_h, compute_alpha
from .state_enum import get_surviving_assets, get_post_default_state, state_to_index

# Custom implementation -- no library equivalent exists for this HJB portfolio problem


def compute_Hbar_h(pi: np.ndarray, params: ModelParams, h: Tuple, i: int) -> float:
    """Compute H_bar^(h)(pi, i).

    H_bar^(h)(pi, i) = (1-gamma) * [pi^T mu_tilde^(h)(i)
                        - gamma/2 * |Sigma^(h)(i)^T pi|^2]

    Parameters
    ----------
    pi : np.ndarray
        Portfolio weight vector restricted to surviving assets J(h), shape (|J(h)|,).
    params : ModelParams
        Model parameters.
    h : Tuple[int, ...]
        Current default state.
    i : int
        Regime index.

    Returns
    -------
    float
        Value of H_bar^(h)(pi, i).
    """
    surviving = get_surviving_assets(h)
    if not surviving:
        return 0.0
    mu_tilde = build_mu_tilde(params, h, i)          # (|J(h)|,)
    Sigma_h = build_Sigma_h(params, h, i)             # (|J(h)|, d+d_hat)
    Sigma_pi = Sigma_h.T @ pi                          # (d+d_hat,)
    return float((1.0 - params.gamma) * (pi @ mu_tilde - 0.5 * params.gamma * (Sigma_pi @ Sigma_pi)))


def compute_G_h(
    pi: np.ndarray,
    params: ModelParams,
    h: Tuple,
    i: int,
    phi_h: float,
    phi_neighbors: Dict[int, float],
    eps: float = 1e-6,
) -> float:
    """Compute G_h(pi; t, i).

    G_h(pi; t, i) = sum_{j in J(h)} (1-pi_j)^(1-gamma) * phi(t,i,h_tilde^j) * lambda_j(i,h)
                    + H_bar^(h)(pi, i) * phi(t, i, h)

    The factor (1-pi_j)^(1-gamma) diverges as pi_j -> 1 when gamma > 1 (natural barrier).
    The argument eps is used to clip pi_j to at most 1-eps before evaluating.

    Parameters
    ----------
    pi : np.ndarray
        Portfolio weights for surviving assets, shape (|J(h)|,).
    params : ModelParams
        Model parameters.
    h : Tuple[int, ...]
        Current default state.
    i : int
        Regime index.
    phi_h : float
        phi(t, i, h) -- value function coefficient for current state.
    phi_neighbors : Dict[int, float]
        Maps asset index j -> phi(t, i, h_tilde^j) for each j in J(h).
    eps : float
        Lower bound for (1 - pi_j) to prevent singularity.

    Returns
    -------
    float
        Value of G_h(pi; t, i).
    """
    surviving = get_surviving_assets(h)
    if not surviving:
        return float((1.0 - params.gamma) * 0.0)  # no portfolio term

    state_idx = state_to_index(h, params.n)
    jump_term = 0.0
    for k, j in enumerate(surviving):
        one_minus_pi = max(1.0 - float(pi[k]), eps)
        phi_nbr = phi_neighbors[j]
        lam_j = params.lam[j, i, state_idx]
        jump_term += (one_minus_pi ** (1.0 - params.gamma)) * phi_nbr * lam_j

    hbar = compute_Hbar_h(pi, params, h, i)
    return jump_term + hbar * phi_h


def _g_grad(
    pi: np.ndarray,
    params: ModelParams,
    h: Tuple,
    i: int,
    phi_h: float,
    phi_neighbors: Dict[int, float],
    eps: float,
) -> np.ndarray:
    """Analytical gradient of G_h w.r.t. pi."""
    surviving = get_surviving_assets(h)
    state_idx = state_to_index(h, params.n)
    mu_tilde = build_mu_tilde(params, h, i)
    Sigma_h = build_Sigma_h(params, h, i)
    SigSigT_pi = Sigma_h @ (Sigma_h.T @ pi)   # (|J(h)|,) -- (ΣΣ^T) pi

    grad = np.zeros(len(surviving))
    for k, j in enumerate(surviving):
        one_minus_pi = max(1.0 - float(pi[k]), eps)
        phi_nbr = phi_neighbors[j]
        lam_j = params.lam[j, i, state_idx]
        # d/d pi_k [(1-pi_k)^(1-gamma)] = -(1-gamma)(1-pi_k)^(-gamma)
        d_jump = -(1.0 - params.gamma) * (one_minus_pi ** (-params.gamma)) * phi_nbr * lam_j
        # d/d pi_k [H_bar * phi_h] = (1-gamma)[mu_tilde_k - gamma*(ΣΣ^T pi)_k] * phi_h
        d_hbar = (1.0 - params.gamma) * (mu_tilde[k] - params.gamma * SigSigT_pi[k]) * phi_h
        grad[k] = d_jump + d_hbar
    return grad


def minimize_G_h(
    params: ModelParams,
    h: Tuple,
    i: int,
    phi_h: float,
    phi_neighbors: Dict[int, float],
    n_starts: int = 5,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, float]:
    """Find pi^*(t, i, h) as the unique minimizer of G_h over (-inf, 1)^|J(h)|.

    The objective G_h is strictly convex in pi when Sigma^(h)(i)Sigma^(h)(i)^T is
    positive definite and all lambda_j > 0, ensuring a unique global minimum.

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    h : Tuple[int, ...]
        Current default state.
    i : int
        Regime index.
    phi_h : float
        Value function coefficient phi(t, i, h).
    phi_neighbors : Dict[int, float]
        Maps asset index j -> phi(t, i, h_tilde^j) for j in J(h).
    n_starts : int
        Number of random starting points for multi-start robustness.
    eps : float
        Bound slack: pi_j <= 1 - eps enforced via L-BFGS-B bounds.

    Returns
    -------
    Tuple[np.ndarray, float]
        (pi_star, G_min) where pi_star has shape (|J(h)|,).
    """
    surviving = get_surviving_assets(h)
    k_dim = len(surviving)
    if k_dim == 0:
        return np.zeros(0), 0.0

    # Upper bound for each pi component
    bounds = [(-50.0, 1.0 - eps)] * k_dim

    def obj(pi_vec: np.ndarray) -> float:
        return compute_G_h(pi_vec, params, h, i, phi_h, phi_neighbors, eps)

    def grad(pi_vec: np.ndarray) -> np.ndarray:
        return _g_grad(pi_vec, params, h, i, phi_h, phi_neighbors, eps)

    def obj_and_grad(pi_vec: np.ndarray):
        return obj(pi_vec), grad(pi_vec)

    # Merton-type starting point: (ΣΣ^T)^{-1} mu_tilde / gamma (clipped to bounds)
    Sigma_h = build_Sigma_h(params, h, i)
    SigSigT = Sigma_h @ Sigma_h.T  # (k_dim, k_dim)
    mu_tilde = build_mu_tilde(params, h, i)
    try:
        pi_merton = np.linalg.solve(SigSigT, mu_tilde) / params.gamma
    except np.linalg.LinAlgError:
        pi_merton = np.zeros(k_dim)
    pi_merton = np.clip(pi_merton, -10.0, 1.0 - eps)

    starts = [pi_merton, np.zeros(k_dim)]
    rng = np.random.default_rng(seed=0)
    for _ in range(n_starts - 2):
        pi_rand = rng.uniform(-1.0, 0.9, size=k_dim)
        starts.append(np.clip(pi_rand, -50.0, 1.0 - eps))

    best_pi = starts[0].copy()
    best_val = np.inf
    for pi0 in starts:
        res = minimize(
            obj_and_grad,
            pi0,
            method='L-BFGS-B',
            jac=True,
            bounds=bounds,
            options={'maxiter': 500, 'ftol': 1e-14, 'gtol': 1e-10},
        )
        if res.fun < best_val:
            best_val = float(res.fun)
            best_pi = res.x.copy()

    return best_pi, best_val


def compute_optimal_portfolio_at_t(
    t: float,
    params: ModelParams,
    h: Tuple,
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute the optimal portfolio pi^*(t, i, h) for all regimes.

    Defaulted assets receive zero weight. Surviving assets are found by
    minimizing G_h for each regime i independently.

    Parameters
    ----------
    t : float
        Time in original (forward) time.
    params : ModelParams
        Model parameters.
    h : Tuple[int, ...]
        Current default state.
    phi_solutions : Dict[Tuple, Tuple[np.ndarray, np.ndarray]]
        Maps h -> (t_orig, phi) for each default state. phi has shape (m, n_pts).
    eps : float
        Barrier slack for (1 - pi_j).

    Returns
    -------
    np.ndarray
        Shape (m, n) optimal portfolio; defaulted asset columns are zero.
    """
    surviving = get_surviving_assets(h)
    pi_star = np.zeros((params.m, params.n))
    if not surviving:
        return pi_star

    # Build interpolators for all relevant states
    def interp_phi(state: Tuple, i_regime: int, t_query: float) -> float:
        t_grid, phi = phi_solutions[state]
        # interp1d expects ascending x; t_grid may be ascending or descending
        if t_grid[0] > t_grid[-1]:
            t_grid = t_grid[::-1]
            phi = phi[:, ::-1]
        f = interp1d(t_grid, phi[i_regime], kind='linear',
                     bounds_error=False, fill_value=(phi[i_regime, 0], phi[i_regime, -1]))
        return max(float(f(t_query)), 1e-12)

    for i in range(params.m):
        phi_h_val = interp_phi(h, i, t)
        phi_nbrs: Dict[int, float] = {}
        for j in surviving:
            h_tilde_j = get_post_default_state(h, j)
            phi_nbrs[j] = interp_phi(h_tilde_j, i, t)

        pi_opt, _ = minimize_G_h(params, h, i, phi_h_val, phi_nbrs, eps=eps)
        for k, j in enumerate(surviving):
            pi_star[i, j] = pi_opt[k]

    return pi_star


def compute_optimal_consumption_at_t(
    t: float,
    params: ModelParams,
    h: Tuple,
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Compute the optimal consumption-wealth ratio c^*(t, i, h) for all regimes.

    c^*(t, i, h) = (phi(t, i, h) / eta)^(1 / (alpha - 1))

    where alpha = eta * (1 - gamma) < 0, so the exponent 1/(alpha-1) < 0,
    making c^* a decreasing function of phi.

    Parameters
    ----------
    t : float
        Time in original (forward) time.
    params : ModelParams
        Model parameters.
    h : Tuple[int, ...]
        Current default state.
    phi_solutions : Dict[Tuple, Tuple[np.ndarray, np.ndarray]]
        Maps h -> (t_orig, phi).

    Returns
    -------
    np.ndarray
        Shape (m,) optimal consumption-wealth ratios, all positive.
    """
    alpha = compute_alpha(params)
    exponent = 1.0 / (alpha - 1.0)   # negative

    t_grid, phi = phi_solutions[h]
    if t_grid[0] > t_grid[-1]:
        t_grid = t_grid[::-1]
        phi = phi[:, ::-1]

    c_star = np.zeros(params.m)
    for i in range(params.m):
        f = interp1d(t_grid, phi[i], kind='linear',
                     bounds_error=False, fill_value=(phi[i, 0], phi[i, -1]))
        phi_val = max(float(f(t)), 1e-12)
        c_star[i] = (phi_val / params.eta) ** exponent

    return c_star


def precompute_optimal_controls(
    params: ModelParams,
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
    n_time_points: int = 100,
    eps: float = 1e-6,
    n_starts: int = 2,
) -> Dict[Tuple, Dict[str, object]]:
    """Precompute optimal portfolio and consumption on a uniform time grid.

    Returns a dict mapping h -> {
        't_grid': np.ndarray,
        'pi_star': np.ndarray shape (n_pts, m, n),
        'c_star':  np.ndarray shape (n_pts, m),
    }
    so simulation can interpolate without running optimisation at every step.
    """
    from .state_enum import enumerate_default_states
    alpha = compute_alpha(params)
    exponent = 1.0 / (alpha - 1.0)
    t_grid = np.linspace(0.0, params.T, n_time_points)

    all_states = enumerate_default_states(params.n)
    precomp: Dict[Tuple, Dict[str, object]] = {}

    for h in all_states:
        surviving = get_surviving_assets(h)
        pi_arr = np.zeros((n_time_points, params.m, params.n))
        c_arr = np.zeros((n_time_points, params.m))

        # Build interpolators for phi solutions
        def _phi_interp(state: Tuple, i_regime: int, t_val: float) -> float:
            tg, ph = phi_solutions[state]
            if tg[0] > tg[-1]:
                tg = tg[::-1]; ph = ph[:, ::-1]
            f = interp1d(tg, ph[i_regime], kind='linear',
                         bounds_error=False,
                         fill_value=(ph[i_regime, 0], ph[i_regime, -1]))
            return max(float(f(t_val)), 1e-12)

        for k_t, t in enumerate(t_grid):
            for i in range(params.m):
                # Consumption
                phi_val = _phi_interp(h, i, t)
                c_arr[k_t, i] = (phi_val / params.eta) ** exponent

                # Portfolio
                if not surviving:
                    continue
                phi_nbrs = {j: _phi_interp(get_post_default_state(h, j), i, t)
                            for j in surviving}
                pi_opt, _ = minimize_G_h(params, h, i, phi_val, phi_nbrs,
                                         n_starts=n_starts, eps=eps)
                for k_j, j in enumerate(surviving):
                    pi_arr[k_t, i, j] = pi_opt[k_j]

        precomp[h] = {'t_grid': t_grid, 'pi_star': pi_arr, 'c_star': c_arr}

    return precomp


def verify_convexity_hessian(
    params: ModelParams,
    h: Tuple,
    i: int,
    phi_h: float,
    phi_neighbors: Dict[int, float],
    pi_test: np.ndarray,
    eps: float = 1e-4,
) -> bool:
    """Numerically verify strict convexity of G_h via positive-definite Hessian.

    Uses second-order central finite differences to approximate the Hessian
    at pi_test and checks whether all eigenvalues are positive.

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    h : Tuple[int, ...]
        Current default state.
    i : int
        Regime index.
    phi_h : float
        Value function coefficient phi(t, i, h).
    phi_neighbors : Dict[int, float]
        Neighbor value function coefficients.
    pi_test : np.ndarray
        Point at which to evaluate the Hessian.
    eps : float
        Finite difference step size.

    Returns
    -------
    bool
        True if the numerical Hessian is positive definite at pi_test.
    """
    k_dim = len(pi_test)
    if k_dim == 0:
        return True

    hess = np.zeros((k_dim, k_dim))
    barrier_eps = 1e-8
    for j in range(k_dim):
        for l in range(k_dim):
            ej = np.zeros(k_dim)
            el = np.zeros(k_dim)
            ej[j] = eps
            el[l] = eps
            f_pp = compute_G_h(pi_test + ej + el, params, h, i, phi_h, phi_neighbors, barrier_eps)
            f_pm = compute_G_h(pi_test + ej - el, params, h, i, phi_h, phi_neighbors, barrier_eps)
            f_mp = compute_G_h(pi_test - ej + el, params, h, i, phi_h, phi_neighbors, barrier_eps)
            f_mm = compute_G_h(pi_test - ej - el, params, h, i, phi_h, phi_neighbors, barrier_eps)
            hess[j, l] = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps ** 2)

    eigvals = np.linalg.eigvalsh(hess)
    return bool(np.all(eigvals > 0))
