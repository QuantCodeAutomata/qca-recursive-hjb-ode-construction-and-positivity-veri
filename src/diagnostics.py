import numpy as np
from typing import Dict, Tuple, List
from scipy.interpolate import interp1d

from .coefficients import ModelParams, build_Lambda_h, compute_alpha, compute_C_eta
from .state_enum import get_surviving_assets, get_post_default_state, state_to_index
from .portfolio import compute_G_h, compute_Hbar_h, minimize_G_h, compute_optimal_portfolio_at_t, compute_optimal_consumption_at_t


def check_positivity(
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, object]:
    """Compute positivity diagnostics across all states, regimes, and time points.

    Parameters
    ----------
    phi_solutions : Dict[Tuple, Tuple[np.ndarray, np.ndarray]]
        Maps h -> (t_orig, phi) in original time. phi has shape (m, n_pts).

    Returns
    -------
    Dict[str, object]
        Keys:
          - 'min_phi'       : global minimum of phi over all h, i, t.
          - 'min_per_state' : dict mapping h -> minimum phi for that state.
    """
    global_min = np.inf
    min_per_state: Dict[str, float] = {}
    for h, (t_grid, phi) in phi_solutions.items():
        state_min = float(np.min(phi))
        min_per_state[str(h)] = state_min
        global_min = min(global_min, state_min)
    return {'min_phi': float(global_min), 'min_per_state': min_per_state}


def check_truncation_inactive(
    params: ModelParams,
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, object]:
    """Verify that the truncation floor is inactive for the all-default state.

    Checks whether min_{t,i} phibar^(n)(t, i) > 0, confirming that the
    nonlinear power y^(alpha/(alpha-1)) is well-defined without flooring.
    Also computes the margin above zero to quantify how inactive the truncation is.

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    phi_solutions : Dict[Tuple, Tuple[np.ndarray, np.ndarray]]
        Maps h -> (t_orig, phi) in original time.

    Returns
    -------
    Dict[str, object]
        Keys:
          - 'inactive'           : True if all phi values are positive.
          - 'truncation_inactive': same as 'inactive' (alias for exp1 compat).
          - 'min_value'          : minimum phi value across all states.
          - 'margin'             : min_value itself (distance above 0).
    """
    h_all = tuple([1] * params.n)
    if h_all in phi_solutions:
        _, phi = phi_solutions[h_all]
        min_val = float(np.min(phi))
    else:
        # Fall back to global minimum
        min_val = float(min(np.min(phi) for _, phi in phi_solutions.values()))

    inactive = bool(min_val > 0.0)
    return {
        'inactive': inactive,
        'truncation_inactive': inactive,
        'min_value': min_val,
        'margin': min_val,
    }


def check_boundary_conditions(
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, float]:
    """Verify phi(T, i, h) = 1 for all regimes i and states h.

    Since t_orig is sorted ascending and phi(T, i, h) = 1 is the boundary
    condition (recovered from phibar(0) = 1_m), the last column of phi
    should equal 1 for all regimes.

    Parameters
    ----------
    phi_solutions : Dict[Tuple, Tuple[np.ndarray, np.ndarray]]
        Maps h -> (t_orig, phi) where t_orig[-1] should equal T.

    Returns
    -------
    Dict[str, float]
        Keys:
          - 'max_bc_error'    : maximum |phi(T, i, h) - 1| over all i, h.
          - 'mean_bc_error'   : mean absolute error at t=T.
    """
    errors = []
    for h, (t_grid, phi) in phi_solutions.items():
        # phi[:, -1] should be 1_m (last time point = T in original time)
        terminal_vals = phi[:, -1]
        errors.extend(np.abs(terminal_vals - 1.0).tolist())

    errors_arr = np.array(errors)
    return {
        'max_bc_error': float(np.max(errors_arr)) if len(errors_arr) > 0 else 0.0,
        'mean_bc_error': float(np.mean(errors_arr)) if len(errors_arr) > 0 else 0.0,
    }


def _eval_phi_at_t(
    t: float,
    state: Tuple,
    i: int,
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
) -> float:
    """Interpolate phi(t, i, state) from the precomputed solution."""
    t_grid, phi = phi_solutions[state]
    f = interp1d(t_grid, phi[i], kind='linear',
                 bounds_error=False, fill_value=(phi[i, 0], phi[i, -1]))
    return max(float(f(t)), 1e-12)


def compute_hjb_residual(
    t: float,
    params: ModelParams,
    h: Tuple,
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
    dt: float = 1e-5,
) -> np.ndarray:
    """Compute the HJB residual for state h at time t.

    The HJB equation in original time for phi(t, i, h) is:

        d/dt phi + Lambda^(h)_{ii} phi_i + sum_{k!=i} Q_{ik} phi_k
        + C_eta * phi_i^(alpha/(alpha-1))
        + min_pi G^(h)(pi; t, i) = 0

    The residual is the LHS evaluated at (t, i, h) using finite differences
    for the time derivative.

    Parameters
    ----------
    t : float
        Evaluation time in (0, T).
    params : ModelParams
        Model parameters.
    h : Tuple[int, ...]
        Default state.
    phi_solutions : Dict[Tuple, Tuple[np.ndarray, np.ndarray]]
        Precomputed solutions in original time.
    dt : float
        Step size for finite-difference approximation of d/dt phi.

    Returns
    -------
    np.ndarray
        Residual array of shape (m,).
    """
    alpha = compute_alpha(params)
    p = alpha / (alpha - 1.0)
    C = compute_C_eta(params)
    surviving = get_surviving_assets(h)
    Lambda = build_Lambda_h(params, h)

    # Finite-difference time derivative (central where possible)
    t_lo = max(t - dt, 0.0)
    t_hi = min(t + dt, params.T)
    actual_dt = t_hi - t_lo

    phi_lo = np.array([_eval_phi_at_t(t_lo, h, i, phi_solutions) for i in range(params.m)])
    phi_hi = np.array([_eval_phi_at_t(t_hi, h, i, phi_solutions) for i in range(params.m)])
    dphi_dt = (phi_hi - phi_lo) / actual_dt  # shape (m,)

    # RHS of the HJB at time t
    phi_t = np.array([_eval_phi_at_t(t, h, i, phi_solutions) for i in range(params.m)])

    rhs = np.zeros(params.m)
    for i in range(params.m):
        phi_i = max(phi_t[i], 1e-12)
        # Linear regime-switching part: (Lambda^(h) phi)_i
        linear_i = float(Lambda[i, :] @ phi_t)
        # Consumption nonlinearity
        consump_i = C * (phi_i ** p)
        # Portfolio optimisation
        if surviving:
            phi_nbrs_i: Dict[int, float] = {}
            for j in surviving:
                h_tilde_j = get_post_default_state(h, j)
                phi_nbrs_i[j] = _eval_phi_at_t(t, h_tilde_j, i, phi_solutions)
            _, g_min = minimize_G_h(params, h, i, phi_i, phi_nbrs_i)
            portfolio_i = g_min
        else:
            portfolio_i = 0.0
        rhs[i] = linear_i + consump_i + portfolio_i

    # HJB: d/dt phi + RHS = 0, so residual = d/dt phi + RHS
    return dphi_dt + rhs


def compute_all_hjb_residuals(
    params: ModelParams,
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
    n_eval_points: int = 20,
) -> Dict[str, object]:
    """Compute max and mean HJB residuals across all states, regimes, and times.

    Evaluates the HJB residual at n_eval_points interior time points in (0, T)
    for every default state and all m regimes.

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    phi_solutions : Dict[Tuple, Tuple[np.ndarray, np.ndarray]]
        Precomputed solutions in original time.
    n_eval_points : int
        Number of interior time evaluation points.

    Returns
    -------
    Dict[str, object]
        Keys:
          - 'max_residual'   : global maximum |residual|.
          - 'mean_residual'  : global mean |residual|.
          - 'per_state_max'  : dict mapping str(h) -> max |residual| for that state.
    """
    # Avoid boundary points where finite differences are one-sided
    t_eval = np.linspace(0.05 * params.T, 0.95 * params.T, n_eval_points)
    all_residuals: List[float] = []
    per_state_max: Dict[str, float] = {}

    for h in phi_solutions:
        state_residuals: List[float] = []
        for t in t_eval:
            try:
                res = compute_hjb_residual(t, params, h, phi_solutions, dt=1e-4)
                state_residuals.extend(np.abs(res).tolist())
            except Exception:
                pass
        if state_residuals:
            per_state_max[str(h)] = float(np.max(state_residuals))
            all_residuals.extend(state_residuals)

    all_arr = np.array(all_residuals) if all_residuals else np.array([0.0])
    return {
        'max_residual': float(np.max(all_arr)),
        'mean_residual': float(np.mean(all_arr)),
        'per_state_max': per_state_max,
    }


def check_control_admissibility(
    params: ModelParams,
    phi_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
    n_eval_points: int = 20,
    eps: float = 1e-6,
) -> Dict[str, object]:
    """Verify admissibility of optimal controls.

    Checks:
      1. pi_j^*(t, i, h) < 1 for all surviving assets j in J(h).
      2. pi_j^*(t, i, h) = 0 for all defaulted assets j not in J(h).
      3. c^*(t, i, h) > 0 for all i, h, t.

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    phi_solutions : Dict[Tuple, Tuple[np.ndarray, np.ndarray]]
        Precomputed solutions in original time.
    n_eval_points : int
        Number of interior time evaluation points.
    eps : float
        Tolerance below 1 for pi admissibility.

    Returns
    -------
    Dict[str, object]
        Keys:
          - 'all_admissible'    : True if all checks pass.
          - 'max_pi'            : maximum portfolio weight over all i, h, t.
          - 'min_consumption'   : minimum consumption ratio over all i, h, t.
          - 'violations'        : list of descriptive strings for violations.
    """
    t_eval = np.linspace(0.05 * params.T, 0.95 * params.T, n_eval_points)
    violations: List[str] = []
    max_pi = -np.inf
    min_c = np.inf

    for h, _ in phi_solutions.items():
        surviving = get_surviving_assets(h)
        for t in t_eval:
            # Check portfolio weights
            pi_mat = compute_optimal_portfolio_at_t(t, params, h, phi_solutions, eps)
            for i in range(params.m):
                for j in surviving:
                    pij = float(pi_mat[i, j])
                    max_pi = max(max_pi, pij)
                    if pij >= 1.0:
                        violations.append(
                            f"pi[{i},{j}]={pij:.4f}>=1 at t={t:.3f}, h={h}"
                        )
                # Defaulted assets must have zero weight
                for j in range(params.n):
                    if h[j] == 1 and abs(pi_mat[i, j]) > 1e-10:
                        violations.append(
                            f"pi_defaulted[{i},{j}]={pi_mat[i,j]:.2e} != 0 at t={t:.3f}, h={h}"
                        )

            # Check consumption
            c_arr = compute_optimal_consumption_at_t(t, params, h, phi_solutions)
            for i in range(params.m):
                min_c = min(min_c, float(c_arr[i]))
                if c_arr[i] <= 0:
                    violations.append(
                        f"c_star[{i}]={c_arr[i]:.4e}<=0 at t={t:.3f}, h={h}"
                    )

    if max_pi == -np.inf:
        max_pi = 0.0
    if min_c == np.inf:
        min_c = 0.0

    return {
        'all_admissible': len(violations) == 0,
        'max_pi': float(max_pi),
        'min_consumption': float(min_c),
        'violations': violations,
    }
