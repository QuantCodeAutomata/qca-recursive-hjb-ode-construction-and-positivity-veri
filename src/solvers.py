import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from typing import Dict, Tuple, Callable, Optional

from .coefficients import (
    ModelParams,
    build_Lambda_h,
    build_lambda_matrix,
    compute_alpha,
    compute_C_eta,
)
from .state_enum import (
    enumerate_default_states,
    get_surviving_assets,
    get_post_default_state,
    get_solve_order,
    state_to_index,
)
from .portfolio import minimize_G_h

# ODE integration uses scipy.integrate.solve_ivp with the Radau method (stiff solver).

_FLOOR = 1e-12  # floor for power operations to ensure numerical safety


def phi_nonlin_all_default(y: np.ndarray, params: ModelParams) -> np.ndarray:
    """Compute Phi^(n)(y) for the all-default state.

    Phi_i^(n)(y) = C_eta * max(y_i, _FLOOR)^(alpha / (alpha - 1))

    With alpha = eta*(1-gamma) < 0 the exponent p = alpha/(alpha-1) is in (0,1),
    so the map y -> y^p is concave and well-defined for y > 0.

    Parameters
    ----------
    y : np.ndarray
        Current solution vector, shape (m,).
    params : ModelParams
        Model parameters.

    Returns
    -------
    np.ndarray
        Nonlinear term, shape (m,).
    """
    alpha = compute_alpha(params)
    p = alpha / (alpha - 1.0)          # in (0, 1)
    C = compute_C_eta(params)
    y_safe = np.maximum(y, _FLOOR)
    return C * (y_safe ** p)


def solve_all_default_ode(
    params: ModelParams,
    n_time_points: int = 500,
    method: str = 'Radau',
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve the all-default reversed-time ODE system.

    The all-default state h = (1,...,1) has no surviving assets, so the ODE
    reduces to:

        d/dtau phibar^(n)(tau) = Lambda^(n) phibar^(n)(tau) + Phi^(n)(phibar^(n)(tau))

    where Lambda^(n) = diag((1-gamma)*r(i)) + Q and tau in [0, T] is reversed time.
    Initial condition: phibar^(n)(0) = 1_m (from phi(T) = 1).

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    n_time_points : int
        Number of output grid points in [0, T].
    method : str
        scipy.integrate.solve_ivp method (default 'Radau' for stiff systems).
    rtol, atol : float
        Relative and absolute tolerances.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (t_grid, phibar) where t_grid has shape (n_time_points,) and
        phibar has shape (m, n_time_points).  t_grid is in [0, T].
    """
    h_all = tuple([1] * params.n)
    Lambda = build_Lambda_h(params, h_all)   # (m, m)

    def rhs(tau: float, y: np.ndarray) -> np.ndarray:
        return Lambda @ y + phi_nonlin_all_default(y, params)

    y0 = np.ones(params.m)
    t_eval = np.linspace(0.0, params.T, n_time_points)
    sol = solve_ivp(
        rhs,
        (0.0, params.T),
        y0,
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )
    if not sol.success:
        raise RuntimeError(f"all-default ODE solver failed: {sol.message}")

    return sol.t, sol.y  # sol.y has shape (m, n_time_points)


def solve_truncated_all_default_ode(
    params: ModelParams,
    a: float,
    n_time_points: int = 500,
    method: str = 'Radau',
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve the truncated all-default ODE with floor a.

    Uses the truncated nonlinearity:
        Phi_a^(n)(y) = Phi^(n)(max(y, a * 1_m))

    This is used to verify that the truncation floor is inactive (i.e.,
    the true solution stays above a).

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    a : float
        Truncation floor level.
    n_time_points : int
        Number of output grid points.
    method : str
        ODE solver method.
    rtol, atol : float
        Tolerances.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (t_grid, phibar_a).
    """
    h_all = tuple([1] * params.n)
    Lambda = build_Lambda_h(params, h_all)
    alpha = compute_alpha(params)
    p = alpha / (alpha - 1.0)
    C = compute_C_eta(params)

    def rhs(tau: float, y: np.ndarray) -> np.ndarray:
        y_floored = np.maximum(y, a)
        nonlin = C * (np.maximum(y_floored, _FLOOR) ** p)
        return Lambda @ y + nonlin

    y0 = np.ones(params.m)
    t_eval = np.linspace(0.0, params.T, n_time_points)
    sol = solve_ivp(
        rhs,
        (0.0, params.T),
        y0,
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"truncated all-default ODE solver failed: {sol.message}")

    return sol.t, sol.y


def solve_linear_comparison_system(
    params: ModelParams,
    h_tuple: Tuple,
    n_time_points: int = 500,
    method: str = 'Radau',
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve the linear comparison system for state h.

    d/dtau psi(tau) = Lambda^(h) psi(tau),  psi(0) = 1_m.

    This linear ODE gives a lower bound on phibar^(h) (since phibar satisfies the
    same equation with an additional non-negative term Phi^(h) >= 0).

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    h_tuple : Tuple[int, ...]
        Default state for which to build Lambda^(h).
    n_time_points : int
        Number of output time points.
    method : str
        ODE solver method.
    rtol, atol : float
        Tolerances.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (t_grid, psi) where psi has shape (m, n_time_points).
    """
    Lambda = build_Lambda_h(params, h_tuple)

    def rhs(tau: float, y: np.ndarray) -> np.ndarray:
        return Lambda @ y

    y0 = np.ones(params.m)
    t_eval = np.linspace(0.0, params.T, n_time_points)
    sol = solve_ivp(
        rhs,
        (0.0, params.T),
        y0,
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"linear comparison ODE failed for h={h_tuple}: {sol.message}")

    return sol.t, sol.y


def _build_neighbor_interpolators(
    params: ModelParams,
    h: Tuple,
    neighbor_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
) -> Dict[int, Callable[[float], np.ndarray]]:
    """Build per-regime scalar interpolators for each neighbor state.

    Returns a dict mapping asset index j -> list of m interp1d callables,
    one per regime.  The interpolators operate in reversed time (tau).
    """
    surviving = get_surviving_assets(h)
    interps: Dict[int, list] = {}
    for j in surviving:
        h_tilde_j = get_post_default_state(h, j)
        t_nbr, phibar_nbr = neighbor_solutions[h_tilde_j]
        # t_nbr is reversed time, already ascending [0, T]
        per_regime = []
        for reg in range(params.m):
            f = interp1d(
                t_nbr, phibar_nbr[reg],
                kind='linear',
                bounds_error=False,
                fill_value=(phibar_nbr[reg, 0], phibar_nbr[reg, -1]),
            )
            per_regime.append(f)
        interps[j] = per_regime
    return interps


def solve_general_default_state_ode(
    params: ModelParams,
    h: Tuple,
    neighbor_solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]],
    n_time_points: int = 500,
    method: str = 'Radau',
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve the general default-state reversed-time ODE for state h.

    For a state h with surviving assets J(h) != empty the ODE is:

        d/dtau phibar^(h)(tau) = Lambda^(h) phibar^(h)(tau)
                                 + Phi^(h)(tau, phibar^(h)(tau))

    where the nonlinear term couples to neighbor solutions:

        Phi^(h)_i(tau, y) = C_eta * y_i^(alpha/(alpha-1))
                            + min_{pi} G^(h)(pi; tau, i)

    and G^(h) uses interpolated neighbor phi values and y_i = phibar^(h)_i(tau).
    Initial condition: phibar^(h)(0) = 1_m.

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    h : Tuple[int, ...]
        Current default state.
    neighbor_solutions : Dict[Tuple, Tuple[np.ndarray, np.ndarray]]
        Maps h_tilde^j -> (t_rev, phibar) for each j in J(h).
        t_rev is reversed time in [0, T].
    n_time_points : int
        Number of output grid points.
    method : str
        ODE solver method.
    rtol, atol : float
        Tolerances.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (t_grid, phibar^(h)) where phibar has shape (m, n_time_points).
    """
    surviving = get_surviving_assets(h)

    # Degenerate case: no surviving assets -- identical to all-default path
    if not surviving:
        return solve_all_default_ode(params, n_time_points, method, rtol, atol)

    Lambda = build_Lambda_h(params, h)   # (m, m)
    alpha = compute_alpha(params)
    p = alpha / (alpha - 1.0)
    C = compute_C_eta(params)

    # Pre-build per-regime interpolators for every neighbor state
    nbr_interps = _build_neighbor_interpolators(params, h, neighbor_solutions)

    def rhs(tau: float, y: np.ndarray) -> np.ndarray:
        linear_part = Lambda @ y

        # Consumption nonlinearity
        y_safe = np.maximum(y, _FLOOR)
        consumption = C * (y_safe ** p)  # shape (m,)

        # Portfolio optimization term per regime
        portfolio_term = np.zeros(params.m)
        for i in range(params.m):
            phi_h_i = max(float(y[i]), _FLOOR)
            phi_nbrs_i: Dict[int, float] = {}
            for j in surviving:
                phi_nbrs_i[j] = max(float(nbr_interps[j][i](tau)), _FLOOR)
            _, g_min = minimize_G_h(params, h, i, phi_h_i, phi_nbrs_i)
            portfolio_term[i] = g_min

        return linear_part + consumption + portfolio_term

    y0 = np.ones(params.m)
    t_eval = np.linspace(0.0, params.T, n_time_points)
    sol = solve_ivp(
        rhs,
        (0.0, params.T),
        y0,
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )
    if not sol.success:
        raise RuntimeError(
            f"general ODE solver failed for h={h}: {sol.message}"
        )

    return sol.t, sol.y


def solve_all_states(
    params: ModelParams,
    n_time_points: int = 500,
    method: str = 'Radau',
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> Dict[Tuple, Tuple[np.ndarray, np.ndarray]]:
    """Solve the full recursive ODE system for all 2^n default states.

    States are solved in backward order (most defaults first).  The all-default
    state is a standalone ODE; every other state depends on its neighbors which
    have one additional default (already solved).

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    n_time_points : int
        Number of reversed-time output grid points in [0, T].
    method : str
        ODE solver method.
    rtol, atol : float
        Tolerances.

    Returns
    -------
    Dict[Tuple, Tuple[np.ndarray, np.ndarray]]
        Maps each default state h -> (t_rev, phibar) where t_rev in [0, T]
        is reversed time and phibar has shape (m, n_time_points).
    """
    solve_order = get_solve_order(params.n)  # from k=n down to k=0
    solutions: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}

    for h in solve_order:
        surviving = get_surviving_assets(h)
        if not surviving:
            # All-default leaf state
            t_rev, phibar = solve_all_default_ode(params, n_time_points, method, rtol, atol)
        else:
            # Gather already-solved neighbor states
            neighbor_sols: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}
            for j in surviving:
                h_tilde_j = get_post_default_state(h, j)
                neighbor_sols[h_tilde_j] = solutions[h_tilde_j]
            t_rev, phibar = solve_general_default_state_ode(
                params, h, neighbor_sols, n_time_points, method, rtol, atol
            )
        solutions[h] = (t_rev, phibar)

    return solutions


def convert_to_original_time(
    t_rev: np.ndarray,
    phibar: np.ndarray,
    T: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert reversed-time solution to original (forward) time.

    Given phibar(tau) where tau = T - t, return phi(t) = phibar(T - t).
    The output grid t_orig = T - t_rev is reversed to be ascending.

    Parameters
    ----------
    t_rev : np.ndarray
        Reversed-time grid, shape (n_pts,), values in [0, T].
    phibar : np.ndarray
        Solution in reversed time, shape (m, n_pts).
    T : float
        Time horizon.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (t_orig, phi) where t_orig is ascending from 0 to T and
        phi has shape (m, n_pts).
    """
    t_orig = T - t_rev          # maps [0,T] -> [T,0]
    # Reverse so that t_orig is ascending [0, T]
    idx = np.argsort(t_orig)
    return t_orig[idx], phibar[:, idx]
