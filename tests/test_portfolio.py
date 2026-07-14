import pytest
import numpy as np
from scipy.interpolate import interp1d

from config.scenarios import make_small_scenario
from src.portfolio import (
    compute_Hbar_h,
    compute_G_h,
    minimize_G_h,
    compute_optimal_portfolio_at_t,
    compute_optimal_consumption_at_t,
    verify_convexity_hessian,
)
from src.solvers import solve_all_states, convert_to_original_time
from src.state_enum import get_surviving_assets, get_post_default_state


@pytest.fixture
def solved_scenario():
    params = make_small_scenario()
    raw_solutions = solve_all_states(params)
    phi_solutions = {}
    for h, (t_rev, phibar) in raw_solutions.items():
        t_orig, phi = convert_to_original_time(t_rev, phibar, params.T)
        phi_solutions[h] = (t_orig, phi)
    return params, phi_solutions


def test_optimal_consumption_positive(solved_scenario):
    """Optimal consumption c^* must be strictly positive."""
    params, phi_solutions = solved_scenario
    h = (0, 0)   # all alive
    c_star = compute_optimal_consumption_at_t(params.T / 2, params, h, phi_solutions)
    assert np.all(c_star > 0)


def test_optimal_portfolio_admissible(solved_scenario):
    """pi^* < 1 for surviving assets, = 0 for defaulted."""
    params, phi_solutions = solved_scenario
    h = (0, 0)   # all alive
    pi_star = compute_optimal_portfolio_at_t(params.T / 2, params, h, phi_solutions)
    # shape (m, n)
    surviving = get_surviving_assets(h)
    for i in range(params.m):
        for j in surviving:
            assert pi_star[i, j] < 1.0, \
                f"pi_star[{i},{j}]={pi_star[i,j]} >= 1"


def test_defaulted_asset_zero_weight(solved_scenario):
    """Defaulted assets must have zero portfolio weight."""
    params, phi_solutions = solved_scenario
    h = (1, 0)   # asset 0 defaulted
    pi_star = compute_optimal_portfolio_at_t(params.T / 2, params, h, phi_solutions)
    for i in range(params.m):
        assert abs(pi_star[i, 0]) < 1e-10, \
            f"Defaulted asset weight nonzero: {pi_star[i, 0]}"


def test_convexity_hessian(solved_scenario):
    """Hessian of G_h should be PD at optimal pi for surviving assets."""
    params, phi_solutions = solved_scenario
    h = (0, 0)
    t_mid = params.T / 2
    surviving = get_surviving_assets(h)
    if len(surviving) == 0:
        pytest.skip("No surviving assets")

    phi_neighbors = {}
    for j in surviving:
        h_j = get_post_default_state(h, j)
        t_orig, phi = phi_solutions[h_j]
        phi_neighbors[j] = float(interp1d(t_orig, phi[0])(t_mid))

    t_orig_h, phi_h_arr = phi_solutions[h]
    phi_h = float(interp1d(t_orig_h, phi_h_arr[0])(t_mid))

    pi_test = np.zeros(len(surviving))
    is_convex = verify_convexity_hessian(params, h, 0, phi_h, phi_neighbors, pi_test)
    assert is_convex, "Objective is not strictly convex at test point"
