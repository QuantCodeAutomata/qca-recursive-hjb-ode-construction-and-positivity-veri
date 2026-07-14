import pytest
import numpy as np
from config.scenarios import make_small_scenario
from src.solvers import solve_all_states, convert_to_original_time
from src.diagnostics import (
    check_positivity,
    check_boundary_conditions,
    compute_all_hjb_residuals,
    check_control_admissibility,
)


@pytest.fixture
def phi_solutions_fixture():
    params = make_small_scenario()
    raw_solutions = solve_all_states(params)
    phi_solutions = {}
    for h, (t_rev, phibar) in raw_solutions.items():
        t_orig, phi = convert_to_original_time(t_rev, phibar, params.T)
        phi_solutions[h] = (t_orig, phi)
    return params, phi_solutions


def test_positivity_all_states(phi_solutions_fixture):
    """All phi solutions must be strictly positive."""
    params, phi_solutions = phi_solutions_fixture
    result = check_positivity(phi_solutions)
    assert result['min_phi'] > 0, f"min_phi={result['min_phi']} is non-positive"


def test_boundary_conditions(phi_solutions_fixture):
    """phi(T, i, h) = 1 for all i, h."""
    params, phi_solutions = phi_solutions_fixture
    result = check_boundary_conditions(phi_solutions)
    assert result['max_bc_error'] < 1e-4, \
        f"Boundary condition error: {result['max_bc_error']}"


def test_hjb_residuals_small(phi_solutions_fixture):
    """HJB residuals should be small (< 1.0 for small scenario)."""
    params, phi_solutions = phi_solutions_fixture
    result = compute_all_hjb_residuals(params, phi_solutions, n_eval_points=5)
    assert result['max_residual'] < 1.0, \
        f"HJB residual too large: {result['max_residual']}"


def test_control_admissibility(phi_solutions_fixture):
    """Controls must be admissible: pi_j < 1, c > 0."""
    params, phi_solutions = phi_solutions_fixture
    result = check_control_admissibility(params, phi_solutions, n_eval_points=5)
    assert result['all_admissible'], f"Controls inadmissible: {result}"
