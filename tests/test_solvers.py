import pytest
import numpy as np
from config.scenarios import make_small_scenario, make_no_regime_scenario
from src.solvers import (
    solve_all_default_ode,
    solve_all_states,
    convert_to_original_time,
    solve_linear_comparison_system,
    solve_truncated_all_default_ode,
)
from src.state_enum import enumerate_default_states


def test_all_default_ode_positivity():
    """phibar from all-default ODE must be strictly positive."""
    params = make_small_scenario()
    t_rev, phibar = solve_all_default_ode(params)
    assert np.all(phibar > 0), f"Found non-positive values: min={phibar.min()}"


def test_all_default_ode_boundary():
    """phibar(0) = 1_m (initial condition at reversed time 0 = original time T)."""
    params = make_small_scenario()
    t_rev, phibar = solve_all_default_ode(params)
    np.testing.assert_allclose(phibar[:, 0], np.ones(params.m), atol=1e-6)


def test_convert_to_original_time():
    """phi(T, i, h) should equal phibar(0, i, h) = 1."""
    params = make_small_scenario()
    t_rev, phibar = solve_all_default_ode(params)
    t_orig, phi = convert_to_original_time(t_rev, phibar, params.T)
    # phi at t=T (last point in original time) should be 1
    np.testing.assert_allclose(phi[:, -1], np.ones(params.m), atol=1e-5)


def test_solve_all_states_completeness():
    """solve_all_states should return solutions for all 2^n states."""
    params = make_small_scenario()
    solutions = solve_all_states(params)
    n_states = 2 ** params.n
    assert len(solutions) == n_states


def test_solve_all_states_positivity():
    """All phi solutions must be strictly positive."""
    params = make_small_scenario()
    solutions = solve_all_states(params)
    for h, (t_rev, phibar) in solutions.items():
        assert np.all(phibar > 0), \
            f"Non-positive phi for state {h}: min={phibar.min()}"


def test_linear_comparison_positivity():
    """Linear comparison system psi must remain positive."""
    params = make_small_scenario()
    h_all = tuple([1] * params.n)
    t, psi = solve_linear_comparison_system(params, h_all)
    assert np.all(psi > 0)


def test_truncated_ode_inactive_truncation():
    """Verify truncation is inactive: phibar_a >= a*1_m for suitable a."""
    params = make_small_scenario()
    h_all = tuple([1] * params.n)
    t_lin, psi = solve_linear_comparison_system(params, h_all)
    eps_n = np.min(psi)
    a = min(eps_n / 2, 0.5)
    if a <= 0:
        a = 1e-4
    t, phibar_a = solve_truncated_all_default_ode(params, a)
    assert np.all(phibar_a >= a * 0.9), \
        f"Truncation active: min={phibar_a.min()}, a={a}"
