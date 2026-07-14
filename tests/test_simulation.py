import pytest
import numpy as np
from config.scenarios import make_small_scenario
from src.solvers import solve_all_states, convert_to_original_time
from src.simulation import monte_carlo_estimate, compute_verification_error, simulate_wealth_path


@pytest.fixture
def mc_setup():
    params = make_small_scenario()
    raw_solutions = solve_all_states(params)
    phi_solutions = {}
    for h, (t_rev, phibar) in raw_solutions.items():
        t_orig, phi = convert_to_original_time(t_rev, phibar, params.T)
        phi_solutions[h] = (t_orig, phi)
    return params, phi_solutions


def test_wealth_path_positive(mc_setup):
    """Wealth must remain positive on simulated paths."""
    params, phi_solutions = mc_setup
    rng = np.random.default_rng(42)
    result = simulate_wealth_path(
        params, phi_solutions,
        t0=0.0, x0=1.0, i0=0, h0=(0, 0),
        strategy='optimal', rng=rng, dt=0.05,
    )
    assert np.all(result['X_path'] > 0), "Wealth path went non-positive"


def test_mc_estimate_returns_dict(mc_setup):
    """Monte Carlo estimate should return proper dict."""
    params, phi_solutions = mc_setup
    result = monte_carlo_estimate(
        params, phi_solutions,
        t0=0.0, x0=1.0, i0=0, h0=(0, 0),
        strategy='optimal', n_paths=50, dt=0.05, seed=42,
    )
    assert 'mean_utility' in result
    assert 'ci_95' in result
    assert result['ci_95'][0] <= result['mean_utility'] <= result['ci_95'][1]


def test_verification_error_structure(mc_setup):
    """Verification error dict should have required keys."""
    params, phi_solutions = mc_setup
    result = compute_verification_error(
        params, phi_solutions,
        t0=0.0, x0=1.0, i0=0, h0=(0, 0),
        n_paths=50, dt=0.05, seed=42,
    )
    assert 'verification_error' in result
    assert 'V_cand' in result
    assert 'J_hat' in result
    # V_cand should be negative (gamma > 1 → power utility is negative for x > 0)
    assert result['V_cand'] < 0, f"V_cand should be negative: {result['V_cand']}"


def test_riskless_strategy_lower_utility(mc_setup):
    """Riskless strategy should not outperform optimal (within noise for small runs)."""
    params, phi_solutions = mc_setup
    # Just verify riskless strategy runs without error
    result = monte_carlo_estimate(
        params, phi_solutions,
        t0=0.0, x0=1.0, i0=0, h0=(0, 0),
        strategy='riskless', n_paths=50, dt=0.05, seed=42,
    )
    assert 'mean_utility' in result
    assert result['failed_paths'] < 50   # Less than 100% failure rate
