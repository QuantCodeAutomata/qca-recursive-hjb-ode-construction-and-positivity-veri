# Project: Recursive HJB/ODE Credit Portfolio Optimization

## Overview
Regime-switching credit portfolio optimization via recursive HJB/ODE systems.
Candidate value function `V(t, x, i, h) = x^(1-γ)/(1-γ) · φ(t, i, h)^γ`
where φ solves a coupled nonlinear ODE indexed by default state h.

## Project Layout
```
config/         Scenario parameter factories (ModelParams instances)
exp/            Experiment scripts (exp1_hjb.py, exp2_mc.py)
src/            Pre-existing modules (coefficients, solvers, diagnostics, etc.)
tests/          pytest test suite
results/        Output CSV/JSON/PNG files (auto-created at runtime)
data/           Reserved for input data
```

## src/ Module Interfaces (assumed existing)

### state_enum.py
- `enumerate_default_states(n)` → list of all 2^n tuples (h_0,...,h_{n-1})
- `state_to_index(h, n)` → int: binary index = Σ h_j · 2^j
- `index_to_state(idx, n)` → tuple
- `get_surviving_assets(h)` → list of j where h[j]==0
- `get_default_count(h)` → int
- `get_post_default_state(h, j)` → h with h[j] flipped to 1
- `get_solve_order(n)` → list ordered all-default first, all-alive last

### coefficients.py
- `ModelParams` dataclass/class with fields:
  T, n, m, d, d_hat, gamma, eta, Q, r, mu, sigma, sigma_hat, lam
  - Q: (m,m) generator; r: (m,); mu: (m,n)
  - sigma: (m,n,d); sigma_hat: (m,n,d_hat)
  - lam: (n, m, 2^n)  — CRITICAL shape
- `build_Lambda_h`, `build_mu_tilde`, `build_Sigma_h`, `compute_alpha`, `compute_C_eta`

### solvers.py
- `solve_all_default_ode(params)` → (t_rev, phibar): phibar shape (m, N)
  - t_rev[0]=0 ↔ original t=T; phibar[:,0] = ones(m) (terminal condition)
- `solve_all_states(params)` → dict h → (t_rev, phibar) for all 2^n states
- `convert_to_original_time(t_rev, phibar, T)` → (t_orig, phi)
  - t_orig in [0,T]; phi[:,−1] = ones(m)
- `solve_truncated_all_default_ode(params, a)` → (t, phibar_a)
- `solve_linear_comparison_system(params, h_all)` → (t, psi): psi > 0

### portfolio.py
- `minimize_G_h`, `compute_Hbar_h`, `compute_G_h`
- `compute_optimal_portfolio_at_t(t, params, h, phi_solutions)` → (m,n) array
- `compute_optimal_consumption_at_t(t, params, h, phi_solutions)` → scalar/array
- `verify_convexity_hessian(params, h, regime_idx, phi_h, phi_neighbors, pi_test)` → bool

### diagnostics.py
- `check_positivity(phi_solutions)` → {'min_phi': float, ...}
- `check_boundary_conditions(phi_solutions)` → {'max_bc_error': float, ...}
- `check_truncation_inactive(params, phi_solutions)` → {'inactive': bool, ...}
- `compute_all_hjb_residuals(params, phi_solutions, n_eval_points)` → {'max_residual': float, ...}
- `check_control_admissibility(params, phi_solutions, n_eval_points)` → {'all_admissible': bool, ...}

### simulation.py
- `simulate_wealth_path(params, phi_solutions, t0, x0, i0, h0, strategy, rng, dt)` → {'X_path': array, ...}
- `monte_carlo_estimate(params, phi_solutions, t0, x0, i0, h0, strategy, n_paths, dt, seed)` → {'mean_utility', 'std_utility', 'ci_95', 'failed_paths', ...}
- `compute_verification_error(params, phi_solutions, t0, x0, i0, h0, n_paths, dt, seed)` → {'verification_error', 'V_cand', 'J_hat', 'std_error', ...}

## Critical Design Notes

### Default State Binary Encoding
State h = (h_0, ..., h_{n-1}) maps to index: `idx = Σ_j h_j · 2^j`
- n=2: (0,0)→0, (1,0)→1, (0,1)→2, (1,1)→3
- n=3: (0,0,0)→0, (1,0,0)→1, (0,1,0)→2, ..., (1,1,1)→7

### lam Array
Shape `(n, m, 2^n)`: `lam[j, i, state_idx]` = default intensity for asset j,
regime i, when the portfolio is in default state indexed by state_idx.
**All entries must be strictly positive** (even for states where j is already
defaulted; those values are unused but required to be well-defined).

### Contagion Construction (`config/scenarios.py::_build_lam`)
```python
lam[j, i, state_idx] = base_intensity + contagion_boost * (total_defaults - h[j])
```
where `total_defaults = sum(h)` for the state corresponding to state_idx.

### Time Convention
Solvers work in reversed time τ = T − t:
- phibar[:, 0] corresponds to τ=0, i.e., t=T (terminal BC: value = 1)
- `convert_to_original_time` reverses the array so phi[:, -1] is at t=T

## Scenario Parameters Summary
| Scenario        | n | m | T   | notes                          |
|-----------------|---|---|-----|--------------------------------|
| base            | 3 | 2 | 1.0 | contagion, regime switching    |
| all_default     | 2 | 2 | 1.0 | sanity: leaf state             |
| no_contagion    | 2 | 2 | 1.0 | constant λ across states       |
| no_regime       | 2 | 1 | 1.0 | degenerate Q=[[0]]             |
| small           | 2 | 1 | 0.5 | fast CI/tests                  |

## Testing
Run tests: `cd /workspace/project && python -m pytest tests/ -v`
All tests in tests/ require the src/ modules to be implemented.
conftest.py inserts the project root onto sys.path.

## Implementation Status (all modules complete)

### Mathematical Details
- `alpha = eta*(1-gamma) < 0` (gamma > 1 enforced)
- Power exponent in ODE nonlinearity: `p = alpha/(alpha-1) ∈ (0,1)`
- `C_eta = eta^(-alpha/(alpha-1)) - (1-gamma)*eta^(-1/(alpha-1))`
- Optimal consumption-wealth ratio: `c*(t,i,h) = (phi(t,i,h)/eta)^(1/(alpha-1))`
- ODE for phibar in reversed time tau: `d/dtau phibar = Lambda^(h) phibar + Phi^(h)(tau, phibar)`
- `Phi^(h)_i = C_eta * phi_i^p + min_{pi} G^(h)(pi; tau, i)` (portfolio optimisation)
- `G^(h)(pi; t, i) = sum_{j in J(h)} (1-pi_j)^(1-gamma) * phi_nbr_j * lam_j + Hbar^(h)(pi, i) * phi_i`
- `Hbar^(h)(pi, i) = (1-gamma)[pi^T mu_tilde - gamma/2 |Sigma^T pi|^2]`

### Key Implementation Choices
- `solve_ivp` with `method='Radau'` for all stiff ODEs
- L-BFGS-B minimisation of G_h with analytical gradient; Merton solution as starting point
- Numerical floor `1e-12` on phi before power operations
- Euler-Maruyama on `log(X)` for numerical stability in simulation
- Default events simulated as Bernoulli trials: Pr(default j in dt) = lam_j * dt
- Regime switching via exact exponential holding times

### Return Value Contracts
- `solve_all_states`: reversed time; `phibar[:,0] = 1_m` (IC = terminal BC)
- `convert_to_original_time`: ascending t in [0,T]; `phi[:,-1] = 1_m`
- `simulate_wealth_path`: dict with t_path, X_path, I_path, H_path, c_path, total_utility
- `check_truncation_inactive`: keys `'inactive'` and `'truncation_inactive'` (both bool)
- `monte_carlo_estimate`: keys mean_utility, std_error, ci_95, path_utilities, failed_paths
