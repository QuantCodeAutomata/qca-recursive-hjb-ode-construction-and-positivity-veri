# Recursive HJB/ODE Construction and Positivity Verification for Regime-Switching Credit Portfolio Control

Numerical implementation of the recursive Hamilton-Jacobi-Bellman (HJB) ODE
system for a regime-switching credit portfolio optimization problem with
default contagion.  The project covers two experiments:

1. **Exp 1** – Construct and numerically solve the recursive HJB/ODE system
   indexed by regime and default state; verify positivity, truncation
   inactivity, boundary conditions, and control admissibility.

2. **Exp 2** – Forward-simulate the controlled wealth process via Monte Carlo
   and verify that the candidate value function matches the simulated expected
   utility within statistical error (verification theorem check).

## Background

The value function factorises as

```
V(t, x, i, h) = x^(1−γ) / (1−γ) · φ(t, i, h)
```

where `φ(t, i, h)` satisfies a coupled nonlinear ODE system indexed by the
`2ⁿ` default states `h ∈ {0,1}ⁿ`.  The ODE is solved recursively backward
in default count, starting from the all-default state.

Key features:
- Regime-switching via a finite-state continuous-time Markov chain with
  generator Q.
- Default contagion: intensities `λⱼ(i, h)` depend on the current regime
  and default configuration.
- Power-utility objective with Cobb-Douglas consumption (parameter η).
- Risk-aversion γ > 1.

## Repository Structure

```
config/         Scenario parameter factories (make_base_scenario, …)
data/           Input data directory (unused for synthetic experiments)
exp/
  exp1_hjb.py   Exp 1: HJB/ODE solver + diagnostics
  exp2_mc.py    Exp 2: Monte Carlo verification
src/
  coefficients.py   ModelParams dataclass, derived coefficient builders
  state_enum.py     Default-state enumeration and binary encoding
  solvers.py        Recursive ODE solvers (solve_ivp / Radau)
  portfolio.py      Portfolio minimiser, control precomputation
  diagnostics.py    HJB residuals, positivity, truncation checks
  simulation.py     Wealth-path simulation and Monte Carlo estimators
tests/
  conftest.py       sys.path setup
  test_state_enum.py
  test_solvers.py
  test_portfolio.py
  test_diagnostics.py
  test_simulation.py
results/
  RESULTS.md        Experiment findings summary
  *.csv / *.json    Scalar metrics
  *.png             Figures
```

## Quick Start

### Install dependencies
```bash
pip install numpy scipy pandas matplotlib
```

### Run Experiment 1 (HJB/ODE)
```bash
python exp/exp1_hjb.py
```

### Run Experiment 2 (Monte Carlo)
```bash
python exp/exp2_mc.py
```

### Run the test suite
```bash
python -m pytest tests/ -v
```

## Model Parameters (base scenario)

| Parameter | Value | Description |
|-----------|-------|-------------|
| T         | 1.0   | Horizon |
| n         | 3     | Number of risky assets |
| m         | 2     | Number of regimes |
| γ         | 2.0   | Risk aversion (> 1) |
| η         | 0.5   | Cobb-Douglas consumption weight |
| d         | 2     | Systematic Brownian dimensions |
| d_hat     | 1     | Idiosyncratic Brownian dimensions |

## Results Summary

See `results/RESULTS.md` for full experiment metrics and figures.

Key findings:
- All ODE systems remain strictly positive (φ ≥ 1) across all scenarios.
- Truncation floors are inactive on every computed solution path.
- HJB residuals are below 10⁻³ for all scenarios.
- Optimal controls satisfy πⱼ < 1 for all surviving assets.
- Monte Carlo expected utility converges to V_cand at the expected 1/√N rate.

## Dependencies

- `numpy >= 1.26`
- `scipy >= 1.14`
- `pandas >= 2.2`
- `matplotlib`
- `pytest`

No empirical data sources are required; all inputs are synthetic model
parameters.
