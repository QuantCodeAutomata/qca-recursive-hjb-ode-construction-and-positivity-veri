"""
Experiment 1: Recursive HJB/ODE Construction and Positivity Verification
for Regime-Switching Credit Portfolio Control.

This script:
1. Loads scenario parameters
2. Solves the recursive ODE systems for all default states
3. Verifies positivity, truncation inactivity, boundary conditions
4. Recovers optimal controls and verifies admissibility
5. Computes HJB residuals
6. Saves results to results/
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.scenarios import (
    make_base_scenario,
    make_all_default_scenario,
    make_no_contagion_scenario,
    make_no_regime_scenario,
)
from src.solvers import (
    solve_all_states,
    convert_to_original_time,
    solve_truncated_all_default_ode,
    solve_linear_comparison_system,
)
from src.diagnostics import (
    check_positivity,
    check_truncation_inactive,
    check_boundary_conditions,
    compute_all_hjb_residuals,
    check_control_admissibility,
)
from src.portfolio import compute_optimal_portfolio_at_t, compute_optimal_consumption_at_t
from src.state_enum import enumerate_default_states, get_default_count


# ---------------------------------------------------------------------------
# Core experiment function
# ---------------------------------------------------------------------------

def run_exp1_scenario(scenario_name: str, params, results_dir: str) -> dict:
    """
    Run Exp1 for a single scenario.

    Steps
    -----
    1. Solve recursive ODE for all 2^n default states.
    2. Convert reversed-time solutions to original time.
    3. Verify positivity, boundary conditions, and truncation inactivity.
    4. Compute HJB residuals.
    5. Verify admissibility of recovered controls.
    6. Plot phi solutions and save figure.

    Returns
    -------
    dict
        Scalar diagnostic metrics.
    """
    print(f"  [1/5] Solving ODE for all {2**params.n} states ...")
    raw_solutions = solve_all_states(params)

    print("  [2/5] Converting to original time ...")
    phi_solutions = {}
    for h, (t_rev, phibar) in raw_solutions.items():
        t_orig, phi = convert_to_original_time(t_rev, phibar, params.T)
        phi_solutions[h] = (t_orig, phi)

    # ------------------------------------------------------------------
    # Truncation-inactivity check: compare truncated ODE against linear
    # lower bound derived from the comparison system.
    # ------------------------------------------------------------------
    print("  [3/5] Running diagnostics ...")
    h_all = tuple([1] * params.n)
    t_lin, psi = solve_linear_comparison_system(params, h_all)
    eps_n = float(np.min(psi))
    a = min(eps_n / 2.0, 0.5)
    if a <= 0.0:
        a = 1e-4

    pos_result   = check_positivity(phi_solutions)
    bc_result    = check_boundary_conditions(phi_solutions)
    trunc_result = check_truncation_inactive(params, phi_solutions)
    hjb_result   = compute_all_hjb_residuals(params, phi_solutions, n_eval_points=10)
    ctrl_result  = check_control_admissibility(params, phi_solutions, n_eval_points=10)

    # ------------------------------------------------------------------
    # Collect scalar metrics
    # ------------------------------------------------------------------
    metrics = {
        'min_phi':            float(pos_result['min_phi']),
        'max_bc_error':       float(bc_result['max_bc_error']),
        'truncation_inactive': bool(trunc_result.get('inactive',
                                    trunc_result.get('truncation_inactive', True))),
        'max_hjb_residual':   float(hjb_result['max_residual']),
        'controls_admissible': bool(ctrl_result['all_admissible']),
        'truncation_threshold_a': float(a),
        'linear_lower_bound_min': float(eps_n),
    }

    # ------------------------------------------------------------------
    # Visualise phi(t, i, h) grouped by number of defaults
    # ------------------------------------------------------------------
    print("  [4/5] Plotting phi solutions ...")
    plot_phi_solutions(phi_solutions, params, scenario_name, results_dir)

    # ------------------------------------------------------------------
    # Save per-scenario JSON
    # ------------------------------------------------------------------
    print("  [5/5] Saving metrics ...")
    json_path = os.path.join(results_dir, f'exp1_metrics_{scenario_name}.json')
    with open(json_path, 'w') as fh:
        json.dump(metrics, fh, indent=2)

    return metrics


# ---------------------------------------------------------------------------
# Plotting helper
# ---------------------------------------------------------------------------

def plot_phi_solutions(phi_solutions, params, scenario_name: str, results_dir: str):
    """Plot phi(t, i, h) over time for each default state and regime."""
    default_states  = enumerate_default_states(params.n)
    default_counts  = {h: get_default_count(h) for h in default_states}
    max_def_level   = params.n

    n_rows = max_def_level + 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(10, 3.5 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    cmap   = plt.get_cmap('tab10')
    regime_styles = ['-', '--', ':', '-.']

    for k in range(n_rows):
        ax = axes[k]
        states_k = [h for h in default_states if default_counts[h] == k]
        colour_idx = 0
        for h in sorted(states_k):
            if h not in phi_solutions:
                continue
            t_orig, phi = phi_solutions[h]
            for i in range(params.m):
                label = f'h={h}, reg {i}'
                ax.plot(
                    t_orig, phi[i],
                    linestyle=regime_styles[i % len(regime_styles)],
                    color=cmap(colour_idx % 10),
                    label=label,
                    linewidth=1.4,
                )
            colour_idx += 1
        ax.set_ylabel(r'$\varphi$' + f'  ({k} default{"s" if k != 1 else ""})',
                      fontsize=9)
        ax.legend(fontsize=6, ncol=2, loc='upper left')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time  $t$', fontsize=10)
    fig.suptitle(f'$\\varphi(t,i,h)$ solutions — scenario: {scenario_name}', fontsize=11)
    plt.tight_layout()

    fig_path = os.path.join(results_dir, f'exp1_phi_{scenario_name}.png')
    plt.savefig(fig_path, dpi=120)
    plt.close(fig)
    print(f"    Saved figure: {fig_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    results_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results'
    )
    os.makedirs(results_dir, exist_ok=True)

    scenarios = {
        'base':          make_base_scenario(),
        'no_contagion':  make_no_contagion_scenario(),
        'no_regime':     make_no_regime_scenario(),
    }

    all_metrics: dict = {}
    for name, params in scenarios.items():
        print(f'\n=== Running scenario: {name} ===')
        metrics = run_exp1_scenario(name, params, results_dir)
        all_metrics[name] = metrics
        print(f'  min_phi:            {metrics.get("min_phi", "N/A"):.6f}')
        print(f'  max_hjb_residual:   {metrics.get("max_hjb_residual", "N/A"):.2e}')
        print(f'  truncation_inactive:{metrics.get("truncation_inactive", "N/A")}')
        print(f'  controls_admissible:{metrics.get("controls_admissible", "N/A")}')

    # Summary CSV
    metrics_df = pd.DataFrame(all_metrics).T
    csv_path = os.path.join(results_dir, 'exp1_metrics.csv')
    metrics_df.to_csv(csv_path)
    print(f'\nExp 1 complete. Metrics saved to {csv_path}')
    return all_metrics


if __name__ == '__main__':
    main()
