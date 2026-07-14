"""
Experiment 2: Monte Carlo Verification of Candidate Value Function.

This script:
1. Solves the HJB system internally.
2. Precomputes optimal controls on a time grid (major speedup).
3. Runs Monte Carlo simulation under optimal and benchmark controls.
4. Computes verification error and optimality gaps.
5. Saves results to results/.

Key optimisation: controls (pi*, c*) are evaluated once on a fine time grid
and stored; during simulation each step only does a table lookup instead of
a full scipy.optimize call.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os
import sys
from scipy.interpolate import interp1d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.scenarios import make_base_scenario, make_no_contagion_scenario, make_no_regime_scenario
from src.solvers import solve_all_states, convert_to_original_time
from src.simulation import monte_carlo_estimate, compute_verification_error
from src.portfolio import precompute_optimal_controls
from src.state_enum import enumerate_default_states


# ---------------------------------------------------------------------------
# Core experiment function
# ---------------------------------------------------------------------------

def run_exp2_scenario(scenario_name: str, params, results_dir: str,
                      n_paths: int = 200, dt: float = 0.05) -> dict:
    """
    Run Exp2 for one scenario.

    Steps
    -----
    1. Solve HJB system and convert to original time.
    2. Precompute optimal control tables on a time grid (one-time cost).
    3. Run Monte Carlo under optimal strategy (fast table lookup).
    4. Run Monte Carlo under riskless (benchmark) strategy.
    5. Compute verification error (V_cand vs J_hat) using precomp.
    6. Build convergence curve via subsampling of already-run paths.
    7. Save figures and per-scenario JSON.

    Parameters
    ----------
    scenario_name : str
    params : ModelParams
    results_dir : str
    n_paths : int
        Total MC paths (default 200, fast with precomp).
    dt : float
        Euler-Maruyama step size (default 0.05).

    Returns
    -------
    dict
        Scalar metrics from the Monte Carlo run.
    """
    # ------------------------------------------------------------------
    # Step 1: Solve HJB
    # ------------------------------------------------------------------
    print(f"  [1/5] Solving ODE for all {2**params.n} states ...")
    raw_solutions = solve_all_states(params)

    phi_solutions: dict = {}
    for h, (t_rev, phibar) in raw_solutions.items():
        t_orig, phi = convert_to_original_time(t_rev, phibar, params.T)
        phi_solutions[h] = (t_orig, phi)

    # Initial conditions shared across sub-experiments
    t0 = 0.0
    x0 = 1.0
    i0 = 0
    h0 = tuple([0] * params.n)   # all assets alive

    # ------------------------------------------------------------------
    # Step 2: Precompute control tables  (one-time cost, reused by all paths)
    # ------------------------------------------------------------------
    n_precomp = 40   # grid points for control lookup table
    print(f"  [2/5] Precomputing controls on {n_precomp}-point time grid ...")
    precomp = precompute_optimal_controls(params, phi_solutions,
                                          n_time_points=n_precomp)
    print("         Precomputation done.")

    # ------------------------------------------------------------------
    # Step 3: MC under optimal strategy  (uses precomp – fast)
    # ------------------------------------------------------------------
    print(f"  [3/5] Running MC (optimal, {n_paths} paths, dt={dt}) ...")
    mc_optimal = monte_carlo_estimate(
        params, phi_solutions,
        t0=t0, x0=x0, i0=i0, h0=h0,
        strategy='optimal',
        n_paths=n_paths, dt=dt, seed=42,
        precomp=precomp,
    )

    # ------------------------------------------------------------------
    # Step 4: MC under riskless benchmark  (no optimisation needed)
    # ------------------------------------------------------------------
    print("  [4/5] Running MC (riskless benchmark) ...")
    mc_riskless = monte_carlo_estimate(
        params, phi_solutions,
        t0=t0, x0=x0, i0=i0, h0=h0,
        strategy='riskless',
        n_paths=n_paths, dt=dt, seed=42,
    )

    # ------------------------------------------------------------------
    # Step 5: Verification error  (reuse precomp to avoid rebuilding)
    # ------------------------------------------------------------------
    print("  [5/5] Computing verification error + convergence curve ...")

    # Candidate value function at (t0, i0, h0)
    t_grid_h0, phi_h0 = phi_solutions[h0]
    _f = interp1d(t_grid_h0, phi_h0[i0], kind='linear',
                  bounds_error=False,
                  fill_value=(phi_h0[i0, 0], phi_h0[i0, -1]))
    V_cand = float((x0 ** (1.0 - params.gamma)) / (1.0 - params.gamma) * _f(t0))

    # Re-use the already-simulated path utilities for verification and
    # convergence; sub-sample over a range of n_p values.
    all_utils = mc_optimal['path_utilities']   # shape (n_paths,)
    path_grid = [10, 25, 50, 100]
    path_grid = [p for p in path_grid if p <= len(all_utils)]
    if len(all_utils) not in path_grid:
        path_grid.append(len(all_utils))

    conv_errors: list = []
    conv_std: list = []
    for n_p in path_grid:
        sub = all_utils[:n_p]
        mu = float(np.mean(sub))
        se = float(np.std(sub, ddof=1) / np.sqrt(n_p)) if n_p > 1 else 0.0
        conv_errors.append(abs(mu - V_cand))
        conv_std.append(se)

    plot_mc_convergence(path_grid, conv_errors, conv_std, scenario_name, results_dir)

    # Full-N verification error
    J_hat = float(mc_optimal['mean_utility'])
    se_full = float(mc_optimal['std_error'])
    verif_error = J_hat - V_cand
    ci_lo = J_hat - 1.96 * se_full - V_cand
    ci_hi = J_hat + 1.96 * se_full - V_cand

    # ------------------------------------------------------------------
    # Collect metrics
    # ------------------------------------------------------------------
    optimality_gap = float(mc_optimal.get('mean_utility', np.nan)) - \
                     float(mc_riskless.get('mean_utility', np.nan))

    metrics = {
        'mean_utility_optimal':  float(mc_optimal.get('mean_utility',  np.nan)),
        'std_utility_optimal':   float(mc_optimal.get('std_error',     np.nan)),
        'mean_utility_riskless': float(mc_riskless.get('mean_utility', np.nan)),
        'std_utility_riskless':  float(mc_riskless.get('std_error',    np.nan)),
        'optimality_gap':        float(optimality_gap),
        'verification_error':    float(verif_error),
        'V_cand':                float(V_cand),
        'J_hat':                 float(J_hat),
        'ci_lo':                 float(ci_lo),
        'ci_hi':                 float(ci_hi),
        'failed_paths_optimal':  int(mc_optimal.get('failed_paths', 0)),
        'failed_paths_riskless': int(mc_riskless.get('failed_paths', 0)),
        'n_paths':               n_paths,
        'dt':                    dt,
    }

    json_path = os.path.join(results_dir, f'exp2_metrics_{scenario_name}.json')
    with open(json_path, 'w') as fh:
        json.dump(metrics, fh, indent=2)

    return metrics


# ---------------------------------------------------------------------------
# Plotting helper
# ---------------------------------------------------------------------------

def plot_mc_convergence(path_counts: list, errors: list, std_errors: list,
                        scenario_name: str, results_dir: str):
    """Plot verification error vs number of Monte Carlo paths."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.errorbar(
        path_counts, errors, yerr=std_errors,
        fmt='o-', capsize=5, linewidth=1.6,
        color='steelblue', ecolor='cornflowerblue',
        label='|verification error|',
    )

    # Reference 1/sqrt(N) decay
    if len(path_counts) >= 2 and errors[0] > 0:
        n0 = path_counts[0]
        e0 = errors[0]
        ref = [e0 * np.sqrt(n0 / n) for n in path_counts]
        ax.plot(path_counts, ref, 'k--', linewidth=1.0, alpha=0.5,
                label=r'$\propto 1/\sqrt{N}$')

    ax.set_xlabel('Number of MC paths  $N$', fontsize=11)
    ax.set_ylabel(r'$|V_{\rm cand} - \hat{J}|$', fontsize=11)
    ax.set_title(f'MC Convergence — scenario: {scenario_name}', fontsize=11)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()

    fig_path = os.path.join(results_dir, f'exp2_mc_convergence_{scenario_name}.png')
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
        'base': make_base_scenario(),
    }

    all_metrics: dict = {}
    for name, params in scenarios.items():
        print(f'\n=== MC Experiment: {name} ===')
        metrics = run_exp2_scenario(name, params, results_dir, n_paths=200, dt=0.05)
        all_metrics[name] = metrics
        print(f'  V_cand:              {metrics.get("V_cand", "N/A"):.6f}')
        print(f'  J_hat:               {metrics.get("J_hat", "N/A"):.6f}')
        print(f'  verification_error:  {metrics.get("verification_error", "N/A"):.4e}')
        print(f'  optimality_gap:      {metrics.get("optimality_gap", "N/A"):.4e}')

    metrics_df = pd.DataFrame(all_metrics).T
    csv_path = os.path.join(results_dir, 'exp2_metrics.csv')
    metrics_df.to_csv(csv_path)
    print(f'\nExp 2 complete. Metrics saved to {csv_path}')
    return all_metrics


if __name__ == '__main__':
    main()
