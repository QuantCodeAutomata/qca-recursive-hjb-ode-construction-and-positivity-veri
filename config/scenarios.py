import numpy as np
from typing import Dict
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.coefficients import ModelParams


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _state_idx_to_tuple(state_idx: int, n: int):
    """Convert binary integer index to default-state tuple using h_j = (idx >> j) & 1."""
    return tuple((state_idx >> j) & 1 for j in range(n))


def _build_lam(n: int, m: int,
               base_intensity: float = 0.1,
               contagion_boost: float = 0.05) -> np.ndarray:
    """
    Build default-intensity array with contagion.

    Returns lam of shape (n, m, 2^n) where
        lam[j, i, state_idx] = base_intensity + contagion_boost * (number of defaults
                                                                    among assets k != j
                                                                    in state state_idx)
    All entries are strictly positive, including those where asset j is already
    defaulted (the values are unused in practice but must be well-defined).
    """
    n_states = 2 ** n
    lam = np.zeros((n, m, n_states))
    for state_idx in range(n_states):
        h = _state_idx_to_tuple(state_idx, n)
        total_defaults = sum(h)
        for j in range(n):
            other_defaults = total_defaults - h[j]
            intensity = base_intensity + contagion_boost * other_defaults
            for i in range(m):
                lam[j, i, state_idx] = intensity
    return lam


def _build_lam_no_contagion(n: int, m: int,
                             base_intensities: np.ndarray) -> np.ndarray:
    """
    Build default-intensity array with NO contagion.

    base_intensities has shape (n, m); the intensity for asset j in regime i is
    the same across all default states.
    """
    n_states = 2 ** n
    lam = np.zeros((n, m, n_states))
    for j in range(n):
        for i in range(m):
            lam[j, i, :] = base_intensities[j, i]
    return lam


# ---------------------------------------------------------------------------
# Public scenario factories
# ---------------------------------------------------------------------------

def make_base_scenario() -> ModelParams:
    """
    Base full-featured scenario with n=3 assets, m=2 regimes.
    gamma=2.0, eta=0.5, T=1.0.
    Includes regime switching and contagion.
    """
    n, m, d, d_hat = 3, 2, 3, 2
    T, gamma, eta = 1.0, 2.0, 0.5

    Q = np.array([[-0.5,  0.5],
                  [ 0.3, -0.3]])

    r = np.array([0.03, 0.05])

    mu = np.array([[0.08, 0.10, 0.12],
                   [0.07, 0.09, 0.11]])  # shape (m, n)

    # sigma: shape (m, n, d) – diagonally dominant volatility matrices
    sigma = np.zeros((m, n, d))
    sigma[0, 0, :] = [0.20, 0.02, 0.02]
    sigma[0, 1, :] = [0.02, 0.18, 0.02]
    sigma[0, 2, :] = [0.02, 0.02, 0.22]
    sigma[1, 0, :] = [0.22, 0.02, 0.02]
    sigma[1, 1, :] = [0.02, 0.20, 0.02]
    sigma[1, 2, :] = [0.02, 0.02, 0.24]

    # sigma_hat: shape (m, n, d_hat)
    sigma_hat = np.zeros((m, n, d_hat))
    sigma_hat[0, 0, :] = [0.05, 0.01]
    sigma_hat[0, 1, :] = [0.01, 0.04]
    sigma_hat[0, 2, :] = [0.02, 0.03]
    sigma_hat[1, 0, :] = [0.06, 0.01]
    sigma_hat[1, 1, :] = [0.01, 0.05]
    sigma_hat[1, 2, :] = [0.02, 0.04]

    lam = _build_lam(n, m, base_intensity=0.10, contagion_boost=0.05)

    return ModelParams(
        T=T, n=n, m=m, d=d, d_hat=d_hat,
        gamma=gamma, eta=eta,
        Q=Q, r=r, mu=mu,
        sigma=sigma, sigma_hat=sigma_hat,
        lam=lam,
    )


def make_all_default_scenario() -> ModelParams:
    """
    Sanity case: all assets initially defaulted (h = (1,1,...,1)).
    n=2, m=2.

    Used to verify that the all-default ODE boundary condition phi(T) = 1
    is trivially satisfied and the solver handles this degenerate leaf state.
    """
    n, m, d, d_hat = 2, 2, 2, 2
    T, gamma, eta = 1.0, 2.0, 0.5

    Q = np.array([[-0.5,  0.5],
                  [ 0.3, -0.3]])

    r = np.array([0.03, 0.05])

    mu = np.array([[0.08, 0.10],
                   [0.07, 0.09]])  # shape (m, n)

    sigma = np.zeros((m, n, d))
    sigma[0, 0, :] = [0.20, 0.02]
    sigma[0, 1, :] = [0.02, 0.18]
    sigma[1, 0, :] = [0.22, 0.02]
    sigma[1, 1, :] = [0.02, 0.20]

    sigma_hat = np.zeros((m, n, d_hat))
    sigma_hat[0, 0, :] = [0.05, 0.01]
    sigma_hat[0, 1, :] = [0.01, 0.04]
    sigma_hat[1, 0, :] = [0.06, 0.01]
    sigma_hat[1, 1, :] = [0.01, 0.05]

    # All assets defaulted – intensities are still required to be positive
    lam = _build_lam(n, m, base_intensity=0.12, contagion_boost=0.04)

    return ModelParams(
        T=T, n=n, m=m, d=d, d_hat=d_hat,
        gamma=gamma, eta=eta,
        Q=Q, r=r, mu=mu,
        sigma=sigma, sigma_hat=sigma_hat,
        lam=lam,
    )


def make_no_contagion_scenario() -> ModelParams:
    """
    No contagion: lambda_j(i, h) independent of h.
    n=2, m=2, gamma=2.0, eta=0.5.
    """
    n, m, d, d_hat = 2, 2, 2, 2
    T, gamma, eta = 1.0, 2.0, 0.5

    Q = np.array([[-0.5,  0.5],
                  [ 0.3, -0.3]])

    r = np.array([0.03, 0.05])

    mu = np.array([[0.08, 0.10],
                   [0.07, 0.09]])

    sigma = np.zeros((m, n, d))
    sigma[0, 0, :] = [0.20, 0.02]
    sigma[0, 1, :] = [0.02, 0.18]
    sigma[1, 0, :] = [0.22, 0.02]
    sigma[1, 1, :] = [0.02, 0.20]

    sigma_hat = np.zeros((m, n, d_hat))
    sigma_hat[0, 0, :] = [0.05, 0.01]
    sigma_hat[0, 1, :] = [0.01, 0.04]
    sigma_hat[1, 0, :] = [0.06, 0.01]
    sigma_hat[1, 1, :] = [0.01, 0.05]

    # Constant intensities per asset and regime – no dependence on state
    base_intensities = np.array([[0.10, 0.12],   # asset 0: regime 0, regime 1
                                 [0.08, 0.11]])   # asset 1: regime 0, regime 1
    lam = _build_lam_no_contagion(n, m, base_intensities)

    return ModelParams(
        T=T, n=n, m=m, d=d, d_hat=d_hat,
        gamma=gamma, eta=eta,
        Q=Q, r=r, mu=mu,
        sigma=sigma, sigma_hat=sigma_hat,
        lam=lam,
    )


def make_no_regime_scenario() -> ModelParams:
    """
    No regime: m=1, degenerate Q=[[0]].
    n=2, gamma=2.0, eta=0.5, T=1.0.
    """
    n, m, d, d_hat = 2, 1, 2, 2
    T, gamma, eta = 1.0, 2.0, 0.5

    Q = np.array([[0.0]])   # single regime, no transitions

    r = np.array([0.04])

    mu = np.array([[0.08, 0.10]])   # shape (1, 2)

    sigma = np.zeros((m, n, d))
    sigma[0, 0, :] = [0.20, 0.02]
    sigma[0, 1, :] = [0.02, 0.18]

    sigma_hat = np.zeros((m, n, d_hat))
    sigma_hat[0, 0, :] = [0.05, 0.01]
    sigma_hat[0, 1, :] = [0.01, 0.04]

    lam = _build_lam(n, m, base_intensity=0.10, contagion_boost=0.05)

    return ModelParams(
        T=T, n=n, m=m, d=d, d_hat=d_hat,
        gamma=gamma, eta=eta,
        Q=Q, r=r, mu=mu,
        sigma=sigma, sigma_hat=sigma_hat,
        lam=lam,
    )


def make_small_scenario() -> ModelParams:
    """
    Minimal scenario for fast testing: n=2, m=1, T=0.5.
    """
    n, m, d, d_hat = 2, 1, 2, 2
    T, gamma, eta = 0.5, 2.0, 0.5

    Q = np.array([[0.0]])   # single regime

    r = np.array([0.04])

    mu = np.array([[0.08, 0.10]])   # shape (1, 2)

    sigma = np.zeros((m, n, d))
    sigma[0, 0, :] = [0.20, 0.02]
    sigma[0, 1, :] = [0.02, 0.18]

    sigma_hat = np.zeros((m, n, d_hat))
    sigma_hat[0, 0, :] = [0.05, 0.01]
    sigma_hat[0, 1, :] = [0.01, 0.04]

    lam = _build_lam(n, m, base_intensity=0.10, contagion_boost=0.05)

    return ModelParams(
        T=T, n=n, m=m, d=d, d_hat=d_hat,
        gamma=gamma, eta=eta,
        Q=Q, r=r, mu=mu,
        sigma=sigma, sigma_hat=sigma_hat,
        lam=lam,
    )
