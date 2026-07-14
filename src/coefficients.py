import numpy as np
from typing import Dict, List, Tuple, Optional
from .state_enum import get_surviving_assets, state_to_index


class ModelParams:
    """Container for all model parameters with validation.

    Parameters
    ----------
    T : float
        Time horizon.
    n : int
        Number of risky assets.
    m : int
        Number of Markov regimes.
    d : int
        Dimension of the systematic Brownian motion.
    d_hat : int
        Dimension of the idiosyncratic Brownian motion.
    gamma : float
        Relative risk aversion coefficient (must be > 1).
    eta : float
        Consumption weight in Cobb-Douglas utility (must be in (0, 1]).
    Q : np.ndarray
        Regime generator matrix of shape (m, m). Off-diagonal entries >= 0,
        row sums == 0.
    r : np.ndarray
        Risk-free rate per regime, shape (m,). All entries >= 0.
    mu : np.ndarray
        Asset drift per regime, shape (m, n).
    sigma : np.ndarray
        Systematic volatility loadings, shape (m, n, d).
    sigma_hat : np.ndarray
        Idiosyncratic volatility loadings, shape (m, n, d_hat).
    lam : np.ndarray
        Default intensities, shape (n, m, 2^n). lam[j, i, state_idx] is the
        intensity of asset j in regime i when the default state is state_idx.
    """

    def __init__(
        self,
        T: float,
        n: int,
        m: int,
        d: int,
        d_hat: int,
        gamma: float,
        eta: float,
        Q: np.ndarray,
        r: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        sigma_hat: np.ndarray,
        lam: np.ndarray,
    ) -> None:
        self.T = float(T)
        self.n = int(n)
        self.m = int(m)
        self.d = int(d)
        self.d_hat = int(d_hat)
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.Q = np.asarray(Q, dtype=float)
        self.r = np.asarray(r, dtype=float)
        self.mu = np.asarray(mu, dtype=float)
        self.sigma = np.asarray(sigma, dtype=float)
        self.sigma_hat = np.asarray(sigma_hat, dtype=float)
        self.lam = np.asarray(lam, dtype=float)
        self.validate()

    def validate(self) -> None:
        """Validate all parameter constraints.

        Raises
        ------
        ValueError
            If any parameter constraint is violated.
        """
        if self.T <= 0:
            raise ValueError(f"T must be positive, got {self.T}")
        if self.n < 1:
            raise ValueError(f"n must be >= 1, got {self.n}")
        if self.m < 1:
            raise ValueError(f"m must be >= 1, got {self.m}")
        if self.gamma <= 1:
            raise ValueError(f"gamma must be > 1, got {self.gamma}")
        if not (0 < self.eta <= 1):
            raise ValueError(f"eta must be in (0, 1], got {self.eta}")

        if self.Q.shape != (self.m, self.m):
            raise ValueError(f"Q must have shape ({self.m},{self.m}), got {self.Q.shape}")
        # Off-diagonal entries non-negative
        for i in range(self.m):
            for j in range(self.m):
                if i != j and self.Q[i, j] < 0:
                    raise ValueError(
                        f"Q[{i},{j}] = {self.Q[i,j]} < 0; off-diagonal entries must be >= 0"
                    )
        # Row sums zero
        row_sums = self.Q.sum(axis=1)
        if not np.allclose(row_sums, 0.0, atol=1e-10):
            raise ValueError(f"Q row sums must be 0, got {row_sums}")

        if self.r.shape != (self.m,):
            raise ValueError(f"r must have shape ({self.m},), got {self.r.shape}")
        if np.any(self.r < 0):
            raise ValueError(f"All r(i) must be >= 0")

        if self.mu.shape != (self.m, self.n):
            raise ValueError(f"mu must have shape ({self.m},{self.n}), got {self.mu.shape}")
        if self.sigma.shape != (self.m, self.n, self.d):
            raise ValueError(
                f"sigma must have shape ({self.m},{self.n},{self.d}), got {self.sigma.shape}"
            )
        if self.sigma_hat.shape != (self.m, self.n, self.d_hat):
            raise ValueError(
                f"sigma_hat must have shape ({self.m},{self.n},{self.d_hat}), got {self.sigma_hat.shape}"
            )

        n_states = 1 << self.n
        if self.lam.shape != (self.n, self.m, n_states):
            raise ValueError(
                f"lam must have shape ({self.n},{self.m},{n_states}), got {self.lam.shape}"
            )
        if np.any(self.lam <= 0):
            raise ValueError("All default intensities lam must be strictly positive")

        # Check positive definiteness of Sigma(i)Sigma(i)^T for each regime
        for i in range(self.m):
            sig_full = np.hstack([
                self.sigma[i],       # shape (n, d)
                self.sigma_hat[i],   # shape (n, d_hat)
            ])  # shape (n, d+d_hat)
            cov = sig_full @ sig_full.T  # shape (n, n)
            eigvals = np.linalg.eigvalsh(cov)
            if np.any(eigvals <= 0):
                raise ValueError(
                    f"Sigma({i})Sigma({i})^T is not positive definite (min eigenvalue {eigvals.min():.3e})"
                )


def build_lambda_matrix(params: ModelParams, h: Tuple) -> np.ndarray:
    """Compute total default intensity per regime for state h.

    Returns the vector Λ(i, h) = sum_{j in J(h)} lambda_j(i, h) for each regime i.

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    h : Tuple[int, ...]
        Current default state.

    Returns
    -------
    np.ndarray
        Shape (m,) array of total intensities per regime.
    """
    state_idx = state_to_index(h, params.n)
    surviving = get_surviving_assets(h)
    if not surviving:
        return np.zeros(params.m)
    # lam[j, i, state_idx] summed over surviving j
    return params.lam[np.ix_(surviving, range(params.m), [state_idx])][:, :, 0].sum(axis=0)


def build_Lambda_h(params: ModelParams, h: Tuple) -> np.ndarray:
    """Build the regime-switching matrix Lambda^(h) for state h.

    Lambda^(h) = diag((1-gamma)*r(i) - sum_{j in J(h)} lambda_j(i,h)) + Q

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    h : Tuple[int, ...]
        Current default state.

    Returns
    -------
    np.ndarray
        Shape (m, m) matrix.
    """
    lam_sums = build_lambda_matrix(params, h)          # shape (m,)
    diag_entries = (1 - params.gamma) * params.r - lam_sums  # shape (m,)
    return np.diag(diag_entries) + params.Q


def build_mu_tilde(params: ModelParams, h: Tuple, i: int) -> np.ndarray:
    """Build the compensated excess return vector for surviving assets.

    mu_tilde^(h)(i) = [mu_j(i) - r(i) + lambda_j(i,h)] for j in J(h).

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    h : Tuple[int, ...]
        Current default state.
    i : int
        Regime index.

    Returns
    -------
    np.ndarray
        Shape (|J(h)|,) array of compensated excess returns.
    """
    surviving = get_surviving_assets(h)
    if not surviving:
        return np.zeros(0)
    state_idx = state_to_index(h, params.n)
    lam_j = params.lam[surviving, i, state_idx]          # shape (|J(h)|,)
    mu_j = params.mu[i, surviving]                        # shape (|J(h)|,)
    return mu_j - params.r[i] + lam_j


def build_Sigma_h(params: ModelParams, h: Tuple, i: int) -> np.ndarray:
    """Build the combined volatility matrix for surviving assets.

    Sigma^(h)(i) has rows indexed by j in J(h) and columns combining systematic
    and idiosyncratic factors:
        Sigma^(h)(i)[k, :d]    = sigma[i, j, :]
        Sigma^(h)(i)[k, d:]    = sigma_hat[i, j, :]
    where j = J(h)[k].

    Parameters
    ----------
    params : ModelParams
        Model parameters.
    h : Tuple[int, ...]
        Current default state.
    i : int
        Regime index.

    Returns
    -------
    np.ndarray
        Shape (|J(h)|, d + d_hat) combined volatility matrix.
    """
    surviving = get_surviving_assets(h)
    if not surviving:
        return np.zeros((0, params.d + params.d_hat))
    sig_sys = params.sigma[i][surviving, :]       # (|J(h)|, d)
    sig_idio = params.sigma_hat[i][surviving, :]  # (|J(h)|, d_hat)
    return np.hstack([sig_sys, sig_idio])          # (|J(h)|, d+d_hat)


def compute_alpha(params: ModelParams) -> float:
    """Compute alpha = eta * (1 - gamma).

    With gamma > 1 and eta > 0, alpha is strictly negative.

    Parameters
    ----------
    params : ModelParams
        Model parameters.

    Returns
    -------
    float
        alpha = eta * (1 - gamma) < 0.
    """
    return params.eta * (1.0 - params.gamma)


def compute_C_eta(params: ModelParams) -> float:
    """Compute the consumption scaling constant C_eta.

    C_eta = eta^(-alpha/(alpha-1)) - (1-gamma) * eta^(-1/(alpha-1))

    With alpha = eta*(1-gamma) < 0:
      - alpha/(alpha-1) in (0, 1)  (both numerator and denominator are negative)
      - -alpha/(alpha-1) in (-1, 0)
      - -1/(alpha-1) > 0

    Parameters
    ----------
    params : ModelParams
        Model parameters.

    Returns
    -------
    float
        C_eta > 0.
    """
    alpha = compute_alpha(params)
    exp1 = -alpha / (alpha - 1.0)          # in (-1, 0)
    exp2 = -1.0 / (alpha - 1.0)            # > 0
    return params.eta ** exp1 - (1.0 - params.gamma) * params.eta ** exp2
