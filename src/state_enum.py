# Module for enumerating default states h in {0,1}^n
import numpy as np
from itertools import product
from typing import List, Tuple, Dict


def enumerate_default_states(n: int) -> List[Tuple[int, ...]]:
    """Enumerate all 2^n default states h in {0,1}^n ordered by number of defaults.

    States with fewer defaults come first; within the same default count, states
    are ordered lexicographically.

    Parameters
    ----------
    n : int
        Number of assets.

    Returns
    -------
    List[Tuple[int, ...]]
        All 2^n states, sorted by sum(h) then lexicographically.
    """
    all_states = list(product(range(2), repeat=n))
    return sorted(all_states, key=lambda h: (sum(h), h))


def state_to_index(h: Tuple[int, ...], n: int) -> int:
    """Convert default state tuple to integer index via binary encoding.

    The encoding follows h_j = (idx >> j) & 1, so
    idx = sum(h[j] * 2^j for j in range(n)).

    Parameters
    ----------
    h : Tuple[int, ...]
        Default state vector in {0,1}^n.
    n : int
        Number of assets.

    Returns
    -------
    int
        Integer index in [0, 2^n).
    """
    return sum(int(h[j]) * (1 << j) for j in range(n))


def index_to_state(idx: int, n: int) -> Tuple[int, ...]:
    """Convert integer index to default state tuple.

    Inverse of state_to_index: h[j] = (idx >> j) & 1.

    Parameters
    ----------
    idx : int
        Integer index in [0, 2^n).
    n : int
        Number of assets.

    Returns
    -------
    Tuple[int, ...]
        Default state vector in {0,1}^n.
    """
    return tuple((idx >> j) & 1 for j in range(n))


def get_surviving_assets(h: Tuple[int, ...]) -> List[int]:
    """Return list of surviving asset indices J(h) = {j : h^j = 0}.

    Parameters
    ----------
    h : Tuple[int, ...]
        Default state vector.

    Returns
    -------
    List[int]
        Indices of non-defaulted assets in ascending order.
    """
    return [j for j, hj in enumerate(h) if hj == 0]


def get_default_count(h: Tuple[int, ...]) -> int:
    """Return k = sum_j h^j, the number of defaulted assets.

    Parameters
    ----------
    h : Tuple[int, ...]
        Default state vector.

    Returns
    -------
    int
        Number of assets that have defaulted.
    """
    return int(sum(h))


def get_post_default_state(h: Tuple[int, ...], j: int) -> Tuple[int, ...]:
    """Return h_tilde^j: state h with component j set to 1 (asset j defaults).

    Parameters
    ----------
    h : Tuple[int, ...]
        Current default state.
    j : int
        Index of the asset that defaults.

    Returns
    -------
    Tuple[int, ...]
        New default state with h[j] forced to 1.
    """
    h_list = list(h)
    h_list[j] = 1
    return tuple(h_list)


def get_solve_order(n: int) -> List[Tuple[int, ...]]:
    """Return all states ordered from k=n (all defaults) down to k=0 (all alive).

    This is the backward solve order: states with more defaults are solved first
    because they are the terminal/leaf nodes of the recursive system.

    Parameters
    ----------
    n : int
        Number of assets.

    Returns
    -------
    List[Tuple[int, ...]]
        States from most defaults to fewest.
    """
    all_states = enumerate_default_states(n)
    return list(reversed(all_states))
