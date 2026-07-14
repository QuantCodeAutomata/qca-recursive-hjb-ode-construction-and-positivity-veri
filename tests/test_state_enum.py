import pytest
import numpy as np
from src.state_enum import (
    enumerate_default_states,
    state_to_index,
    index_to_state,
    get_surviving_assets,
    get_default_count,
    get_post_default_state,
    get_solve_order,
)


def test_enumerate_n2():
    """Test enumeration for n=2: should have 4 states."""
    states = enumerate_default_states(2)
    assert len(states) == 4
    assert (0, 0) in states
    assert (1, 1) in states


def test_enumerate_n3():
    """Test enumeration for n=3: should have 8 states."""
    states = enumerate_default_states(3)
    assert len(states) == 8


def test_state_index_roundtrip():
    """Test that state->index->state is identity."""
    for n in [2, 3, 4]:
        for h in enumerate_default_states(n):
            idx = state_to_index(h, n)
            h_rec = index_to_state(idx, n)
            assert h == h_rec, f"Roundtrip failed for n={n}, h={h}"


def test_surviving_assets():
    assert get_surviving_assets((0, 0, 1)) == [0, 1]
    assert get_surviving_assets((1, 1, 1)) == []
    assert get_surviving_assets((0, 0, 0)) == [0, 1, 2]


def test_default_count():
    assert get_default_count((0, 0, 0)) == 0
    assert get_default_count((1, 0, 1)) == 2
    assert get_default_count((1, 1, 1)) == 3


def test_post_default_state():
    h = (0, 0, 0)
    assert get_post_default_state(h, 0) == (1, 0, 0)
    assert get_post_default_state(h, 1) == (0, 1, 0)
    h2 = (1, 0, 0)
    assert get_post_default_state(h2, 1) == (1, 1, 0)


def test_solve_order_starts_all_default():
    """Solve order must start with all-default state."""
    order = get_solve_order(3)
    assert order[0] == (1, 1, 1)


def test_solve_order_ends_all_alive():
    """Solve order must end with all-alive state."""
    order = get_solve_order(3)
    assert order[-1] == (0, 0, 0)
