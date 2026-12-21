"""MDP semantics: reward shape, state encoding, budget transitions, episode flags."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import make_small_sim

from pacing.mdp import (
    BUDGET_BINS,
    PacingMDP,
    action_to_multiplier,
    budget_bin,
    n_states,
    state_index,
    step_reward,
)
from pacing.policies import RandomPolicy


def test_step_reward_credits_only_won_impressions():
    reward = step_reward(np.array([True, False]), np.array([3.0, 5.0]), np.array([1.0, 1.0]))
    assert reward == pytest.approx(2.0)


def test_step_reward_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        step_reward(np.array([True]), np.array([1.0, 2.0]), np.array([0.5, 0.5]))


def test_state_index_distinguishes_time_and_budget():
    assert state_index(0.1, 0.9) != state_index(0.5, 0.9)
    assert state_index(0.5, 0.9) != state_index(0.5, 0.1)
    assert state_index(0.5, 0.9) == state_index(0.5, 0.9)
    assert 0 <= state_index(0.5, 0.9) < n_states()


def test_budget_bins_clamp_at_both_ends():
    assert budget_bin(0.0) == 0
    assert budget_bin(1.0) == BUDGET_BINS - 1
    assert budget_bin(1.5) == BUDGET_BINS - 1
    assert budget_bin(-0.2) == 0


def test_transition_advances_time_and_decrements_budget():
    mdp = PacingMDP(horizon=24, budget_total=100.0)
    ns, reward, done = mdp.transition(spend=30.0, value=45.0, next_time_fraction=1 / 24)
    assert reward == pytest.approx(15.0)
    assert mdp.budget_left == pytest.approx(70.0)
    assert not done
    assert 0 <= ns < n_states()


def test_transition_rejects_overspend_instead_of_silently_clamping():
    mdp = PacingMDP(horizon=24, budget_total=10.0)
    with pytest.raises(ValueError):
        mdp.transition(spend=11.0, value=5.0, next_time_fraction=0.1)


def test_action_grid_maps_indices_to_multipliers_and_back():
    assert action_to_multiplier(3) == pytest.approx(1.0)
    with pytest.raises(IndexError):
        action_to_multiplier(99)


def test_episode_marks_done_only_at_the_horizon_even_when_budget_dies():
    sim = make_small_sim(seed=9)
    log = sim.run_episode(RandomPolicy(seed=4), budget=5.0)  # budget dies early
    assert log.dones[-1]
    assert not any(log.dones[:-1])
