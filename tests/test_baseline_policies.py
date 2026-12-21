"""Baselines: uniform pacing (no controller) and linear pacing (proportional controller)."""

from __future__ import annotations

import pytest
from conftest import SMALL_BUDGET, make_small_sim

from pacing.mdp import ACTION_MULTIPLIERS
from pacing.policies import LinearPacing, QTablePolicy, RandomPolicy, UniformPacing


def test_uniform_pacing_ignores_time_and_budget_state():
    policy = UniformPacing(0.9)
    values = {policy.multiplier(tf, bfl) for tf in (0.0, 0.5, 0.9) for bfl in (1.0, 0.3)}
    assert values == {0.9}


def test_linear_pacing_raises_multiplier_when_budget_underspent():
    policy = LinearPacing()
    ahead = policy.multiplier(0.5, budget_fraction_left=0.8)
    behind = policy.multiplier(0.5, budget_fraction_left=0.2)
    assert ahead > behind


def test_linear_pacing_clamps_to_grid_and_pauses_when_broke():
    policy = LinearPacing()
    assert policy.multiplier(0.9, 0.5) == pytest.approx(1.75)  # capped at max_mult
    assert policy.multiplier(0.5, 0.0) == 0.0


def test_linear_pacing_never_exceeds_the_budget_over_many_days():
    sim = make_small_sim(seed=13)
    for _ in range(6):
        log = sim.run_episode(LinearPacing(), SMALL_BUDGET)
        assert log.spend <= SMALL_BUDGET + 1e-9


def test_uniform_pacing_frontloads_spend_that_linear_pacing_spreads():
    sim_u = make_small_sim(seed=21)
    sim_l = make_small_sim(seed=21)  # identical market draws
    budget = SMALL_BUDGET
    lu = sim_u.run_episode(UniformPacing(1.75), budget)
    ll = sim_l.run_episode(LinearPacing(kappa=0.6), budget)
    half = len(lu.spend_by_step) // 2
    share_u = sum(lu.spend_by_step[:half]) / lu.spend
    share_l = sum(ll.spend_by_step[:half]) / ll.spend
    assert share_u > share_l  # the classic pacing gap the RL policy inherits


def test_random_behavior_policy_visits_every_grid_action():
    policy = RandomPolicy(seed=0)
    seen = {policy.multiplier(0.5, 0.5) for _ in range(3000)}
    assert seen == set(ACTION_MULTIPLIERS)


def test_q_table_policy_only_returns_grid_multipliers():
    import numpy as np

    from pacing.mdp import N_ACTIONS, n_states

    q = np.zeros((n_states(), N_ACTIONS))
    q[:, 5] = 1.0  # always prefer grid index 5
    policy = QTablePolicy(q)
    assert policy.multiplier(0.2, 0.7) == pytest.approx(ACTION_MULTIPLIERS[5])
    with pytest.raises(ValueError):
        QTablePolicy(np.zeros((3, 3)))
