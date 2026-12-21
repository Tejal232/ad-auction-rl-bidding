"""Tabular CQL: conservatism mechanics, Bellman fixed point, optimism gap, dual ascent."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import SMALL_BUDGET, make_small_sim

from pacing.mdp import N_ACTIONS
from pacing.policies import LagrangianPacing, fit_lagrangian_dual
from pacing.rl.cql import (
    TabularCQLConfig,
    apply_conservative_gradient,
    cql_penalty,
    greedy_policy,
    lagrangian_dual_update,
    train_tabular_cql,
)


def test_conservative_gradient_lowers_unseen_actions_and_raises_data_action():
    Q = np.zeros((4, 7))
    apply_conservative_gradient(Q, s=0, actions=np.array([2, 2, 2]), beta=0.1)
    assert Q[0, 2] > 0
    assert np.all(Q[0, np.arange(7) != 2] < 0)


def test_repeated_penalty_shrinks_the_logsumexp_gap():
    Q = np.zeros((2, 5))
    Q[0] = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    gaps = [cql_penalty(Q, 0, 0)]
    for _ in range(100):
        apply_conservative_gradient(Q, s=0, actions=np.array([0]), beta=0.05)
        gaps.append(cql_penalty(Q, 0, 0))
    assert gaps[-1] < gaps[0]
    assert np.all(np.diff(gaps) <= 1e-12)


def test_bellman_fixed_point_on_a_deterministic_value_chain():
    # chain 0 -> 1 -> 2, reward 1 per hop, done at the terminal state
    states = np.array([0, 1, 2])
    actions = np.array([0, 0, 0])
    rewards = np.array([1.0, 1.0, 1.0])
    next_states = np.array([1, 2, 2])
    dones = np.array([False, False, True])
    cfg = TabularCQLConfig(lr=1.0, epochs=6, conservative=False)
    Q = train_tabular_cql(states, actions, rewards, next_states, dones, 3, 2, cfg)
    assert Q[:, 0] == pytest.approx([3.0, 2.0, 1.0], abs=1e-9)

    Qc = train_tabular_cql(states, actions, rewards, next_states, dones, 3, 2, TabularCQLConfig(lr=1.0, epochs=6))
    assert Qc[:, 0] == pytest.approx([3.0, 2.0, 1.0], abs=0.3)


def _noisy_bandit_chain(seed: int = 0):
    """10-state chain, 4 actions, noisy rewards; exact optimal value known."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.0, 2.0, size=(10, 4))
    n_per = 40
    states, actions, rewards, next_states, dones = [], [], [], [], []
    for s in range(10):
        a = rng.integers(0, 4, size=n_per)
        r = base[s, a] + rng.normal(0.0, 0.3, size=n_per)
        states.append(np.full(n_per, s))
        actions.append(a)
        rewards.append(r)
        next_states.append(np.full(n_per, min(s + 1, 9)))
        dones.append(np.full(n_per, s == 9, dtype=bool))
    return (
        np.concatenate(states),
        np.concatenate(actions),
        np.concatenate(rewards),
        np.concatenate(next_states),
        np.concatenate(dones),
        base,
    )


def _policy_value_under_q(Q: np.ndarray) -> float:
    """Roll the greedy policy down the chain, scoring with learned Q (the optimism probe)."""
    pi = greedy_policy(Q)
    return float(sum(Q[s, pi[s]] for s in range(10)))


def test_vanilla_bootstrap_is_more_optimistic_than_cql_on_noisy_logs():
    s, a, r, s2, d, base = _noisy_bandit_chain(seed=7)
    cfg = TabularCQLConfig(lr=0.1, epochs=300, cql_beta=0.02)
    Q_vanilla = train_tabular_cql(s, a, r, s2, d, 10, 4, TabularCQLConfig(**{**cfg.__dict__, "conservative": False}))
    Q_cql = train_tabular_cql(s, a, r, s2, d, 10, 4, cfg)

    true_optimal = float(sum(base[s_, int(np.argmax(base[s_]))] for s_ in range(10)))
    over_vanilla = _policy_value_under_q(Q_vanilla) - true_optimal
    over_cql = _policy_value_under_q(Q_cql) - true_optimal
    assert over_vanilla > over_cql  # CQL buys a lower bound with measured conservatism
    assert over_cql < over_vanilla + 1e-12


def test_cql_policy_beats_a_fixed_low_bidder_and_respects_budget():
    from pacing.data import collect_logged_data
    from pacing.policies import QTablePolicy, RandomPolicy

    sim = make_small_sim(seed=17)
    logs = collect_logged_data(sim, RandomPolicy(seed=2), budget=SMALL_BUDGET, n_days=120)
    Q = train_tabular_cql(
        logs.states, logs.actions, logs.rewards, logs.next_states, logs.dones,
        192, N_ACTIONS, TabularCQLConfig(lr=0.08, epochs=350, cql_beta=0.02),
    )
    eval_sim = make_small_sim(seed=777)
    low = eval_sim.run_days(UniformPacingLow(), SMALL_BUDGET, n_days=20)
    learned = eval_sim.run_days(QTablePolicy(Q), SMALL_BUDGET, n_days=20)
    assert np.mean([e.value for e in learned]) > np.mean([e.value for e in low])
    assert max(e.spend for e in learned) <= SMALL_BUDGET + 1e-9


class UniformPacingLow:
    def multiplier(self, time_fraction: float, budget_fraction_left: float) -> float:
        return 0.0 if budget_fraction_left <= 0 else 0.25


def test_lagrangian_dual_moves_against_budget_violations():
    lam = lagrangian_dual_update(0.5, spend=120.0, budget=100.0, eta=0.1)
    assert lam > 0.5  # overspending raises the shadow price
    lam = lagrangian_dual_update(0.5, spend=40.0, budget=100.0, eta=0.1)
    assert lam < 0.5  # underspending relaxes it
    assert lagrangian_dual_update(0.0, spend=1.0, budget=100.0, eta=5.0) >= 0.0  # projection floor


def test_lagrangian_bid_shading_and_dual_ascent_reach_the_budget():
    dual = LagrangianPacing(lam=1.0)
    assert dual.multiplier(0.5, 0.5) == pytest.approx(0.5)  # value/(1+lambda)

    fitted = fit_lagrangian_dual(lambda: make_small_sim(seed=31), budget=SMALL_BUDGET, n_days=25, lam_init=0.2, lr=0.1)
    sim = make_small_sim(seed=55)
    log = sim.run_episode(ShadowPolicy(fitted.lam), SMALL_BUDGET)
    assert abs(log.spend / SMALL_BUDGET - 1.0) <= 0.3


class ShadowPolicy:
    def __init__(self, lam: float) -> None:
        self.lam = lam

    def multiplier(self, time_fraction: float, budget_fraction_left: float) -> float:
        return 0.0 if budget_fraction_left <= 0 else 1.0 / (1.0 + self.lam)
