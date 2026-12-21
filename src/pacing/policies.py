"""Bidding policies: baselines the learned policy must beat, and wrappers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from .mdp import ACTION_MULTIPLIERS, N_ACTIONS, action_to_multiplier, n_states, state_index


class BiddingPolicy(Protocol):
    """Maps (time_fraction, budget_fraction_left) -> bid multiplier on value_pred."""

    def multiplier(self, time_fraction: float, budget_fraction_left: float) -> float: ...


class UniformPacing:
    """Baseline: constant multiplier all day, no pacing feedback at all.

    With demand > budget this front-loads spend and exhausts the budget early,
    which is exactly the failure mode pacing is supposed to fix.
    """

    def __init__(self, mult: float = 1.0) -> None:
        self.mult = float(mult)

    def multiplier(self, time_fraction: float, budget_fraction_left: float) -> float:
        return 0.0 if budget_fraction_left <= 0.0 else self.mult


class LinearPacing:
    """Baseline: classic linear budget pacing (proportional controller).

    m_t = clip(kappa * budget_left / time_left, lo, hi). Multiplier rises when
    the campaign is under-spending and decays as budget drains; equivalent to
    keeping the cumulative spend near the uniform target curve.
    """

    def __init__(self, kappa: float = 1.0, min_mult: float = 0.25, max_mult: float = 1.75) -> None:
        if kappa <= 0 or not 0 <= min_mult <= max_mult:
            raise ValueError("require kappa > 0 and 0 <= min_mult <= max_mult")
        self.kappa = float(kappa)
        self.min_mult = float(min_mult)
        self.max_mult = float(max_mult)

    def multiplier(self, time_fraction: float, budget_fraction_left: float) -> float:
        if budget_fraction_left <= 0.0:
            return 0.0
        time_left = 1.0 - time_fraction
        if time_left <= 1e-9:
            return self.min_mult
        return float(np.clip(self.kappa * budget_fraction_left / time_left, self.min_mult, self.max_mult))


class RandomPolicy:
    """Behavior policy for log generation: uniform over the action grid."""

    probs: np.ndarray = np.full(N_ACTIONS, 1.0 / N_ACTIONS)

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def multiplier(self, time_fraction: float, budget_fraction_left: float) -> float:
        return ACTION_MULTIPLIERS[int(self.rng.integers(N_ACTIONS))]


class QTablePolicy:
    """Greedy policy over a learned tabular Q table [n_states(), N_ACTIONS]."""

    def __init__(self, q_table: np.ndarray) -> None:
        self.q = np.asarray(q_table, dtype=float)
        if self.q.shape != (n_states(), N_ACTIONS):
            raise ValueError(f"expected Q shape {(n_states(), N_ACTIONS)}, got {self.q.shape}")

    def multiplier(self, time_fraction: float, budget_fraction_left: float) -> float:
        return action_to_multiplier(int(self.q[state_index(time_fraction, budget_fraction_left)].argmax()))

    def probs(self) -> np.ndarray:
        """Deterministic policy as a one-hot [S, A] probability table (for OPE ratios)."""
        out = np.zeros_like(self.q)
        out[np.arange(self.q.shape[0]), self.q.argmax(axis=1)] = 1.0
        return out


class LagrangianPacing:
    """Constrained-MDP dual controller — credible alternative to CQL.

    With a hard budget the Lagrangian relaxes cost into the objective:
    maximize value - lambda * cost, so bidding the *shaded* value
    value_pred / (1 + lambda) is optimal for the relaxed problem.
    lambda >= 0 is found by projected subgradient updates on the
    spend-vs-plan error; it converges to the shadow price of the budget.
    """

    def __init__(self, lam: float = 0.0, lr: float = 0.5, lam_max: float = 3.0) -> None:
        if lam < 0 or lr <= 0:
            raise ValueError("require lam >= 0 and lr > 0")
        self.lam = float(lam)
        self.lr = float(lr)
        self.lam_max = float(lam_max)

    def multiplier(self, time_fraction: float, budget_fraction_left: float) -> float:
        if budget_fraction_left <= 0.0:
            return 0.0
        return 1.0 / (1.0 + self.lam)

    def update(self, spend_ratio: float, plan_ratio: float) -> float:
        """Dual step on (realized spend - planned spend) / daily budget."""
        self.lam = float(np.clip(self.lam + self.lr * (spend_ratio - plan_ratio), 0.0, self.lam_max))
        return self.lam


def fit_lagrangian_dual(
    sim_factory: Callable[[], SecondPriceSimulatorProtocol],
    budget: float,
    n_days: int = 20,
    lam_init: float = 0.5,
    lr: float = 0.1,
) -> LagrangianPacing:
    """Offline dual ascent: tune lambda until simulated daily spend hits budget.

    sim_factory must return a FRESH simulator per sweep for determinism.
    """
    dual = LagrangianPacing(lam=lam_init, lr=lr)
    for _ in range(n_days):
        sim = sim_factory()
        log = sim.run_episode(_FixedMultiplier(dual.multiplier(0.0, 1.0)), budget)
        dual.update(spend_ratio=log.spend / budget, plan_ratio=1.0)
    return dual


class SecondPriceSimulatorProtocol(Protocol):
    def run_episode(self, policy: BiddingPolicy, budget: float): ...


class _FixedMultiplier:
    def __init__(self, mult: float) -> None:
        self.mult = mult

    def multiplier(self, time_fraction: float, budget_fraction_left: float) -> float:
        return 0.0 if budget_fraction_left <= 0 else self.mult
