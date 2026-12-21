"""Tabular Conservative Q-Learning (CQL, Kumar et al. NeurIPS 2020) in NumPy.

Discrete-action CQL regularizer per data transition (s, a):

    penalty(s, a) = logsumexp_a' Q(s, a') - Q(s, a)

whose gradient w.r.t. Q[s, :] is softmax(Q[s]) - onehot(a): mass is moved onto
data actions and away from speculative ones, making E_pi[Q] <= E_mu[Q] and
turning Q into an (empirical) lower bound on policy value — the property that
matters when no online rollouts exist to correct overestimation.

The tabular form keeps the core testable without torch (CI baseline); the
deep variant in pacing.rl.deep_cql reuses the identical loss decomposition.
The Lagrangian alternative (pacing.policies.LagrangianPacing) trades
conservative bootstrapping for an explicit budget shadow price.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shift = x.max(axis=axis, keepdims=True)
    e = np.exp(x - shift)
    return e / e.sum(axis=axis, keepdims=True)


def logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shift = x.max(axis=axis, keepdims=True)
    return (shift + np.log(np.exp(x - shift).sum(axis=axis, keepdims=True))).squeeze(axis)


def cql_penalty(Q: np.ndarray, s: int, a: int) -> float:
    """logsumexp_a' Q[s,a'] - Q[s,a]: the discrete CQL regularizer value."""
    return float(logsumexp(Q[s]) - Q[s, a])


def apply_conservative_gradient(Q: np.ndarray, s: int, actions: np.ndarray, beta: float) -> np.ndarray:
    """Gradient step of size beta on sum_i penalty(s, a_i) for the given data actions.

    Returns Q modified in place for chaining; grad = n*softmax(Q[s]) - counts(a).
    """
    n = len(actions)
    if n == 0:
        return Q
    counts = np.bincount(np.asarray(actions, dtype=int), minlength=Q.shape[1]).astype(float)
    Q[s] -= beta * (n * softmax(Q[s]) - counts)
    return Q


@dataclass
class TabularCQLConfig:
    lr: float = 0.05
    cql_beta: float = 0.02
    gamma: float = 1.0
    epochs: int = 300
    conservative: bool = True


def train_tabular_cql(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    next_states: np.ndarray,
    dones: np.ndarray,
    n_s: int,
    n_a: int,
    config: TabularCQLConfig | None = None,
) -> np.ndarray:
    """Batch fitted-Q iteration: TD update on data actions + conservative gradient.

    Only (s, a) pairs present in the buffer receive TD updates; unvisited
    actions are shaped purely by the conservative penalty, so the argmax is
    pushed toward well-supported behavior actions.
    """
    cfg = config if config is not None else TabularCQLConfig()
    Q = np.zeros((n_s, n_a), dtype=float)
    states = np.asarray(states, dtype=int)
    groups = [(s, np.flatnonzero(states == s)) for s in np.unique(states)]
    for _ in range(cfg.epochs):
        for s, idx in groups:
            if idx.size == 0:
                continue
            a = actions[idx]
            boot = cfg.gamma * (1.0 - dones[idx].astype(float)) * Q[next_states[idx]].max(axis=1)
            td = rewards[idx] + boot - Q[s, a]
            np.add.at(Q, (np.full(idx.size, s, dtype=int), a), cfg.lr * td)
            if cfg.conservative:
                apply_conservative_gradient(Q, int(s), a, cfg.cql_beta)
    return Q


def greedy_policy(Q: np.ndarray) -> np.ndarray:
    return Q.argmax(axis=1).astype(int)


def lagrangian_dual_update(lam: float, spend: float, budget: float, eta: float = 0.1, lam_max: float = 3.0) -> float:
    """Standalone projected subgradient step: lam <- clip(lam + eta*(spend-budget)/budget)."""
    return float(np.clip(lam + eta * (spend - budget) / budget, 0.0, lam_max))
