"""Deep CQL with PyTorch — optional extra, imported lazily.

The torch install is deliberately NOT required by the core package or CI:
the NumPy tabular implementation in pacing.rl.cql is the behavioral reference
(conservatism, Bellman fixed point, OPE wiring), and this module is the Week-3
upgrade path to contextual states (per-impression features instead of
(time, budget) bins). Network shapes and the discrete CQL loss are working
code; the optimizer loop and target-network schedule are the builder's job.
"""

from __future__ import annotations

import numpy as np


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - env without torch
        raise ImportError("PyTorch is an optional extra: pip install -e '.[train]'") from exc
    return torch


def build_q_net(n_s: int, n_a: int, hidden: int = 64):
    """MLP Q(s)[a] over one-hot tabular states; swap the input layer for an
    embedding tower when moving to contextual features."""
    torch = _torch()
    return torch.nn.Sequential(
        torch.nn.Linear(n_s, hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, n_a),
    )


def one_hot(states: np.ndarray, n_s: int) -> np.ndarray:
    out = np.zeros((len(states), n_s), dtype=np.float32)
    out[np.arange(len(states)), np.asarray(states, dtype=int)] = 1.0
    return out


def cql_loss(logits, actions):
    """Mean discrete CQL regularizer: logsumexp_a Q - Q[a_data] (torch tensors)."""
    torch = _torch()
    logsumexp = torch.logsumexp(logits, dim=-1)
    q_data = torch.gather(logits, dim=-1, index=actions.long().unsqueeze(-1)).squeeze(-1)
    return (logsumexp - q_data).mean()


class DeepCQLTrainer:
    """Skeleton for contextual CQL. Numerics must match pacing.rl.cql on the
    tabular environment before being trusted on features."""

    def __init__(self, net, lr: float = 1e-3, cql_alpha: float = 1.0, target_sync_every: int = 200) -> None:
        torch = _torch()
        self.torch = torch
        self.net = net
        self.target = None
        self.opt = torch.optim.Adam(net.parameters(), lr=lr)
        self.cql_alpha = cql_alpha
        self.target_sync_every = target_sync_every
        self._step = 0

    def train_step(self, obs, actions, rewards, next_obs, dones):
        """One batch: TD loss + cql_alpha * CQL loss, then optimizer step.

        obs/next_obs: [B, n_s] one-hot or feature tensors; actions: [B];
        rewards/dones: [B].
        """
        raise NotImplementedError(
            "Week 3 (builder): compute Bellman backup with self.target, MSE TD loss, "
            "add cql_alpha * cql_loss(logits, actions), sync target every "
            f"{self.target_sync_every} steps. The loss components already exist in this module."
        )

    def act(self, obs) -> int:
        torch = self.torch
        with torch.no_grad():
            return int(self.net(torch.as_tensor(obs, dtype=torch.float32)).argmax(dim=-1).item())
