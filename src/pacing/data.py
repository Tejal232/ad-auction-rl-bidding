"""Logged-auction dataset construction, serialization and behavior estimation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .mdp import N_ACTIONS, n_states
from .simulator import EpisodeLog, HourlyPolicy, SecondPriceSimulator


@dataclass
class LoggedData:
    """Flat transition buffer from auction logs: (s, a, r, s', done)."""

    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    dones: np.ndarray

    def __len__(self) -> int:
        return len(self.states)

    @classmethod
    def from_episodes(cls, logs: list[EpisodeLog]) -> LoggedData:
        def cat(field: str) -> np.ndarray:
            return np.concatenate([np.asarray(getattr(ep, field)) for ep in logs])

        return cls(
            states=cat("states").astype(int),
            actions=cat("actions").astype(int),
            rewards=cat("rewards").astype(float),
            next_states=cat("next_states").astype(int),
            dones=cat("dones").astype(bool),
        )

    def behavior_probs(self) -> np.ndarray:
        """Empirical behavior policy pi_b(a|s), Laplace-smoothed onto [S, A]."""
        return estimate_behavior_probs(self.states, self.actions)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "state": self.states,
                "action": self.actions,
                "reward": self.rewards,
                "next_state": self.next_states,
                "done": self.dones.astype(int),
            }
        )

    def save_npz(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load_npz(cls, path: str | Path) -> LoggedData:
        with np.load(path) as arr:
            return cls(**{k: arr[k] for k in arr.files})


def collect_logged_data(
    sim: SecondPriceSimulator,
    behavior: HourlyPolicy,
    budget: float,
    n_days: int,
) -> LoggedData:
    """Replay `n_days` episodes under the behavior policy and flatten to a buffer.

    In production this function is replaced by an ETL job over the bidder's
    own auction logs (impression, bid, win, price, attributed value per day).
    """
    return LoggedData.from_episodes(sim.run_days(behavior, budget=budget, n_days=n_days))


def estimate_behavior_probs(
    states: np.ndarray,
    actions: np.ndarray,
    n_s: int = n_states(),
    n_a: int = N_ACTIONS,
    prior: float = 1e-3,
) -> np.ndarray:
    """P(s,a)/P(s) with a small uniform prior so every action stays off-support-safe.

    Required by IS/DR: pi_b must be > 0 wherever the target policy bids; if a
    real log has zero-density regions, the target policy must be smoothed.
    """
    flat = states.astype(int) * n_a + actions.astype(int)
    joint = np.bincount(flat, minlength=n_s * n_a).reshape(n_s, n_a).astype(float)
    joint += prior / n_a
    return joint / joint.sum(axis=1, keepdims=True)


def price_quantiles(market_prices: np.ndarray, qs: tuple[float, ...] = (0.5, 0.9, 0.99)) -> np.ndarray:
    """Win-price quantiles used to calibrate AuctionConfig against real logs
    (e.g. the CPM win-price fields of the iPinYou click logs)."""
    return np.quantile(np.asarray(market_prices, dtype=float), qs)
