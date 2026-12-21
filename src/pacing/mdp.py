"""MDP formulation of daily budget pacing in a second-price auction.

    State   s_t = (time_bin(t), budget_left_bin(t))   -> 24 x 8 table
    Action  a_t = bid multiplier from a fixed grid applied to value_pred
    Reward  r_t = sum(value - price) over impressions won in the hour
    End     fixed horizon = one advertiser-day; zero budget is absorbing

    gamma = 1.0: the day-bounded number of wins already caps returns, so
    discounting is unnecessary and its bias is unwelcome in a budget problem.
    Constraint: cumulative cost <= budget, enforced in the simulator by pausing
    delivery (bids stop being eligible) the moment the budget is reached.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ACTION_MULTIPLIERS: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75)
N_ACTIONS = len(ACTION_MULTIPLIERS)
TIME_BINS = 24
BUDGET_BINS = 8


def time_bin(time_fraction: float) -> int:
    """Bin elapsed day fraction [0, 1] into [0, TIME_BINS)."""
    return min(TIME_BINS - 1, max(0, int(time_fraction * TIME_BINS)))


def budget_bin(budget_fraction_left: float) -> int:
    """Bin remaining-budget fraction [0, 1] into [0, BUDGET_BINS)."""
    return min(BUDGET_BINS - 1, max(0, int(budget_fraction_left * BUDGET_BINS)))


def state_index(time_fraction: float, budget_fraction_left: float) -> int:
    """Tabular state id combining time and budget occupancy."""
    return time_bin(time_fraction) * BUDGET_BINS + budget_bin(budget_fraction_left)


def n_states() -> int:
    return TIME_BINS * BUDGET_BINS


def action_to_multiplier(action_idx: int) -> float:
    if not 0 <= action_idx < N_ACTIONS:
        raise IndexError(f"action {action_idx} outside grid of {N_ACTIONS}")
    return ACTION_MULTIPLIERS[action_idx]


def nearest_action(multiplier: float) -> int:
    """Project a continuous multiplier onto the discrete action grid."""
    return int(np.abs(np.asarray(ACTION_MULTIPLIERS) - multiplier).argmin())


def step_reward(
    won: np.ndarray,
    values: np.ndarray,
    prices: np.ndarray,
) -> float:
    """One-step reward: attributed value of won impressions minus price paid.

    `values` are attributed conversion values (see pacing.labels), `prices`
    are second prices. Losing impressions contribute zero reward and zero cost.
    """
    won = np.asarray(won, dtype=bool)
    values = np.asarray(values, dtype=float)
    prices = np.asarray(prices, dtype=float)
    if not values.shape == prices.shape == won.shape:
        raise ValueError("won, values and prices must share shape")
    return float(np.sum(values[won]) - np.sum(prices[won]))


@dataclass
class PacingMDP:
    """Mutable single-episode MDP state used by the simulator and logging."""

    horizon: int = 24
    budget_total: float = 200.0
    time_fraction: float = 0.0
    budget_left: float = 0.0

    def __post_init__(self) -> None:
        if self.budget_total <= 0:
            raise ValueError("budget_total must be positive")
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")
        self.budget_left = self.budget_total
        self.time_fraction = 0.0

    def reset(self) -> None:
        self.budget_left = self.budget_total
        self.time_fraction = 0.0

    def budget_fraction_left(self) -> float:
        return self.budget_left / self.budget_total

    def state_index(self) -> int:
        return state_index(self.time_fraction, self.budget_fraction_left())

    def transition(self, spend: float, value: float, next_time_fraction: float) -> tuple[int, float, bool]:
        """Apply one hour's auction outcomes; return (next_state, reward, done).

        The caller must clamp bids so that spend <= budget_left; this is
        asserted rather than silently corrected, because overspend is a bug.
        """
        if spend > self.budget_left + 1e-9:
            raise ValueError("transition would overspend the budget; clamp bids upstream")
        reward = value - spend
        self.budget_left = max(0.0, self.budget_left - spend)
        self.time_fraction = min(1.0, next_time_fraction)
        done = self.time_fraction >= 1.0
        return self.state_index(), reward, done
