"""Self-built second-price auction simulator for controlled offline-RL experiments.

    THIS IS A SIMULATOR, NOT THE REAL MARKET.

    Market model: per hour, Poisson arrivals of impressions; each impression
    has a latent conversion value (gamma) and a highest competing bid
    (lognormal). A bid wins iff bid >= max(market price, reserve) and pays
    that price (Vickrey / second-price, private i.i.d. values).

    Where simulator results will MISLEAD the real market:
    * Competitors are static. Real DSPs react to a new pacing policy, changing
      the price distribution (non-stationary, game-theoretic feedback).
    * Prices are independent of the winning bid and of each other. Real bid
      landscapes show correlation across impressions within an hour and
      across exchanges, which changes IS-weight variance.
    * Conversion values are independent noise around the bidder's estimate.
      Real pCVR errors are systematically biased by segment (winner's curse).
    * No auction-level failures, QPS throttling, creative fatigue, or
      frequency caps; there, achieved spend can be lower than simulated.
    So treat the simulator as (1) an RL unit-testbed with ground-truth policy
    values for validating the OPE machinery, and (2) a calibration target:
    fit AuctionConfig from logged win-price histograms (see pacing.data)
    before quoting any absolute numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .mdp import PacingMDP, nearest_action, step_reward


class HourlyPolicy(Protocol):
    def multiplier(self, time_fraction: float, budget_fraction_left: float) -> float: ...


_DIURNAL_TRAFFIC_24H: tuple[float, ...] = (
    0.5, 0.4, 0.3, 0.3, 0.4, 0.6, 0.9, 1.2, 1.4, 1.4, 1.3, 1.2,
    1.1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.5, 1.3, 1.1, 0.9, 0.7, 0.6,
)


def _resample_traffic(steps_per_day: int) -> tuple[float, ...]:
    """Periodic linear resample of the hourly reference onto ``steps_per_day`` points.

    Each resampled point keeps the reference's per-step rate, so demand per unit of
    wall-clock time is unchanged when only the decision cadence changes.
    """
    ref = np.asarray(_DIURNAL_TRAFFIC_24H, float)
    pos = np.arange(steps_per_day, dtype=float) * (ref.size / steps_per_day)
    lo = np.floor(pos).astype(int) % ref.size
    hi = (lo + 1) % ref.size
    frac = pos - np.floor(pos)
    return tuple(round(float(a * (1.0 - f) + b * f), 4) for a, b, f in zip(ref[lo], ref[hi], frac, strict=True))


@dataclass(frozen=True)
class AuctionConfig:
    """Market parameters; CALIBRATE these from real logs before trusting results.

    ``traffic_curve`` must have ``steps_per_day`` entries; the diurnal reference is
    resampled to fit any cadence, so ``steps_per_day`` stays free to change.
    """

    steps_per_day: int = 24
    impressions_per_step: float = 40.0  # Poisson mean before traffic scaling
    market_log_mu: float = -0.9  # highest competing bid ~ lognormal
    market_log_sigma: float = 0.5
    value_gamma_shape: float = 2.0  # latent conversion value ~ gamma
    value_gamma_scale: float = 0.5
    value_pred_noise: float = 0.25  # multiplicative lognormal noise on the bid estimate
    reserve_price: float = 0.0
    traffic_curve: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.steps_per_day < 1:
            raise ValueError(f"steps_per_day must be >= 1, got {self.steps_per_day}")
        if self.traffic_curve is None:
            curve = _resample_traffic(self.steps_per_day)
        elif len(self.traffic_curve) != self.steps_per_day:
            raise ValueError(
                f"traffic_curve must have steps_per_day entries: got {len(self.traffic_curve)} for "
                f"steps_per_day={self.steps_per_day}"
            )
        else:
            curve = tuple(float(x) for x in self.traffic_curve)
        object.__setattr__(self, "traffic_curve", curve)


@dataclass
class EpisodeLog:
    """One advertiser-day of decisions, ready to be flattened into a buffer."""

    states: list[int] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    next_states: list[int] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)
    spend_by_step: list[float] = field(default_factory=list)
    value_by_step: list[float] = field(default_factory=list)
    wins: int = 0
    impressions: int = 0
    spend: float = 0.0
    value: float = 0.0
    budget: float = 0.0


class SecondPriceSimulator:
    """Controlled Vickrey-auction market. See module docstring: NOT the real market."""

    def __init__(self, config: AuctionConfig | None = None, seed: int = 0) -> None:
        self.config = config if config is not None else AuctionConfig()
        self.rng = np.random.default_rng(seed)

    def sample_market(self, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw one hour: (value_pred, true value, highest competing bid)."""
        cfg = self.config
        scale = cfg.traffic_curve[step % cfg.steps_per_day]
        n = int(self.rng.poisson(cfg.impressions_per_step * scale))
        values = self.rng.gamma(cfg.value_gamma_shape, cfg.value_gamma_scale, size=n)
        noise = self.rng.normal(0.0, cfg.value_pred_noise, size=n)
        value_pred = np.maximum(values * np.exp(noise), 0.0)
        market_price = self.rng.lognormal(cfg.market_log_mu, cfg.market_log_sigma, size=n)
        return value_pred, values, market_price

    def clear_auction(self, bids: np.ndarray, market_price: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Second-price clearing: win iff bid >= max(price, reserve); pay that floor."""
        effective = np.maximum(np.asarray(market_price, dtype=float), self.config.reserve_price)
        won = np.asarray(bids, dtype=float) >= effective
        prices = np.where(won, effective, 0.0)
        return won, prices

    def run_episode(self, policy: HourlyPolicy, budget: float) -> EpisodeLog:
        """Run one day under `policy` with a hard budget (delivery pauses)."""
        cfg = self.config
        mdp = PacingMDP(horizon=cfg.steps_per_day, budget_total=budget)
        log = EpisodeLog(budget=budget)
        for step in range(cfg.steps_per_day):
            tf = step / cfg.steps_per_day
            mdp.time_fraction = tf
            s_idx = mdp.state_index()
            value_pred, values, market_price = self.sample_market(step)

            if mdp.budget_left <= 0.0:
                mult = 0.0  # delivery paused: budget exhausted (absorbing state)
            else:
                mult = float(policy.multiplier(tf, mdp.budget_fraction_left()))
            bids = mult * value_pred
            won, prices = self.clear_auction(bids, market_price)

            # Hard budget: keep wins in arrival order until the budget is gone.
            if won.any():
                win_idx = np.flatnonzero(won)
                win_prices = prices[win_idx]
                cum = np.cumsum(win_prices)
                affordable = cum <= mdp.budget_left + 1e-12
                kept = win_idx[affordable]
                won = np.zeros_like(won)
                won[kept] = True
                prices = np.where(won, prices, 0.0)

            spend = float(prices.sum())
            value_gained = step_reward(won, values, prices)
            next_tf = (step + 1) / cfg.steps_per_day
            ns_idx, reward, done = mdp.transition(spend, value_gained, next_tf)

            log.states.append(s_idx)
            log.actions.append(nearest_action(mult))
            log.rewards.append(reward)
            log.next_states.append(ns_idx)
            log.dones.append(done)
            log.spend_by_step.append(spend)
            log.value_by_step.append(value_gained)
            log.wins += int(won.sum())
            log.impressions += int(values.size)
            log.spend += spend
            log.value += value_gained
        return log

    def run_days(self, policy: HourlyPolicy, budget: float, n_days: int) -> list[EpisodeLog]:
        return [self.run_episode(policy, budget) for _ in range(n_days)]
