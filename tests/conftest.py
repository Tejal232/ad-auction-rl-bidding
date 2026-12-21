"""Shared fixtures: small deterministic market and a logged random-behavior buffer."""

from __future__ import annotations

import pytest

from pacing.data import LoggedData, collect_logged_data
from pacing.policies import RandomPolicy
from pacing.simulator import AuctionConfig, SecondPriceSimulator

SMALL_CONFIG = AuctionConfig(steps_per_day=12, impressions_per_step=12.0, traffic_curve=tuple([1.0] * 12))
SMALL_BUDGET = 40.0


def make_small_sim(seed: int = 42) -> SecondPriceSimulator:
    return SecondPriceSimulator(SMALL_CONFIG, seed=seed)


@pytest.fixture(scope="session")
def small_logs() -> LoggedData:
    """80 days x 12 hours under the uniform-random behavior policy (session cache)."""
    sim = SecondPriceSimulator(SMALL_CONFIG, seed=5)
    return collect_logged_data(sim, RandomPolicy(seed=3), budget=SMALL_BUDGET, n_days=80)
