"""Second-price mechanics, determinism and hard-budget enforcement of the simulator."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import SMALL_BUDGET, make_small_sim

from pacing.policies import UniformPacing
from pacing.simulator import AuctionConfig, SecondPriceSimulator


def test_winner_pays_the_market_clearing_second_price():
    sim = make_small_sim()
    won, prices = sim.clear_auction(np.array([2.0]), np.array([1.3]))
    assert won[0]
    assert prices[0] == pytest.approx(1.3)


def test_losing_bid_is_never_charged():
    sim = make_small_sim()
    won, prices = sim.clear_auction(np.array([0.9]), np.array([1.3]))
    assert not won[0]
    assert prices[0] == 0.0


def test_reserve_price_floors_the_charge():
    sim = SecondPriceSimulator(AuctionConfig(steps_per_day=12, reserve_price=1.0, traffic_curve=tuple([1.0] * 12)))
    won, prices = sim.clear_auction(np.array([2.0, 0.8]), np.array([0.4, 0.4]))
    assert list(won) == [True, False]
    assert prices[0] == pytest.approx(1.0)


def test_two_runs_with_the_same_seed_produce_identical_days():
    a = make_small_sim(seed=1).run_episode(UniformPacing(0.8), SMALL_BUDGET)
    b = make_small_sim(seed=1).run_episode(UniformPacing(0.8), SMALL_BUDGET)
    assert a.spend == pytest.approx(b.spend)
    assert a.value == pytest.approx(b.value)
    assert a.rewards == b.rewards


def test_hard_budget_caps_daily_spend_even_for_aggressive_bidding():
    sim = make_small_sim(seed=3)
    log = sim.run_episode(UniformPacing(1.75), budget=SMALL_BUDGET)
    assert log.spend <= SMALL_BUDGET + 1e-9
    assert log.spend > 0  # the market is not empty


def test_aggressive_uniform_pacing_drains_a_tight_budget_before_evening():
    sim = make_small_sim(seed=7)
    log = sim.run_episode(UniformPacing(1.75), budget=12.0)
    first_half = sum(log.spend_by_step[: len(log.spend_by_step) // 2])
    assert first_half >= log.spend - 1e-9  # the whole budget is gone by midday
