"""The IS denominator must be the policy that generated the reweighted buffer.

`cmd_ope` estimated `behavior` from the RandomPolicy training dump while
reweighting a UniformPacing buffer, so every ratio was target/unrelated. The
self-normalizing case - target *is* the data-generating policy, where the IS
weight is 1 by construction - printed pdis_clipped 351.565 [331.502, 372.953]
against a simulator ground truth of 187.86, and the ESS gate read a healthy
12/12 because it is computed from the same wrong behaviour. Every existing test
builds trajectories from one buffer (`behavior = small_logs.behavior_probs()`),
so the mix never appeared.
"""

from __future__ import annotations

import numpy as np
import pytest

from pacing.cli import cmd_ope
from pacing.config import Settings
from pacing.data import collect_logged_data
from pacing.mdp import N_ACTIONS, n_states
from pacing.ope import (
    build_pacing_trajectories,
    discounted_returns,
    evaluate_policy,
    fit_tabular_reward_model,
)
from pacing.policies import RandomPolicy, UniformPacing
from pacing.simulator import AuctionConfig, SecondPriceSimulator

CFG = AuctionConfig(steps_per_day=12, impressions_per_step=12.0, traffic_curve=tuple([1.0] * 12))
BUDGET = 40.0


def _buffer(seed: int, policy) -> np.ndarray:
    return collect_logged_data(SecondPriceSimulator(CFG, seed=seed), policy,
                               budget=BUDGET, n_days=48)


def test_a_matched_behaviour_recovers_the_buffer_it_reweights():
    held = _buffer(7, UniformPacing(1.0))
    unrelated = _buffer(11, RandomPolicy(seed=3))
    rhat = fit_tabular_reward_model(held.states, held.actions, held.rewards)
    target = held.behavior_probs()  # target == generating policy: ratios must be 1
    logged_mean = float(discounted_returns(
        held.rewards.reshape(-1, 12), 1.0).mean())

    good = evaluate_policy(build_pacing_trajectories(held, 12, target, target, rhat),
                           clip=2.0, n_boot=200)
    bad = evaluate_policy(build_pacing_trajectories(held, 12, target,
                                                    unrelated.behavior_probs(), rhat),
                          clip=2.0, n_boot=200)

    assert good["pdis_clipped"]["point"] == pytest.approx(logged_mean, rel=1e-6)
    assert bad["pdis_clipped"]["point"] > 1.4 * logged_mean
    # the mismatched run still looks healthy to the ESS gate, which is the trap
    assert bad["diagnostics"]["ess_clipped"] > 0.2 * bad["diagnostics"]["n_episodes"]


def test_cli_ope_estimates_behaviour_from_the_held_buffer(monkeypatch):
    settings = Settings(seed=1)
    steps = settings.hours_per_day
    logs = _buffer(3, RandomPolicy(seed=3))
    # exactly the buffer cmd_ope builds internally, so the arrays can be compared
    held = collect_logged_data(
        SecondPriceSimulator(AuctionConfig(steps_per_day=steps), seed=settings.seed + 1000),
        UniformPacing(1.0), budget=BUDGET, n_days=2)
    expected = held.behavior_probs()

    seen: list[np.ndarray] = []
    real = build_pacing_trajectories

    def record(_logs, _steps, _target, behavior, _rhat, **kw):
        seen.append(behavior)
        return real(_logs, _steps, _target, behavior, _rhat, **kw)

    monkeypatch.setattr("pacing.cli.build_pacing_trajectories", record)
    cmd_ope(settings, logs, np.zeros((n_states(), N_ACTIONS)), BUDGET, days=2)

    assert seen, "cmd_ope never reached the estimator"
    wrong = logs.behavior_probs()
    for behavior in seen:
        assert np.array_equal(behavior, expected)
        assert not np.array_equal(behavior, wrong)
