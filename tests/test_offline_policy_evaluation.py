"""OPE estimator math on hand-computed chains, CI calibration, and pacing-log checks."""

from __future__ import annotations

import numpy as np
import pytest

from pacing.ope import (
    Trajectories,
    bootstrap_interval,
    build_pacing_trajectories,
    discounted_returns,
    effective_sample_size,
    evaluate_policy,
    fit_tabular_reward_model,
    per_decision_dr,
    self_normalized_is,
    trajectory_weights,
)

# --- hand-computed 2-step chain -------------------------------------------
# pi_b = uniform{0,1}; pi = (0.7, 0.3) then (0.8, 0.2);
# r_t | a ~ N(mu_step[a], 0.5); V*(pi) = (0.7*2.5+0.3*0.5) + (0.8*1.0+0.2*0.25) = 2.75
MU0 = np.array([0.5, 2.5])
MU1 = np.array([0.25, 1.0])
PI = (np.array([0.3, 0.7]), np.array([0.2, 0.8]))
TRUE_V = 2.75


def _chain(seed: int, n: int = 8000, t: int = 2, model_bias: float = 0.0):
    rng = np.random.default_rng(seed)
    actions = rng.integers(0, 2, size=(n, t))
    rewards = np.empty((n, t))
    ratios = np.empty((n, t))
    model = np.empty((n, t))
    for step in range(t):
        mu = MU0 if step == 0 else MU1
        rewards[:, step] = rng.normal(mu[actions[:, step]], 0.5)
        ratios[:, step] = PI[step][actions[:, step]] / 0.5
        model[:, step] = mu[actions[:, step]] + model_bias
    dm_steps = np.array(
        [
            sum(p * m for p, m in zip(pi, mu, strict=True)) + model_bias
            for pi, mu in zip(PI, (MU0, MU1), strict=True)
        ]
    )
    dm = np.tile(dm_steps[:t], (n, 1))
    return Trajectories(step_rewards=rewards, step_ratios=ratios, model_step_rewards=model, policy_model_returns=dm)


def test_self_normalized_estimator_recovers_the_hand_computed_chain_value():
    trajs = _chain(1)
    point = self_normalized_is(
        discounted_returns(trajs.step_rewards, 1.0), trajectory_weights(trajs.step_ratios)
    )
    rep = evaluate_policy(trajs, n_boot=300)
    assert abs(rep["snis"]["point"] - TRUE_V) <= 0.15
    assert abs(point - TRUE_V) <= 0.15


def test_direct_method_is_exact_when_the_reward_model_is_exact():
    rep = evaluate_policy(_chain(2), n_boot=200)
    assert rep["dm"]["point"] == pytest.approx(TRUE_V, abs=1e-9)


def test_dr_uses_the_residual_to_correct_a_biased_model():
    rep = evaluate_policy(_chain(3, model_bias=1.0), n_boot=300)
    assert abs(rep["dr"]["point"] - TRUE_V) < abs(rep["dm"]["point"] - TRUE_V)
    assert abs(rep["dr"]["point"] - TRUE_V) <= 0.35


def test_per_decision_dr_beats_plain_importance_sampling_in_variance():
    trajs = _chain(4)
    w = trajectory_weights(trajs.step_ratios)
    is_vec = w * discounted_returns(trajs.step_rewards, 1.0)
    dr_vec = per_decision_dr(trajs)
    assert dr_vec.var() < is_vec.var()


def test_raw_is_weight_variance_explodes_over_a_long_horizon():
    rng = np.random.default_rng(5)
    n, t = 4000, 16
    ratios = rng.choice([1.8, 0.2], size=(n, t), p=[0.9, 0.1])
    rewards = rng.normal(1.0, 0.5, size=(n, t))
    w_raw = trajectory_weights(ratios)
    w_clip = trajectory_weights(ratios, clip=1.5)
    var_raw = float(np.var(w_raw * rewards.sum(axis=1)))
    var_clip = float(np.var(w_clip * rewards.sum(axis=1)))
    assert var_clip < 0.5 * var_raw
    assert effective_sample_size(w_clip) > effective_sample_size(w_raw)
    assert effective_sample_size(w_raw) <= n


def test_unit_weights_reduce_snis_to_the_plain_sample_mean():
    trajs = _chain(6)
    ones = np.ones(len(trajs.step_rewards))
    returns = discounted_returns(trajs.step_rewards, 1.0)
    assert self_normalized_is(returns, ones) == pytest.approx(returns.mean(), rel=1e-12)


def test_bootstrap_interval_cover_the_true_mean_repeatedly():
    hits = 0
    for i in range(15):
        samples = np.random.default_rng(100 + i).normal(TRUE_V, 1.0, size=1200)
        lo, hi = bootstrap_interval(samples, 0.95, n_boot=400, seed=i)
        hits += lo <= TRUE_V <= hi
    assert hits >= 12  # ~95% nominal, generous binomial floor


def test_evaluate_policy_cis_bracket_their_points_on_pacing_logs(small_logs):
    behavior = small_logs.behavior_probs()
    rhat = fit_tabular_reward_model(small_logs.states, small_logs.actions, small_logs.rewards)
    trajs = build_pacing_trajectories(small_logs, 12, behavior, behavior, rhat)
    rep = evaluate_policy(trajs, n_boot=300)
    for est in ("snis", "snis_clipped", "pdis_clipped", "dr", "dm"):
        r = rep[est]
        assert r["lo"] <= r["point"] <= r["hi"]
    assert rep["diagnostics"]["n_episodes"] == pytest.approx(len(small_logs) / 12)


def test_recovering_the_behavior_policy_gives_ratios_of_one(small_logs):
    behavior = small_logs.behavior_probs()
    rhat = fit_tabular_reward_model(small_logs.states, small_logs.actions, small_logs.rewards)
    trajs = build_pacing_trajectories(small_logs, 12, behavior, behavior, rhat)
    assert np.allclose(trajs.step_ratios, 1.0)
    rep = evaluate_policy(trajs, n_boot=200)
    logged_mean = float(discounted_returns(trajs.step_rewards, 1.0).mean())
    assert rep["snis"]["point"] == pytest.approx(logged_mean, rel=1e-6)
    assert rep["diagnostics"]["ess_raw"] == pytest.approx(len(trajs.step_rewards), rel=1e-6)


def test_build_pacing_trajectories_rejects_ragged_buffers(small_logs):
    behavior = small_logs.behavior_probs()
    rhat = fit_tabular_reward_model(small_logs.states, small_logs.actions, small_logs.rewards)
    with pytest.raises(ValueError):
        build_pacing_trajectories(small_logs, 7, behavior, behavior, rhat)
