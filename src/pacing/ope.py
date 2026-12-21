"""Offline policy evaluation (OPE) with confidence intervals.

Estimators, all computable from logged trajectories alone:

    DM    direct method: discounted model returns sum_t gamma^t *
          sum_a pi(a|s_t) r_hat(s_t, a) on the LOGGED state visitation. It
          ignores state-distribution shift under the target policy; treat it
          as a lower-authority baseline, not the headline number.
    SNIS  self-normalized trajectory importance sampling: sum(w_i R_i)/sum(w_i)
          with w_i = prod_t pi(a_t|s_t)/pi_b(a_t|s_t). Consistent; variance
          explodes over long horizons.
    SNISc SNIS with per-step ratio clipping at `clip` (Swaminathan & Joachims,
          JMLR 2016, counterfactual risk minimization): bounded variance,
          explicit bias-for-variance tradeoff.
    PDISc per-decision IS with step clipping: sum_t gamma^t rho_t r_t where
          rho_t = clip(pi/pi_b, clip). The per-decision (MDP-wise) family of
          Jiang & Li 2016 / Thomas & Brunskill 2016; strictly lower variance
          than trajectory products.
    DR    per-decision doubly robust:
          sum_t gamma^t [ r_hat_t + rho_t (r_t - r_hat_t) ] + model anchor.
          Consistent if EITHER the reward model or the behavior policy is
          right; the residual term keeps the estimate anchored when the model
          is bad.

Confidence intervals: multiplier bootstrap over EPISODES (resampling whole
days preserves within-episode dependence), percentile method. These are
asymptotic intervals, NOT distribution-free; their calibration is verified
against simulator ground truth before any real-log conclusion is drawn
(docs/evaluation-plan.md).

Honest limits: with a 7-action grid and a deterministic target policy, raw IS
weights grow like 7^T over T hours — expect ESS collapse; rely on clipped SNIS,
PDISc and DR, and report ESS next to every estimate.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .data import LoggedData
from .mdp import N_ACTIONS, n_states


@dataclass
class Trajectories:
    """Aligned [N, T] arrays describing logged episodes and policy ratios.

    policy_model_returns: optional [N, T] of sum_a pi(a|s_t) r_hat(s_t, a);
    required only for the DM estimator, zeros stand in when absent.
    """

    step_rewards: np.ndarray  # r_t from the log
    step_ratios: np.ndarray  # pi(a_t|s_t) / pi_b(a_t|s_t)
    model_step_rewards: np.ndarray  # r_hat(s_t, a_t) at LOGGED actions (DR residual)
    policy_model_returns: np.ndarray | None = None  # [N, T] DM term
    gamma: float = 1.0

    def __post_init__(self) -> None:
        shapes = {self.step_rewards.shape, self.step_ratios.shape, self.model_step_rewards.shape}
        if len(shapes) != 1 or len(next(iter(shapes))) != 2:
            raise ValueError("step arrays must be 2-D and share shape [N, T]")
        if self.policy_model_returns is not None and self.policy_model_returns.shape != self.step_rewards.shape:
            raise ValueError("policy_model_returns must share [N, T] shape")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")


def discounted_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """Per-episode discounted return, [N, T] -> [N]."""
    t = np.arange(rewards.shape[1], dtype=float)
    return (rewards * gamma**t).sum(axis=1)


def trajectory_weights(step_ratios: np.ndarray, clip: float | None = None) -> np.ndarray:
    """w_i = prod_t rho_t (optionally with per-step clipping)."""
    ratios = step_ratios if clip is None else np.clip(step_ratios, 0.0, clip)
    return np.prod(ratios, axis=1)


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish ESS: (sum w)^2 / sum w^2. Report next to every IS estimate."""
    w = np.asarray(weights, dtype=float)
    denom = float((w**2).sum())
    return float(w.sum() ** 2 / denom) if denom > 0 else 0.0


def ordinary_is(returns: np.ndarray, weights: np.ndarray) -> float:
    return float(np.mean(weights * returns))


def self_normalized_is(returns: np.ndarray, weights: np.ndarray) -> float:
    denom = float(weights.sum())
    return float(np.dot(weights, returns) / denom) if denom > 0 else 0.0


def _per_decision(step_ratios: np.ndarray, rewards: np.ndarray, gamma: float, clip: float | None) -> np.ndarray:
    ratios = step_ratios if clip is None else np.clip(step_ratios, 0.0, clip)
    t = np.arange(rewards.shape[1], dtype=float)
    return (gamma**t * ratios * rewards).sum(axis=1)


def per_decision_is(trajs: Trajectories, clip: float | None = None) -> np.ndarray:
    """Per-episode PDIS estimate vector."""
    return _per_decision(trajs.step_ratios, trajs.step_rewards, trajs.gamma, clip)


def per_decision_dr(trajs: Trajectories, clip: float | None = None) -> np.ndarray:
    """Per-episode doubly robust estimate vector.

    Anchor = discounted sum of sum_a pi(a|s_t) r_hat(s_t, a) (the model part),
    plus the clipped IS-weighted residual ( r_t - r_hat(s_t, a_t) ). Falls back
    to the logged-action model return when policy_model_returns is absent,
    which is only correct when the target equals the behavior policy.
    """
    anchor_src = trajs.policy_model_returns
    if anchor_src is None:
        anchor_src = trajs.model_step_rewards
    model_part = discounted_returns(anchor_src, trajs.gamma)
    resid = trajs.step_rewards - trajs.model_step_rewards
    return model_part + _per_decision(trajs.step_ratios, resid, trajs.gamma, clip)


def direct_method(trajs: Trajectories) -> np.ndarray:
    if trajs.policy_model_returns is None:
        return discounted_returns(trajs.model_step_rewards, trajs.gamma)
    return discounted_returns(trajs.policy_model_returns, trajs.gamma)


def bootstrap_interval(
    samples: np.ndarray,
    confidence: float = 0.95,
    n_boot: int = 800,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean of per-episode estimates."""
    samples = np.asarray(samples, dtype=float)

    def mean_stat(idx: np.ndarray) -> float:
        return float(samples[idx].mean())

    return bootstrap_statistic(len(samples), mean_stat, confidence, n_boot, seed)


def bootstrap_statistic(
    n: int,
    stat: Callable[[np.ndarray], float],
    confidence: float = 0.95,
    n_boot: int = 800,
    seed: int = 0,
) -> tuple[float, float]:
    """Resample episodes with replacement; percentile CI of an arbitrary statistic."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    rng = np.random.default_rng(seed)
    values = np.fromiter((stat(rng.integers(0, n, n)) for _ in range(n_boot)), dtype=float)
    lo, hi = np.percentile(values, [100 * (1 - confidence) / 2, 100 * (1 + confidence) / 2])
    return float(lo), float(hi)


def fit_tabular_reward_model(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    n_s: int = n_states(),
    n_a: int = N_ACTIONS,
    prior: float = 2.0,
) -> np.ndarray:
    """r_hat(s,a): count-shrunk empirical mean; unvisited pairs fall back to global mean."""
    flat = states.astype(int) * n_a + actions.astype(int)
    sums = np.bincount(flat, weights=rewards.astype(float), minlength=n_s * n_a)
    counts = np.bincount(flat, minlength=n_s * n_a).astype(float)
    global_mean = float(np.mean(rewards)) if len(rewards) else 0.0
    return ((sums + prior * global_mean) / (counts + prior)).reshape(n_s, n_a)


def build_pacing_trajectories(
    logs: LoggedData,
    steps_per_day: int,
    target_probs: np.ndarray,
    behavior_probs: np.ndarray,
    model_rhat: np.ndarray,
    gamma: float = 1.0,
) -> Trajectories:
    """Assemble [N, T] arrays from a flat buffer assuming equal-length episodes."""
    n = len(logs)
    if n % steps_per_day != 0:
        raise ValueError("buffer length must be divisible by steps_per_day")
    shape = (-1, steps_per_day)
    s = logs.states.reshape(shape)
    a = logs.actions.reshape(shape)
    r = logs.rewards.reshape(shape)
    if np.any(behavior_probs[s, a] <= 0):
        raise ValueError("behavior policy assigns zero probability to a logged action")
    ratios = target_probs[s, a] / behavior_probs[s, a]
    dm_terms = (target_probs[s] * model_rhat[s]).sum(axis=-1)
    return Trajectories(
        step_rewards=r,
        step_ratios=ratios,
        model_step_rewards=model_rhat[s, a],
        policy_model_returns=dm_terms,
        gamma=gamma,
    )


def evaluate_policy(
    trajs: Trajectories,
    *,
    clip: float = 2.0,
    confidence: float = 0.95,
    n_boot: int = 800,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """All estimators with bootstrap CIs, plus diagnostics (ESS, weight spread).

    Returns {name: {"point", "lo", "hi"}}; SNIS-family bootstrap re-computes
    the self-normalizing ratio on every resample (it is not a per-episode mean).
    """
    returns = discounted_returns(trajs.step_rewards, trajs.gamma)
    w_raw = trajectory_weights(trajs.step_ratios)
    w_clip = trajectory_weights(trajs.step_ratios, clip=clip)

    def snis_stat(w: np.ndarray) -> Callable[[np.ndarray], float]:
        def stat(idx: np.ndarray) -> float:
            ww = w[idx]
            den = float(ww.sum())
            return float(np.dot(ww, returns[idx]) / den) if den > 0 else 0.0

        return stat

    vec_pdis = per_decision_is(trajs, clip=clip)
    vec_dr = per_decision_dr(trajs, clip=clip)
    vec_dm = direct_method(trajs)

    out: dict[str, dict[str, float]] = {}
    for name, w in (("snis", w_raw), ("snis_clipped", w_clip)):
        stat = snis_stat(w)
        full_idx = np.arange(len(returns))
        lo, hi = bootstrap_statistic(len(returns), stat, confidence, n_boot, seed)
        out[name] = {"point": stat(full_idx), "lo": lo, "hi": hi}
    for name, vec in (("pdis_clipped", vec_pdis), ("dr", vec_dr), ("dm", vec_dm)):
        lo, hi = bootstrap_interval(vec, confidence, n_boot, seed)
        out[name] = {"point": float(np.mean(vec)), "lo": lo, "hi": hi}

    out["diagnostics"] = {
        "ess_raw": effective_sample_size(w_raw),
        "ess_clipped": effective_sample_size(w_clip),
        "n_episodes": float(len(returns)),
        "max_weight": float(w_raw.max()),
        "mean_abs_residual": float(np.mean(np.abs(trajs.step_rewards - trajs.model_step_rewards))),
    }
    return out
