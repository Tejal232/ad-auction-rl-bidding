"""Pacing-quality metrics: budget feasibility, efficiency and pace shape."""

from __future__ import annotations

import numpy as np


def budget_utilization(spend: float, budget: float) -> float:
    return float(spend / budget)


def overspend(spend: float, budget: float) -> float:
    """Hard-constraint violation; must be exactly 0 by construction, tracked as a canary."""
    return float(max(0.0, spend - budget))


def value_per_dollar(value: float, spend: float) -> float:
    if spend <= 0:
        return 0.0
    return float(value / spend)


def cumulative_spend_error(spend_by_step: list[float] | np.ndarray, budget: float) -> float:
    """RMSE between realized and uniform cumulative spend curves (pace error).

    0 == the budget was spent evenly across the day; large values flag front-loading
    (budget gone by noon), stuttering delivery, or an under-spending pacer.

    The reference ramp ends at the *budget*, not at realized spend. Anchoring it to
    realized spend scores any constant-spend profile as 0.0 - including a day that
    delivered nothing - which makes the <= 0.05 gate in docs/evaluation-plan.md
    satisfiable by a policy that never bid.
    """
    spend = np.asarray(spend_by_step, dtype=float)
    if spend.size == 0 or budget <= 0:
        raise ValueError("need non-empty spend and positive budget")
    cum = np.cumsum(spend) / budget
    target = np.arange(1, cum.size + 1, dtype=float) / cum.size
    return float(np.sqrt(np.mean((cum - target) ** 2)))


def summarize_episode(
    *,
    spend_by_step: list[float],
    spend: float,
    value: float,
    budget: float,
    wins: int,
    impressions: int,
) -> dict[str, float]:
    return {
        "spend": float(spend),
        "value": float(value),
        "budget_utilization": budget_utilization(spend, budget),
        "overspend": overspend(spend, budget),
        "value_per_dollar": value_per_dollar(value, spend),
        "win_rate": float(wins / impressions) if impressions else 0.0,
        "pace_error": cumulative_spend_error(spend_by_step, budget),
    }
