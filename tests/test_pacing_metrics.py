"""Pacing-quality metrics: feasibility, efficiency and pace shape."""

from __future__ import annotations

import pytest

from pacing.metrics import (
    budget_utilization,
    cumulative_spend_error,
    overspend,
    summarize_episode,
    value_per_dollar,
)


def test_budget_utilization_is_spend_over_budget():
    assert budget_utilization(40.0, 100.0) == pytest.approx(0.4)


def test_overspend_canary_is_zero_for_feasible_days():
    assert overspend(99.9, 100.0) == 0.0
    assert overspend(120.0, 100.0) == pytest.approx(20.0)


def test_value_per_dollar_guarded_on_zero_spend():
    assert value_per_dollar(10.0, 0.0) == 0.0
    assert value_per_dollar(10.0, 5.0) == pytest.approx(2.0)


def test_even_pacing_scores_zero_and_front_loading_scores_high():
    even = cumulative_spend_error([10.0, 10.0, 10.0, 10.0], budget=40.0)
    front = cumulative_spend_error([40.0, 0.0, 0.0, 0.0], budget=40.0)
    assert even == pytest.approx(0.0, abs=1e-12)
    assert front > 0.02


def test_summarize_episode_reports_all_pacing_kpis():
    summary = summarize_episode(
        spend_by_step=[40.0, 0.0, 0.0, 0.0],
        spend=40.0,
        value=55.0,
        budget=100.0,
        wins=12,
        impressions=50,
    )
    assert summary["budget_utilization"] == pytest.approx(0.4)
    assert summary["overspend"] == 0.0
    assert summary["value_per_dollar"] == pytest.approx(1.375)
    assert summary["win_rate"] == pytest.approx(0.24)
    assert summary["pace_error"] > 0.0
