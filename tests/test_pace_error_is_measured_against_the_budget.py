"""Pace error must be measured against the budget, not against what the day spent.

cumulative_spend_error built its reference ramp with np.linspace(cum[-1]/T, cum[-1], T),
so the target always ended at realized end-of-day spend. Any constant per-step profile
then reproduced its own target exactly and scored 0.0 - at 25% utilization, at 5%, and
(in the explicit cum[-1] == 0 branch) for a day that never delivered an impression.
docs/evaluation-plan.md gates pace at <= 0.05 and README lists it as a primary metric, so
the worst pacer in the fleet passed the shape gate with a perfect score.
"""

from __future__ import annotations

import math

import pytest

from pacing.metrics import cumulative_spend_error, summarize_episode

# The gate as documented (docs/evaluation-plan.md "Pace error ... <= 0.05").
PACE_GATE = 0.05


@pytest.mark.parametrize("utilization", [0.0, 0.05, 0.25, 0.5, 0.75])
def test_under_spending_evenly_is_not_perfect_pacing(utilization: float) -> None:
    """Even spend of a fraction of the budget leaves the ramp below the target by that fraction."""
    steps = [40.0 * utilization / 4] * 4
    err = cumulative_spend_error(steps, budget=40.0)
    assert err > PACE_GATE, f"{utilization:.0%} of budget paced as {err:.4f} (gate {PACE_GATE})"
    # Closed form for a constant profile: RMSE of (u*t/T) vs (t/T) over t = 1..T.
    expected = math.sqrt(sum((utilization * t / 4 - t / 4) ** 2 for t in range(1, 5)) / 4)
    assert err == pytest.approx(expected, rel=1e-12)


def test_a_day_that_delivered_nothing_scores_as_the_worst_pacer_not_the_best() -> None:
    starved = cumulative_spend_error([0.0, 0.0, 0.0, 0.0], budget=40.0)
    front_loaded = cumulative_spend_error([40.0, 0.0, 0.0, 0.0], budget=40.0)
    assert front_loaded > PACE_GATE
    assert starved > front_loaded, (
        f"a day that spent nothing ({starved}) must not pace better than one that "
        f"spent it all by noon ({front_loaded})"
    )
    assert starved == pytest.approx(math.sqrt(sum((t / 4) ** 2 for t in range(1, 5)) / 4))


def test_budget_spent_evenly_is_still_zero_and_the_canary_checks_survive() -> None:
    assert cumulative_spend_error([10.0, 10.0, 10.0, 10.0], budget=40.0) == pytest.approx(0.0, abs=1e-12)
    assert cumulative_spend_error([40.0, 0.0, 0.0, 0.0], budget=40.0) > 0.02


def test_pace_error_grows_monotonically_as_the_day_under_delivers() -> None:
    errs = [cumulative_spend_error([u / 8] * 8, budget=1.0) for u in (1.0, 0.75, 0.5, 0.25, 0.0)]
    assert errs == sorted(errs), errs
    assert len({round(e, 9) for e in errs}) == len(errs), "pace error ignored the spend level"


def test_the_kpi_row_agrees_with_itself_on_a_starved_day() -> None:
    """summarize_episode published utilization 0.25 next to pace_error 0.0."""
    summary = summarize_episode(
        spend_by_step=[2.5, 2.5, 2.5, 2.5],
        spend=10.0,
        value=3.0,
        budget=40.0,
        wins=4,
        impressions=40,
    )
    assert summary["budget_utilization"] == pytest.approx(0.25)
    assert summary["pace_error"] > PACE_GATE, summary


def test_an_overspent_day_is_penalised_too() -> None:
    over = cumulative_spend_error([15.0, 15.0, 15.0, 15.0], budget=40.0)
    even = cumulative_spend_error([10.0, 10.0, 10.0, 10.0], budget=40.0)
    assert over > PACE_GATE and even == pytest.approx(0.0, abs=1e-12)
