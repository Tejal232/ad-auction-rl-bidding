"""Conversion-to-impression value attribution (labeling plan mechanism)."""

from __future__ import annotations

import pandas as pd
import pytest

from pacing.labels import attribute_conversion_values

IMPRESSIONS = pd.DataFrame({"impression_id": ["i0", "i1", "i2", "i3"], "ts": [0, 2, 5, 9]})


def test_last_click_within_window_gets_the_credit():
    conv = pd.DataFrame({"conversion_id": ["c1"], "ts": [6], "payout": [10.0]})
    out = attribute_conversion_values(IMPRESSIONS, conv, window=4)
    assert out["attributed_value"].tolist() == [0.0, 0.0, 10.0, 0.0]


def test_conversions_outside_the_window_are_dropped_and_counted():
    conv = pd.DataFrame({"conversion_id": ["c1"], "ts": [100], "payout": [10.0]})
    out = attribute_conversion_values(IMPRESSIONS, conv, window=4)
    assert out["attributed_value"].sum() == 0.0
    assert out.attrs["n_unattributed_conversions"] == 1


def test_conversion_before_any_impression_is_unattributable():
    conv = pd.DataFrame({"conversion_id": ["c1"], "ts": [-1], "payout": [10.0]})
    out = attribute_conversion_values(IMPRESSIONS, conv, window=4)
    assert out.attrs["n_unattributed_conversions"] == 1


def test_first_click_credit_routes_to_the_earliest_impression_in_window():
    conv = pd.DataFrame({"conversion_id": ["c1"], "ts": [6], "payout": [10.0]})
    out = attribute_conversion_values(IMPRESSIONS, conv, window=10, credit="first")
    assert out["attributed_value"].tolist() == [10.0, 0.0, 0.0, 0.0]


def test_two_conversions_split_across_the_impressions_that_earned_them():
    conv = pd.DataFrame(
        {"conversion_id": ["c1", "c2"], "ts": [6, 11], "payout": [10.0, 4.0]}
    )
    out = attribute_conversion_values(IMPRESSIONS, conv, window=4)
    assert out["attributed_value"].sum() == pytest.approx(14.0)
    assert out.loc[out["impression_id"] == "i2", "attributed_value"].item() == 10.0
    assert out.loc[out["impression_id"] == "i3", "attributed_value"].item() == 4.0
