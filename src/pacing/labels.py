"""Value attribution: turning delayed, sparse conversions into per-impression labels.

Labeling plan implemented here (full plan in README):
    label(impression) = sum of conversion payouts attributed to it,
    where attribution is last-click within a `window`-step delay
    (conversion_ts - impression_ts <= window). Conversions outside the window
    or without a preceding impression are dropped and counted; they are a
    known, measured label noise source, not silently ignored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def attribute_conversion_values(
    impressions: pd.DataFrame,
    conversions: pd.DataFrame,
    *,
    window: int = 6,
    credit: str = "last",
) -> pd.DataFrame:
    """Attribute conversion payouts to won impressions by time-window matching.

    Parameters
    ----------
    impressions : columns [impression_id, ts]
        Won impressions in arrival (ts) order.
    conversions : columns [conversion_id, ts, payout]
        Conversions with monetary payout.
    window : max delay (same units as ts) for an impression to receive credit.
    credit : "last" (last impression before the conversion) or "first"
        (first impression inside the window).

    Returns
    -------
    DataFrame [impression_id, ts, attributed_value] sorted by ts.
    """
    if credit not in ("last", "first"):
        raise ValueError("credit must be 'last' or 'first'")
    imp = impressions.sort_values("ts").reset_index(drop=True)
    conv = conversions.dropna(subset=["payout"]).sort_values("ts")
    imp_ts = imp["ts"].to_numpy(dtype=float)
    conv_ts = conv["ts"].to_numpy(dtype=float)
    payouts = conv["payout"].to_numpy(dtype=float)

    attributed = np.zeros(len(imp), dtype=float)
    n_unmatched = 0
    if conv_ts.size and imp_ts.size:
        if credit == "last":
            idx = np.searchsorted(imp_ts, conv_ts, side="right") - 1
            delay = conv_ts - np.take(imp_ts, idx, mode="clip")
            valid = (idx >= 0) & (delay <= window)
            target = idx[valid]
        else:  # "first": earliest impression with ts >= conv_ts - window
            lo = np.searchsorted(imp_ts, conv_ts - window, side="left")
            hi = np.searchsorted(imp_ts, conv_ts, side="right")
            valid = lo < hi
            target = lo[valid]
        attributed_target = target.astype(int)
        np.add.at(attributed, attributed_target, payouts[valid])
        n_unmatched = int(conv_ts.size - valid.sum())

    out = imp.copy()
    out["attributed_value"] = attributed
    out.attrs["n_unattributed_conversions"] = n_unmatched
    return out
