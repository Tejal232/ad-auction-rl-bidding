"""``steps_per_day`` / ``PACING_HOURS_PER_DAY`` is a supported knob, not a crash.

The shipped ``AuctionConfig`` paired a free ``steps_per_day`` with a fixed 24-point
diurnal traffic curve, and ``SecondPriceSimulator`` rejected any mismatch. Every value
of the validated 1-48 ``hours_per_day`` setting except 24 therefore died in the first
constructor of ``pacing.cli``. The curve is now resampled to the cadence, so the
decision frequency can change without changing demand per unit of wall-clock time.
"""

from __future__ import annotations

import numpy as np
import pytest

from pacing.config import Settings
from pacing.simulator import AuctionConfig, SecondPriceSimulator

PUBLISHED_24H = (
    0.5, 0.4, 0.3, 0.3, 0.4, 0.6, 0.9, 1.2, 1.4, 1.4, 1.3, 1.2,
    1.1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.5, 1.3, 1.1, 0.9, 0.7, 0.6,
)


@pytest.mark.parametrize("steps", [1, 3, 6, 12, 24, 36, 48])
def test_every_supported_cadence_builds_a_curve_of_its_own_length(steps: int) -> None:
    cfg = AuctionConfig(steps_per_day=steps)
    assert len(cfg.traffic_curve) == steps
    assert all(np.isfinite(cfg.traffic_curve))
    SecondPriceSimulator(cfg, seed=0)


def test_the_default_cadence_still_ships_the_published_hourly_curve() -> None:
    assert AuctionConfig().traffic_curve == PUBLISHED_24H
    assert PUBLISHED_24H.index(max(PUBLISHED_24H)) == 17


def test_resampling_keeps_the_demand_rate_and_the_evening_peak() -> None:
    hourly = AuctionConfig(steps_per_day=48).traffic_curve
    assert np.mean(hourly) == pytest.approx(np.mean(PUBLISHED_24H), rel=1e-3)
    assert hourly.index(max(hourly)) in (34, 35)
    assert min(hourly) < 0.5 * max(hourly)


def test_an_explicit_curve_still_has_to_match_the_cadence() -> None:
    with pytest.raises(ValueError, match="steps_per_day"):
        AuctionConfig(steps_per_day=12, traffic_curve=PUBLISHED_24H)


def test_cli_hours_per_day_reaches_the_simulator_config(monkeypatch, tmp_path) -> None:
    from pacing import cli

    built: list[AuctionConfig] = []
    real = cli.SecondPriceSimulator

    class Spy(real):
        def __init__(self, config: AuctionConfig | None = None, seed: int = 0) -> None:
            if config is not None:
                built.append(config)
            super().__init__(config, seed=seed)

    monkeypatch.setattr(cli, "SecondPriceSimulator", Spy)
    settings = Settings(hours_per_day=12, data_dir=str(tmp_path), model_dir=str(tmp_path))
    logs = cli.cmd_simulate(settings, days=3, budget=60.0)

    assert built and all(c.steps_per_day == 12 for c in built)
    assert all(len(c.traffic_curve) == 12 for c in built)
    assert len(logs) == 3 * 12
