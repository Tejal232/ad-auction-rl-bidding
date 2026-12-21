"""Bid-decision API: schema, budget feasibility enforcement, counters."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from pacing.api import PacingService, create_app
from pacing.api import app as module_app
from pacing.config import Settings


@pytest.fixture()
def client(tmp_path):
    service = PacingService(settings=Settings(model_dir=str(tmp_path / "no-models")))
    return TestClient(create_app(service))


def test_health_endpoint_reports_the_loaded_model_version(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["model_version"] == "v0.1.0-tabular"


def test_bid_is_a_grid_multiplier_applied_to_the_value_estimate(client):
    r = client.post(
        "/v1/bid",
        json={"campaign_id": "c1", "budget": 100, "spent": 10, "step": 1, "horizon": 24, "value_pred": 2.0},
    )
    body = r.json()
    assert body["bid"] == pytest.approx(2.0 * body["multiplier"])
    assert body["multiplier"] > 0


def test_exhausted_budget_pauses_delivery_before_any_model_can_spend(client):
    r = client.post(
        "/v1/bid",
        json={"campaign_id": "c2", "budget": 50, "spent": 50, "step": 5, "horizon": 24, "value_pred": 3.0},
    )
    body = r.json()
    assert body["paused"] is True
    assert body["bid"] == 0.0


def test_state_index_matches_the_mdp_table(client):
    from pacing.mdp import n_states

    r = client.post(
        "/v1/bid",
        json={
            "campaign_id": "c3", "budget": 100, "spent": 50,
            "step": 12, "horizon": 24, "value_pred": 1.0,
        },
    )
    assert 0 <= r.json()["state_index"] < n_states()


def test_metrics_endpoint_counts_requests_and_pauses(client):
    r = client.post(
        "/v1/bid",
        json={"campaign_id": "c4", "budget": 10, "spent": 10, "step": 1, "horizon": 10, "value_pred": 1.0},
    )
    assert r.json()["paused"] is True
    body = client.get("/v1/metrics").json()
    assert body["requests"] >= 1
    assert body["paused"] == 1


def test_module_level_default_app_still_serves_health():
    c = TestClient(module_app)
    assert c.get("/healthz").status_code == 200


def test_invalid_requests_are_rejected(client):
    r = client.post(
        "/v1/bid",
        json={"campaign_id": "c5", "budget": -1, "spent": 0, "step": 0, "horizon": 24, "value_pred": 1},
    )
    assert r.status_code == 422
