"""FastAPI bid-decision service.

Offline mode: the Q table (tabular CQL) is loaded from models/q_table.npz if
present; otherwise the per-campaign Lagrangian dual controller serves bids.
Budget feasibility is enforced HERE, not by the model: spent >= budget pauses
delivery regardless of what any policy proposes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .config import Settings
from .mdp import state_index
from .policies import LagrangianPacing, QTablePolicy


class BidRequest(BaseModel):
    campaign_id: str = Field(min_length=1)
    budget: float = Field(gt=0)
    spent: float = Field(ge=0)
    step: int = Field(ge=0, description="hour index of the day")
    horizon: int = Field(gt=0)
    value_pred: float = Field(ge=0, description="attributed value estimate for this impression")


class BidResponse(BaseModel):
    bid: float
    multiplier: float
    state_index: int
    paused: bool
    model_version: str


class PacingService:
    def __init__(self, settings: Settings | None = None, q_table: np.ndarray | None = None) -> None:
        self.settings = settings if settings is not None else Settings.from_env()
        self.q_table = q_table
        if q_table is None:
            candidate = Path(self.settings.model_dir) / "q_table.npz"
            if candidate.exists():
                with np.load(candidate) as arr:
                    self.q_table = arr["q"]
        self._duals: dict[str, LagrangianPacing] = {}
        self.n_requests = 0
        self.n_paused = 0

    def decide(self, req: BidRequest) -> BidResponse:
        self.n_requests += 1
        time_fraction = min(1.0, req.step / req.horizon)
        budget_fraction_left = max(0.0, 1.0 - req.spent / req.budget)

        if budget_fraction_left <= 0.0:
            self.n_paused += 1
            multiplier = 0.0
        elif self.q_table is not None:
            multiplier = QTablePolicy(self.q_table).multiplier(time_fraction, budget_fraction_left)
        else:
            dual = self._duals.setdefault(req.campaign_id, LagrangianPacing(lr=0.5))
            dual.update(spend_ratio=req.spent / req.budget, plan_ratio=time_fraction)
            multiplier = dual.multiplier(time_fraction, budget_fraction_left)

        return BidResponse(
            bid=round(req.value_pred * multiplier, 6),
            multiplier=round(multiplier, 6),
            state_index=state_index(time_fraction, budget_fraction_left),
            paused=multiplier == 0.0,
            model_version=self.settings.model_version,
        )


def create_app(service: PacingService | None = None) -> FastAPI:
    svc = service if service is not None else PacingService()
    app = FastAPI(title="Offline RL budget pacing", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "model_version": svc.settings.model_version}

    @app.post("/v1/bid", response_model=BidResponse)
    def bid(req: BidRequest) -> BidResponse:
        return svc.decide(req)

    @app.get("/v1/metrics")
    def metrics() -> dict[str, float | str]:
        return {
            "requests": svc.n_requests,
            "paused": svc.n_paused,
            "pause_rate": svc.n_paused / svc.n_requests if svc.n_requests else 0.0,
            "model_version": svc.settings.model_version,
        }

    return app


app = create_app()
