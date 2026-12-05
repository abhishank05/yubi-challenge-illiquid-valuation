"""Thread-safe FastAPI microservice for real-time illiquid bond valuation."""

from __future__ import annotations

import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.data.market_simulator import generate_market_dataset
from src.llm.gemini_extractor import GeminiCreditExtractor
from src.models.cqr_pricer import IlliquidBondCQRPricer
from src.pricing.yield_curve import NSSParams, YieldCurve
from src.schemas import BondSpec, ValuationResult


class ValuateRequest(BaseModel):
    bond: BondSpec
    curve_shift_bps: float = Field(default=0.0, ge=-500.0, le=500.0)


class BatchValuateRequest(BaseModel):
    bonds: List[BondSpec] = Field(..., min_length=1, max_length=2000)
    curve_shift_bps: float = Field(default=0.0, ge=-500.0, le=500.0)


class BatchValuateResponse(BaseModel):
    count: int
    results: List[ValuationResult]


def create_app(
    pricer: Optional[IlliquidBondCQRPricer] = None,
    base_curve: Optional[YieldCurve] = None,
) -> FastAPI:
    """Construct the FastAPI valuation service, training a default pricer if none provided."""
    app = FastAPI(
        title="Yubi Illiquid Asset Valuation & LW-CQR Engine",
        version="1.0.0",
        description="Deterministic bond math + Gemini qualitative signals + LW-CQR confidence calibration.",
    )

    curve = base_curve or YieldCurve(NSSParams())
    if pricer is None:
        offline = not bool(os.getenv("GEMINI_API_KEY", "").strip())
        extractor = GeminiCreditExtractor(offline=offline)
        trained_pricer = IlliquidBondCQRPricer(extractor=extractor)
        train_obs = generate_market_dataset(n_samples=800, curve=curve, seed=101)
        cal_obs = generate_market_dataset(n_samples=300, curve=curve, seed=202)
        trained_pricer.fit(train_obs, cal_obs, curve)
        pricer = trained_pricer

    app.state.pricer = pricer
    app.state.curve = curve

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "model": pricer.extractor.model,
            "mode": "offline" if pricer.extractor.offline else "live_gemini",
        }

    @app.post("/v1/valuate", response_model=ValuationResult)
    def valuate_single(req: ValuateRequest) -> ValuationResult:
        try:
            active_curve = app.state.curve.shock(req.curve_shift_bps) if req.curve_shift_bps != 0.0 else app.state.curve
            return app.state.pricer.valuate_bond(req.bond, active_curve)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/valuate/batch", response_model=BatchValuateResponse)
    def valuate_batch(req: BatchValuateRequest) -> BatchValuateResponse:
        try:
            active_curve = app.state.curve.shock(req.curve_shift_bps) if req.curve_shift_bps != 0.0 else app.state.curve
            results = app.state.pricer.predict_batch(req.bonds, active_curve)
            return BatchValuateResponse(count=len(results), results=results)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app
