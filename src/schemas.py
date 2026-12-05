"""Pydantic v2 domain schemas with strict financial and risk boundaries."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DayCountConvention(str, Enum):
    """Supported fixed-income day-count conventions."""

    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"
    ACT_ACT = "ACT/ACT"


class CreditRating(str, Enum):
    """Standard corporate credit rating buckets."""

    AAA = "AAA"
    AA = "AA"
    A = "A"
    BBB = "BBB"
    BB = "BB"
    B = "B"
    CCC = "CCC"


class ConfidenceGrade(str, Enum):
    """Desk governance grade derived from interval width, staleness, and OOD score."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"


class BondSpec(BaseModel):
    """Canonical term-sheet and liquidity state of a fixed-income instrument."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    bond_id: str = Field(..., min_length=1, max_length=64)
    issuer: str = Field(default="Corporate Issuer", min_length=1, max_length=128)
    sector: str = Field(default="Industrials", min_length=1, max_length=64)
    rating: CreditRating = Field(default=CreditRating.BBB)
    issue_date: date
    maturity_date: date
    settlement_date: date
    coupon_rate: float = Field(..., ge=0.0, le=0.30, description="Annual coupon rate in decimal (e.g. 0.065)")
    coupon_freq: Literal[0, 1, 2, 4] = Field(default=2, description="Coupons per year; 0 for zero-coupon")
    face_value: float = Field(default=100.0, gt=0.0, le=1e9)
    day_count: DayCountConvention = Field(default=DayCountConvention.ACT_365F)

    # Liquidity & secondary market microstructure observations
    days_since_last_trade: float = Field(default=15.0, ge=0.0, le=3650.0)
    last_trade_spread_bps: float = Field(default=150.0, ge=-100.0, le=5000.0)
    dealer_quote_count: int = Field(default=2, ge=0, le=50)
    quote_dispersion_bps: float = Field(default=12.0, ge=0.0, le=1000.0)
    issue_size_mm: float = Field(default=250.0, gt=0.0, le=50000.0)
    bid_ask_bps: float = Field(default=25.0, ge=0.0, le=1000.0)

    # Qualitative disclosures (covenant summaries, callability, distress notes)
    covenant_text: str = Field(default="", max_length=4000)
    seniority: Literal["senior_secured", "senior_unsecured", "subordinated"] = Field(
        default="senior_unsecured"
    )
    callable_flag: bool = Field(default=False)

    @model_validator(mode="after")
    def validate_dates(self) -> "BondSpec":
        if self.maturity_date <= self.settlement_date:
            raise ValueError("maturity_date must be strictly after settlement_date")
        if self.issue_date > self.settlement_date:
            raise ValueError("issue_date cannot be after settlement_date")
        if self.coupon_freq == 0 and self.coupon_rate > 0.0:
            raise ValueError("Zero-coupon bond (coupon_freq=0) must have coupon_rate=0.0")
        return self


class GeminiCreditSignals(BaseModel):
    """Structured qualitative risk signals extracted from covenant/disclosure text.

    Hard bounds prevent LLM hallucination from corrupting pricing invariants.
    """

    model_config = ConfigDict(extra="ignore")

    covenant_strength_score: float = Field(
        default=0.5, ge=0.0, le=1.0, description="0=covenant-lite/weak, 1=strong investor protections"
    )
    subordination_risk: float = Field(
        default=0.2, ge=0.0, le=1.0, description="0=senior secured, 1=deep structural subordination"
    )
    event_risk_score: float = Field(
        default=0.1, ge=0.0, le=1.0, description="M&A, litigation, refinancing wall, or default risk"
    )
    call_optionality_penalty_bps: float = Field(
        default=0.0, ge=0.0, le=100.0, description="Embedded call/extension spread premium"
    )
    spread_adjustment_bps: float = Field(
        default=0.0, ge=-25.0, le=150.0, description="Bounded qualitative spread adjustment"
    )
    uncertainty_multiplier: float = Field(
        default=1.0, ge=0.75, le=2.5, description="Multiplicative heteroscedastic uncertainty factor"
    )
    key_risk_drivers: List[str] = Field(default_factory=list, max_length=5)
    extraction_source: Literal["gemini_interactions", "gemini_generate_content", "offline_deterministic", "fallback_safe"] = Field(
        default="offline_deterministic"
    )

    @field_validator("key_risk_drivers", mode="before")
    @classmethod
    def sanitize_drivers(cls, v: object) -> List[str]:
        if not isinstance(v, list):
            return []
        return [str(item)[:120] for item in v[:5]]


class ConfidenceInterval(BaseModel):
    """Calibrated confidence band across both spread (bps) and clean price."""

    model_config = ConfigDict(extra="forbid")

    level: float = Field(..., gt=0.0, lt=1.0)
    spread_lower_bps: float
    spread_upper_bps: float
    price_lower: float
    price_upper: float

    @property
    def spread_width_bps(self) -> float:
        return self.spread_upper_bps - self.spread_lower_bps

    @property
    def price_width(self) -> float:
        return self.price_upper - self.price_lower


class ValuationResult(BaseModel):
    """Complete valuation, risk analytics, calibrated intervals, and governance memo."""

    model_config = ConfigDict(extra="forbid")

    bond_id: str
    rating: CreditRating
    sector: str
    days_since_last_trade: float
    benchmark_zero_rate: float = Field(..., description="Continuous/annualized benchmark rate at TTM (decimal)")
    predicted_spread_bps: float
    predicted_yield: float
    clean_price: float
    dirty_price: float
    accrued_interest: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float = Field(..., description="Price change per 1 bp yield move (per 100 face)")
    liquidity_scale: float = Field(..., gt=0.0)
    ood_distance: float = Field(..., ge=0.0)
    confidence_grade: ConfidenceGrade
    intervals: Dict[str, ConfidenceInterval] = Field(
        ..., description="Keyed by level string e.g. '50%', '80%', '90%', '95%'"
    )
    credit_signals: GeminiCreditSignals
    desk_memo: str
    latency_ms: float = Field(..., ge=0.0)
