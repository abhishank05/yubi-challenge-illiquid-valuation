"""Multi-regime illiquid fixed-income market generator with fat-tailed heteroscedastic noise."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import List, Tuple

import numpy as np

from src.pricing.bond_math import price_bond_from_yield, year_fraction
from src.pricing.yield_curve import YieldCurve
from src.schemas import BondSpec, CreditRating, DayCountConvention

RATING_BASE_SPREAD_BPS = {
    CreditRating.AAA: 42.0,
    CreditRating.AA: 72.0,
    CreditRating.A: 112.0,
    CreditRating.BBB: 178.0,
    CreditRating.BB: 325.0,
    CreditRating.B: 515.0,
    CreditRating.CCC: 880.0,
}

RATING_BASE_SIGMA_BPS = {
    CreditRating.AAA: 6.0,
    CreditRating.AA: 9.0,
    CreditRating.A: 13.0,
    CreditRating.BBB: 20.0,
    CreditRating.BB: 34.0,
    CreditRating.B: 52.0,
    CreditRating.CCC: 88.0,
}

SECTOR_PREMIUM_BPS = {
    "Utilities": -8.0,
    "Healthcare": 4.0,
    "Industrials": 12.0,
    "Technology": 8.0,
    "Financials": 16.0,
    "Telecom": 18.0,
    "Energy": 28.0,
    "RealEstate": 36.0,
}

_COVENANT_TEMPLATES = [
    (
        "First-lien secured by pledged operating assets with maintenance covenant and leverage cap.",
        -16.0,
        0.92,
    ),
    (
        "Senior pari-passu notes featuring negative pledge and change of control put option.",
        -8.0,
        0.96,
    ),
    (
        "Standard institutional private placement indenture with semi-annual reporting.",
        0.0,
        1.00,
    ),
    (
        "Covenant-lite structure with EBITDA add-back carve-out and restricted subsidiary leakage.",
        22.0,
        1.18,
    ),
    (
        "Holding company structural subordination with optional PIK deferral toggle.",
        42.0,
        1.32,
    ),
    (
        "Near-term refinancing wall amid regulatory probe and active forbearance negotiations.",
        72.0,
        1.55,
    ),
]


@dataclass(frozen=True)
class SimulatedBondObservation:
    """Ground-truth labeled observation for training, calibration, and out-of-sample testing."""

    bond: BondSpec
    true_spread_bps: float
    true_ytm: float
    true_clean_price: float
    true_dirty_price: float
    oracle_sigma_bps: float


def generate_market_dataset(
    n_samples: int,
    curve: YieldCurve,
    seed: int = 42,
    settlement_date: date = date(2026, 6, 15),
) -> List[SimulatedBondObservation]:
    """Simulate a realistic cross-section of liquid, semi-liquid, and stale illiquid bonds."""
    rng = np.random.default_rng(seed)

    ratings = list(CreditRating)
    rating_probs = np.array([0.07, 0.12, 0.20, 0.27, 0.17, 0.11, 0.06])
    sectors = list(SECTOR_PREMIUM_BPS.keys())
    day_counts = list(DayCountConvention)

    observations: List[SimulatedBondObservation] = []

    for idx in range(n_samples):
        rating: CreditRating = ratings[int(rng.choice(len(ratings), p=rating_probs))]
        sector: str = sectors[int(rng.integers(0, len(sectors)))]
        day_count: DayCountConvention = day_counts[int(rng.integers(0, len(day_counts)))]

        # Tenor & seasoning
        ttm_years = float(np.clip(rng.lognormal(mean=1.45, sigma=0.55), 0.75, 22.0))
        seasoning_years = float(rng.uniform(0.25, 4.5))
        issue_date = settlement_date - timedelta(days=int(round(seasoning_years * 365)))
        maturity_date = settlement_date + timedelta(days=int(round(ttm_years * 365)))

        is_zero = bool(rng.random() < 0.08)
        coupon_freq = 0 if is_zero else int(rng.choice([1, 2, 4], p=[0.18, 0.72, 0.10]))

        # Liquidity regime: 25% active, 35% semi-liquid, 25% illiquid, 15% deeply stale
        regime = rng.choice(["active", "semi_liquid", "illiquid", "stale"], p=[0.25, 0.35, 0.25, 0.15])
        if regime == "active":
            days_stale = float(rng.uniform(0.0, 5.0))
            quote_count = int(rng.integers(4, 10))
            quote_disp = float(rng.uniform(2.0, 10.0))
            issue_size = float(rng.uniform(350.0, 1500.0))
            bid_ask = float(rng.uniform(5.0, 18.0))
        elif regime == "semi_liquid":
            days_stale = float(rng.uniform(5.0, 45.0))
            quote_count = int(rng.integers(2, 5))
            quote_disp = float(rng.uniform(8.0, 26.0))
            issue_size = float(rng.uniform(150.0, 600.0))
            bid_ask = float(rng.uniform(15.0, 45.0))
        elif regime == "illiquid":
            days_stale = float(rng.uniform(45.0, 180.0))
            quote_count = int(rng.integers(1, 3))
            quote_disp = float(rng.uniform(20.0, 65.0))
            issue_size = float(rng.uniform(40.0, 220.0))
            bid_ask = float(rng.uniform(35.0, 95.0))
        else:
            days_stale = float(rng.uniform(180.0, 420.0))
            quote_count = int(rng.choice([0, 1], p=[0.6, 0.4]))
            quote_disp = float(rng.uniform(45.0, 130.0))
            issue_size = float(rng.uniform(15.0, 120.0))
            bid_ask = float(rng.uniform(75.0, 180.0))

        # Seniority correlated with rating
        if rating in (CreditRating.AAA, CreditRating.AA, CreditRating.A):
            seniority = str(rng.choice(["senior_secured", "senior_unsecured", "subordinated"], p=[0.20, 0.68, 0.12]))
        else:
            seniority = str(rng.choice(["senior_secured", "senior_unsecured", "subordinated"], p=[0.30, 0.45, 0.25]))

        callable_flag = bool(rng.random() < (0.45 if rating in (CreditRating.BB, CreditRating.B, CreditRating.CCC) else 0.20))

        # Select qualitative covenant template correlated with credit quality
        if rating in (CreditRating.AAA, CreditRating.AA, CreditRating.A):
            tpl_idx = int(rng.choice([0, 1, 2, 3], p=[0.25, 0.35, 0.30, 0.10]))
        elif rating == CreditRating.BBB:
            tpl_idx = int(rng.choice([0, 1, 2, 3, 4], p=[0.18, 0.25, 0.30, 0.19, 0.08]))
        else:
            tpl_idx = int(rng.choice([0, 2, 3, 4, 5], p=[0.14, 0.16, 0.28, 0.24, 0.18]))

        cov_text, cov_spread_eff, cov_sigma_mult = _COVENANT_TEMPLATES[tpl_idx]
        if callable_flag and "callable" not in cov_text.lower():
            cov_text = f"{cov_text} Issuer holds optional par call after 2 years."

        # Construct structural fair spread (bps)
        base_spread = RATING_BASE_SPREAD_BPS[rating]
        sector_prem = SECTOR_PREMIUM_BPS[sector]
        term_slope = 8.5 * np.log1p(ttm_years) if rating in (CreditRating.AAA, CreditRating.AA, CreditRating.A, CreditRating.BBB) else -12.0 * np.exp(-0.35 * ttm_years)
        size_illiq = 48.0 * np.exp(-issue_size / 120.0)
        sen_eff = {"senior_secured": -14.0, "senior_unsecured": 0.0, "subordinated": 34.0}[seniority]
        call_eff = 14.0 if callable_flag else 0.0

        structural_spread = (
            base_spread
            + sector_prem
            + term_slope
            + size_illiq
            + sen_eff
            + call_eff
            + cov_spread_eff
        )

        # Heteroscedastic Student-t fat-tailed market noise
        base_sigma = RATING_BASE_SIGMA_BPS[rating]
        staleness_factor = 1.0 + 0.085 * np.sqrt(days_stale)
        dispersion_factor = 1.0 + 0.008 * quote_disp
        quote_scarcity = 1.0 + 0.18 * max(0, 3 - quote_count)
        sigma_bps = base_sigma * staleness_factor * dispersion_factor * quote_scarcity * cov_sigma_mult

        # Student-t with df=5 scaled to unit variance: sqrt((df-2)/df) = sqrt(3/5)
        t_shock = float(rng.standard_t(df=5) * np.sqrt(3.0 / 5.0))
        true_spread_bps = float(np.clip(structural_spread + sigma_bps * t_shock, 10.0, 2500.0))

        # Historical stale trade spread = true spread + stale drift proportional to sqrt(days_stale)
        stale_drift_sigma = 4.0 + 2.8 * np.sqrt(days_stale) + 0.04 * base_spread * np.sqrt(days_stale / 30.0)
        last_trade_spread = float(
            np.clip(true_spread_bps + rng.normal(0.0, stale_drift_sigma), 5.0, 3000.0)
        )

        # Coupon set reasonably near par-ish yield at issuance
        rf = curve.zero_rate(ttm_years)
        if is_zero:
            coupon_rate = 0.0
        else:
            coupon_rate = float(np.clip(round((rf + structural_spread / 10_000.0 + rng.uniform(-0.012, 0.012)) * 8.0) / 8.0, 0.015, 0.16))

        bond = BondSpec(
            bond_id=f"YUBI-{seed}-{idx:05d}",
            issuer=f"{sector} Corp {idx % 97:02d}",
            sector=sector,
            rating=rating,
            issue_date=issue_date,
            maturity_date=maturity_date,
            settlement_date=settlement_date,
            coupon_rate=coupon_rate,
            coupon_freq=coupon_freq,  # type: ignore[arg-type]
            face_value=100.0,
            day_count=day_count,
            days_since_last_trade=round(days_stale, 2),
            last_trade_spread_bps=round(last_trade_spread, 2),
            dealer_quote_count=quote_count,
            quote_dispersion_bps=round(quote_disp, 2),
            issue_size_mm=round(issue_size, 2),
            bid_ask_bps=round(bid_ask, 2),
            covenant_text=cov_text,
            seniority=seniority,  # type: ignore[arg-type]
            callable_flag=callable_flag,
        )

        actual_ttm = year_fraction(bond.settlement_date, bond.maturity_date, bond.day_count)
        rf_actual = curve.zero_rate(actual_ttm)
        true_ytm = rf_actual + true_spread_bps / 10_000.0
        analytics = price_bond_from_yield(bond, true_ytm)

        observations.append(
            SimulatedBondObservation(
                bond=bond,
                true_spread_bps=true_spread_bps,
                true_ytm=true_ytm,
                true_clean_price=analytics.clean_price,
                true_dirty_price=analytics.dirty_price,
                oracle_sigma_bps=float(sigma_bps),
            )
        )

    return observations
