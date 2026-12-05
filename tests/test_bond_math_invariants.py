"""Unit and invariant tests for deterministic bond pricing, day-counts, and NSS yield curve."""

from __future__ import annotations

from datetime import date

import pytest

from src.pricing.bond_math import (
    price_bond_from_yield,
    year_fraction,
    yield_to_maturity,
)
from src.pricing.yield_curve import NSSParams, YieldCurve
from src.schemas import BondSpec, CreditRating, DayCountConvention


def _make_bond(
    *,
    day_count: DayCountConvention = DayCountConvention.ACT_365F,
    coupon_freq: int = 2,
    coupon_rate: float = 0.06,
    settlement_date: date = date(2026, 6, 15),
    issue_date: date = date(2024, 6, 15),
    maturity_date: date = date(2030, 6, 15),
) -> BondSpec:
    return BondSpec(
        bond_id="TEST-BOND-01",
        rating=CreditRating.BBB,
        issue_date=issue_date,
        maturity_date=maturity_date,
        settlement_date=settlement_date,
        coupon_rate=coupon_rate,
        coupon_freq=coupon_freq,  # type: ignore[arg-type]
        face_value=100.0,
        day_count=day_count,
    )


@pytest.mark.parametrize("day_count", list(DayCountConvention))
@pytest.mark.parametrize("freq", [1, 2, 4])
def test_par_bond_exact_parity_on_coupon_date(day_count: DayCountConvention, freq: int) -> None:
    coupon = 0.065
    bond = _make_bond(
        day_count=day_count,
        coupon_freq=freq,
        coupon_rate=coupon,
        issue_date=date(2024, 6, 15),
        settlement_date=date(2026, 6, 15),
        maturity_date=date(2030, 6, 15),
    )
    res = price_bond_from_yield(bond, ytm=coupon)
    assert res.accrued_interest == pytest.approx(0.0, abs=1e-12)
    assert res.clean_price == pytest.approx(100.0, abs=1e-6)
    assert res.dirty_price == pytest.approx(100.0, abs=1e-6)


@pytest.mark.parametrize("day_count", list(DayCountConvention))
def test_clean_dirty_accrued_parity_mid_period(day_count: DayCountConvention) -> None:
    bond = _make_bond(
        day_count=day_count,
        coupon_freq=2,
        coupon_rate=0.0725,
        issue_date=date(2024, 3, 15),
        settlement_date=date(2026, 5, 21),
        maturity_date=date(2031, 3, 15),
    )
    res = price_bond_from_yield(bond, ytm=0.081)
    assert res.accrued_interest > 0.0
    assert res.dirty_price == pytest.approx(res.clean_price + res.accrued_interest, abs=1e-9)


def test_price_yield_strict_monotonicity_and_positive_convexity() -> None:
    bond = _make_bond(settlement_date=date(2026, 8, 10))
    yields = [0.01, 0.03, 0.06, 0.09, 0.14]
    prices = [price_bond_from_yield(bond, y).clean_price for y in yields]

    for i in range(len(prices) - 1):
        assert prices[i] > prices[i + 1], "Clean price must strictly decrease as yield increases"

    for y in yields:
        a = price_bond_from_yield(bond, y)
        assert a.macaulay_duration > 0.0
        assert a.modified_duration > 0.0
        assert a.convexity > 0.0
        assert a.dv01 > 0.0

    # Jensen's inequality for strictly convex price-yield function
    p_low = price_bond_from_yield(bond, 0.03).dirty_price
    p_high = price_bond_from_yield(bond, 0.09).dirty_price
    p_mid = price_bond_from_yield(bond, 0.06).dirty_price
    assert p_mid < 0.5 * (p_low + p_high)


@pytest.mark.parametrize("coupon_freq,coupon_rate", [(0, 0.0), (2, 0.0575), (4, 0.08)])
def test_ytm_brent_round_trip(coupon_freq: int, coupon_rate: float) -> None:
    bond = _make_bond(
        coupon_freq=coupon_freq,
        coupon_rate=coupon_rate,
        settlement_date=date(2026, 7, 19),
    )
    target_ytm = 0.0742
    clean_px = price_bond_from_yield(bond, target_ytm).clean_price
    recovered_ytm = yield_to_maturity(bond, clean_px)
    assert recovered_ytm == pytest.approx(target_ytm, abs=1e-9)


def test_day_count_leap_year_act_act_and_30_360() -> None:
    d1 = date(2024, 1, 1)  # 2024 is leap year (366 days)
    d2 = date(2025, 1, 1)
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT) == pytest.approx(1.0, abs=1e-12)
    assert year_fraction(date(2026, 1, 31), date(2026, 2, 28), DayCountConvention.THIRTY_360) == pytest.approx(
        28.0 / 360.0, abs=1e-12
    )


def test_nss_yield_curve_shock_and_discount_factors() -> None:
    curve = YieldCurve(NSSParams())
    shocked = curve.shock(parallel_bps=125.0)
    for t in (0.0, 0.5, 2.0, 5.0, 10.0, 20.0):
        assert shocked.zero_rate(t) - curve.zero_rate(t) == pytest.approx(0.0125, abs=1e-9)
        assert 0.0 < curve.discount_factor(t) <= 1.0
