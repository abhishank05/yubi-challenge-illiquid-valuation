"""Deterministic fixed-income bond pricing, day-count conventions, risk analytics, and Brent YTM."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from typing import List, Tuple

from scipy.optimize import brentq

from src.schemas import BondSpec, DayCountConvention


@dataclass(frozen=True)
class BondAnalytics:
    """Deterministic pricing and risk sensitivity output for a given yield."""

    clean_price: float
    dirty_price: float
    accrued_interest: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    years_to_maturity: float


def _is_leap_year(year: int) -> bool:
    return calendar.isleap(year)


def year_fraction(start: date, end: date, convention: DayCountConvention) -> float:
    """Compute exact day-count fraction between `start` and `end`."""
    if end < start:
        return -year_fraction(end, start, convention)
    if end == start:
        return 0.0

    if convention == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0

    if convention == DayCountConvention.ACT_360:
        return (end - start).days / 360.0

    if convention == DayCountConvention.THIRTY_360:
        d1 = min(start.day, 30)
        d2 = 30 if (end.day == 31 and d1 == 30) else end.day
        days_30_360 = (
            360 * (end.year - start.year)
            + 30 * (end.month - start.month)
            + (d2 - d1)
        )
        return days_30_360 / 360.0

    if convention == DayCountConvention.ACT_ACT:
        # ISDA Actual/Actual split across calendar years
        if start.year == end.year:
            denom = 366.0 if _is_leap_year(start.year) else 365.0
            return (end - start).days / denom

        total = 0.0
        first_year_end = date(start.year + 1, 1, 1)
        denom_first = 366.0 if _is_leap_year(start.year) else 365.0
        total += (first_year_end - start).days / denom_first

        for yr in range(start.year + 1, end.year):
            total += 1.0

        last_year_start = date(end.year, 1, 1)
        denom_last = 366.0 if _is_leap_year(end.year) else 365.0
        total += (end - last_year_start).days / denom_last
        return total

    raise ValueError(f"Unsupported day-count convention: {convention}")


def _subtract_months(dt: date, months: int) -> date:
    """Subtract `months` calendar months from `dt`, clamping day to month end."""
    total_months = (dt.year * 12 + (dt.month - 1)) - months
    year = total_months // 12
    month = (total_months % 12) + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(dt.day, last_day))


def generate_coupon_schedule(bond: BondSpec) -> List[date]:
    """Generate ascending coupon payment dates from issue through maturity."""
    if bond.coupon_freq == 0:
        return [bond.maturity_date]

    step_months = 12 // bond.coupon_freq
    dates_rev: List[date] = [bond.maturity_date]
    k = 1
    while True:
        prev_dt = _subtract_months(bond.maturity_date, k * step_months)
        if prev_dt <= bond.issue_date:
            break
        dates_rev.append(prev_dt)
        k += 1

    dates_rev.reverse()
    return dates_rev


def _coupon_period_context(bond: BondSpec) -> Tuple[List[date], float, float]:
    """Return (future_payment_dates, accrued_interest, first_period_weight w in (0, 1])."""
    if bond.coupon_freq == 0:
        return [bond.maturity_date], 0.0, 1.0

    schedule = generate_coupon_schedule(bond)
    future_dates = [d for d in schedule if d > bond.settlement_date]
    if not future_dates:
        future_dates = [bond.maturity_date]

    next_coupon = future_dates[0]
    past_dates = [d for d in schedule if d <= bond.settlement_date]
    if past_dates:
        prev_coupon = past_dates[-1]
    else:
        step_months = 12 // bond.coupon_freq
        quasi_prev = _subtract_months(next_coupon, step_months)
        prev_coupon = max(bond.issue_date, quasi_prev)

    if bond.settlement_date == prev_coupon:
        return future_dates, 0.0, 1.0

    period_dcf = year_fraction(prev_coupon, next_coupon, bond.day_count)
    if period_dcf <= 1e-12:
        return future_dates, 0.0, 1.0

    accrued_dcf = year_fraction(prev_coupon, bond.settlement_date, bond.day_count)
    remaining_dcf = year_fraction(bond.settlement_date, next_coupon, bond.day_count)

    accrued_frac = max(0.0, min(1.0, accrued_dcf / period_dcf))
    w = max(1e-9, min(1.0, remaining_dcf / period_dcf))

    coupon_amt = bond.face_value * (bond.coupon_rate / bond.coupon_freq)
    accrued_interest = coupon_amt * accrued_frac
    return future_dates, accrued_interest, w


def price_bond_from_yield(bond: BondSpec, ytm: float) -> BondAnalytics:
    """Compute exact clean/dirty price, AI, duration, convexity, and DV01 from annualized YTM."""
    ttm = max(1e-6, year_fraction(bond.settlement_date, bond.maturity_date, bond.day_count))

    if bond.coupon_freq == 0:
        # Standard semi-annual bond-equivalent compounding for zero-coupon bonds
        freq = 2
        effective_y = max(ytm, -1.9)
        base = 1.0 + effective_y / freq
        exponent = freq * ttm
        df = base ** (-exponent)
        dirty_price = bond.face_value * df
        accrued_interest = 0.0
        clean_price = dirty_price
        macaulay_dur = ttm
        modified_dur = macaulay_dur / base
        convexity = ttm * (ttm + 1.0 / freq) / (base * base)
        p_up = bond.face_value * ((1.0 + (effective_y + 1e-4) / freq) ** (-exponent))
        p_dn = bond.face_value * ((1.0 + (effective_y - 1e-4) / freq) ** (-exponent))
        dv01 = ((p_dn - p_up) / 2.0) * (100.0 / bond.face_value)
        return BondAnalytics(
            clean_price=float(clean_price),
            dirty_price=float(dirty_price),
            accrued_interest=0.0,
            macaulay_duration=float(macaulay_dur),
            modified_duration=float(modified_dur),
            convexity=float(convexity),
            dv01=float(dv01),
            years_to_maturity=float(ttm),
        )

    freq = int(bond.coupon_freq)
    future_dates, accrued_interest, w = _coupon_period_context(bond)
    coupon_amt = bond.face_value * (bond.coupon_rate / freq)
    effective_y = max(ytm, -float(freq) + 0.05)
    base = 1.0 + effective_y / freq

    dirty_price = 0.0
    weighted_t = 0.0
    weighted_conv = 0.0
    n_flows = len(future_dates)

    for idx, _ in enumerate(future_dates):
        cf = coupon_amt + (bond.face_value if idx == n_flows - 1 else 0.0)
        periods = idx + w
        t_years = periods / freq
        pv = cf * (base ** (-periods))
        dirty_price += pv
        weighted_t += t_years * pv
        weighted_conv += t_years * (t_years + 1.0 / freq) * pv

    clean_price = dirty_price - accrued_interest
    macaulay_dur = weighted_t / dirty_price if dirty_price > 1e-12 else 0.0
    modified_dur = macaulay_dur / base
    convexity = (weighted_conv / (dirty_price * base * base)) if dirty_price > 1e-12 else 0.0

    # Central finite-difference DV01 per 100 face value
    def _dirty_at(y: float) -> float:
        b = 1.0 + max(y, -float(freq) + 0.05) / freq
        total = 0.0
        for i in range(n_flows):
            c = coupon_amt + (bond.face_value if i == n_flows - 1 else 0.0)
            total += c * (b ** (-(i + w)))
        return total

    p_dn = _dirty_at(effective_y - 1e-4)
    p_up = _dirty_at(effective_y + 1e-4)
    dv01 = ((p_dn - p_up) / 2.0) * (100.0 / bond.face_value)

    return BondAnalytics(
        clean_price=float(clean_price),
        dirty_price=float(dirty_price),
        accrued_interest=float(accrued_interest),
        macaulay_duration=float(macaulay_dur),
        modified_duration=float(modified_dur),
        convexity=float(convexity),
        dv01=float(dv01),
        years_to_maturity=float(ttm),
    )


def yield_to_maturity(bond: BondSpec, target_clean_price: float) -> float:
    """Invert clean price to annualized yield-to-maturity via bracketed Brent root-finding."""
    if target_clean_price <= 0.0:
        raise ValueError("target_clean_price must be strictly positive")

    def objective(y: float) -> float:
        return price_bond_from_yield(bond, y).clean_price - target_clean_price

    lo = -0.15
    hi = 1.50
    if objective(lo) * objective(hi) > 0:
        lo = -0.45
        hi = 5.00
        if objective(lo) * objective(hi) > 0:
            raise ValueError(
                f"Cannot bracket YTM for bond={bond.bond_id} at clean_price={target_clean_price}"
            )

    return float(brentq(objective, lo, hi, xtol=1e-11, maxiter=200))
