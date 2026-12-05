"""Statistical and monotonicity invariants for Locally-Weighted CQR calibration."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.data.market_simulator import generate_market_dataset
from src.evaluation.benchmarks import evaluate_pricer
from src.llm.gemini_extractor import GeminiCreditExtractor
from src.models.cqr_pricer import COVERAGE_LEVELS, IlliquidBondCQRPricer
from src.pricing.yield_curve import NSSParams, YieldCurve
from src.schemas import BondSpec, CreditRating, DayCountConvention


@pytest.fixture(scope="module")
def calibrated_fixture():
    curve = YieldCurve(NSSParams())
    train_obs = generate_market_dataset(n_samples=700, curve=curve, seed=11)
    cal_obs = generate_market_dataset(n_samples=350, curve=curve, seed=22)
    test_obs = generate_market_dataset(n_samples=300, curve=curve, seed=33)

    pricer = IlliquidBondCQRPricer(
        extractor=GeminiCreditExtractor(offline=True),
        max_iter=120,
    )
    pricer.fit(train_obs, cal_obs, curve)
    metrics = evaluate_pricer(pricer, test_obs, curve, latency_probe_count=10)
    preds = pricer.predict_batch([o.bond for o in test_obs], curve)
    return pricer, curve, test_obs, preds, metrics


def test_zero_quantile_crossing_and_strict_nested_intervals(calibrated_fixture) -> None:
    _, _, _, preds, metrics = calibrated_fixture
    assert metrics["zero_crossing_violations"] == 0
    assert metrics["nested_interval_violations"] == 0

    labels = [f"{int(round(lvl * 100))}%" for lvl in COVERAGE_LEVELS]
    for r in preds:
        for i in range(len(labels) - 1):
            inner = r.intervals[labels[i]]
            outer = r.intervals[labels[i + 1]]
            assert outer.spread_lower_bps <= inner.spread_lower_bps + 1e-6
            assert outer.spread_upper_bps >= inner.spread_upper_bps - 1e-6
            assert outer.price_lower <= inner.price_lower + 1e-6
            assert outer.price_upper >= inner.price_upper - 1e-6


def test_conformal_coverage_parity_spread_and_price(calibrated_fixture) -> None:
    _, _, _, _, metrics = calibrated_fixture
    assert metrics["expected_calibration_error"] < 0.06

    for lvl in COVERAGE_LEVELS:
        label = f"{int(round(lvl * 100))}%"
        row = metrics["levels"][label]
        # Exact bijection between spread and clean price guarantees identical coverage
        assert row["spread_coverage"] == pytest.approx(row["price_coverage"], abs=1e-4)
        # Finite-sample coverage within tolerance of nominal
        assert abs(row["spread_coverage"] - lvl) <= 0.08


def test_ceteris_paribus_illiquidity_uncertainty_monotonicity(calibrated_fixture) -> None:
    pricer, curve, _, _, metrics = calibrated_fixture

    # Controlled pair identical except days_since_last_trade (2d liquid vs 210d stale)
    base_kwargs = dict(
        bond_id="PAIR-LIQUID",
        issuer="Acme Industrials",
        sector="Industrials",
        rating=CreditRating.BBB,
        issue_date=date(2023, 6, 15),
        maturity_date=date(2030, 6, 15),
        settlement_date=date(2026, 6, 15),
        coupon_rate=0.0625,
        coupon_freq=2,
        face_value=100.0,
        day_count=DayCountConvention.ACT_365F,
        last_trade_spread_bps=185.0,
        dealer_quote_count=2,
        quote_dispersion_bps=18.0,
        issue_size_mm=200.0,
        bid_ask_bps=25.0,
        covenant_text="Senior pari-passu notes featuring negative pledge.",
    )
    liquid_bond = BondSpec(**base_kwargs, days_since_last_trade=2.0)
    stale_bond = BondSpec(**{**base_kwargs, "bond_id": "PAIR-STALE"}, days_since_last_trade=210.0)

    res_liq, res_stale = pricer.predict_batch([liquid_bond, stale_bond], curve)
    for label in ("50%", "80%", "90%", "95%"):
        assert res_stale.intervals[label].spread_width_bps > res_liq.intervals[label].spread_width_bps
        assert res_stale.intervals[label].price_width > res_liq.intervals[label].price_width

    # Cross-sectional population correlation (>0.15) & rating-stratified (>0.45)
    assert metrics["spearman_stale_width90_population"] > 0.15
    assert metrics["spearman_stale_width90_rating_stratified"] > 0.45
