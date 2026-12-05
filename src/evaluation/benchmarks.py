"""Out-of-sample evaluation, multi-level calibration, Winkler score, and latency benchmarks."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.stats import spearmanr

from src.data.market_simulator import SimulatedBondObservation
from src.models.cqr_pricer import COVERAGE_LEVELS, IlliquidBondCQRPricer
from src.pricing.yield_curve import YieldCurve
from src.schemas import ValuationResult


def winkler_score(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    """Compute mean Winkler interval score (lower is better)."""
    width = upper - lower
    below = np.maximum(lower - y_true, 0.0)
    above = np.maximum(y_true - upper, 0.0)
    score = width + (2.0 / alpha) * (below + above)
    return float(np.mean(score))


def evaluate_pricer(
    pricer: IlliquidBondCQRPricer,
    test_obs: Sequence[SimulatedBondObservation],
    curve: YieldCurve,
    latency_probe_count: int = 30,
) -> Dict[str, Any]:
    """Run full out-of-sample accuracy, conformal calibration, subgroup, and latency audit."""
    bonds = [o.bond for o in test_obs]
    true_spreads = np.asarray([o.true_spread_bps for o in test_obs], dtype=np.float64)
    true_prices = np.asarray([o.true_clean_price for o in test_obs], dtype=np.float64)

    t_batch_start = time.perf_counter()
    results: List[ValuationResult] = pricer.predict_batch(bonds, curve)
    batch_elapsed = max(time.perf_counter() - t_batch_start, 1e-9)
    batch_throughput = len(bonds) / batch_elapsed

    pred_spreads = np.asarray([r.predicted_spread_bps for r in results], dtype=np.float64)
    pred_prices = np.asarray([r.clean_price for r in results], dtype=np.float64)

    spread_mae = float(np.mean(np.abs(pred_spreads - true_spreads)))
    spread_rmse = float(np.sqrt(np.mean((pred_spreads - true_spreads) ** 2)))
    price_mae = float(np.mean(np.abs(pred_prices - true_prices)))
    price_rmse = float(np.sqrt(np.mean((pred_prices - true_prices) ** 2)))

    # Crossing & nesting invariant checks
    zero_crossing_violations = 0
    nested_violations = 0
    for r in results:
        prev_s_lo, prev_s_hi = r.predicted_spread_bps, r.predicted_spread_bps
        prev_p_lo, prev_p_hi = r.clean_price, r.clean_price
        for lvl in COVERAGE_LEVELS:
            label = f"{int(round(lvl * 100))}%"
            ci = r.intervals[label]
            if ci.spread_lower_bps > ci.spread_upper_bps or ci.price_lower > ci.price_upper:
                zero_crossing_violations += 1
            if (
                ci.spread_lower_bps > prev_s_lo + 1e-6
                or ci.spread_upper_bps < prev_s_hi - 1e-6
                or ci.price_lower > prev_p_lo + 1e-6
                or ci.price_upper < prev_p_hi - 1e-6
            ):
                nested_violations += 1
            prev_s_lo, prev_s_hi = ci.spread_lower_bps, ci.spread_upper_bps
            prev_p_lo, prev_p_hi = ci.price_lower, ci.price_upper

    level_metrics: Dict[str, Dict[str, float]] = {}
    cal_errors: List[float] = []

    for lvl in COVERAGE_LEVELS:
        label = f"{int(round(lvl * 100))}%"
        s_lo = np.asarray([r.intervals[label].spread_lower_bps for r in results], dtype=np.float64)
        s_hi = np.asarray([r.intervals[label].spread_upper_bps for r in results], dtype=np.float64)
        p_lo = np.asarray([r.intervals[label].price_lower for r in results], dtype=np.float64)
        p_hi = np.asarray([r.intervals[label].price_upper for r in results], dtype=np.float64)

        s_cov = float(np.mean((true_spreads >= s_lo - 1e-6) & (true_spreads <= s_hi + 1e-6)))
        p_cov = float(np.mean((true_prices >= p_lo - 1e-4) & (true_prices <= p_hi + 1e-4)))
        cal_errors.append(abs(s_cov - lvl))

        level_metrics[label] = {
            "nominal": lvl,
            "spread_coverage": round(s_cov, 4),
            "price_coverage": round(p_cov, 4),
            "mean_spread_width_bps": round(float(np.mean(s_hi - s_lo)), 2),
            "mean_price_width": round(float(np.mean(p_hi - p_lo)), 4),
            "winkler_score_bps": round(winkler_score(true_spreads, s_lo, s_hi, alpha=1.0 - lvl), 2),
        }

    ece = float(np.mean(cal_errors))

    # Liquidity subgroup breakdown on 90% interval
    days_stale = np.asarray([b.days_since_last_trade for b in bonds], dtype=np.float64)
    w90 = np.asarray([r.intervals["90%"].spread_width_bps for r in results], dtype=np.float64)
    s90_lo = np.asarray([r.intervals["90%"].spread_lower_bps for r in results], dtype=np.float64)
    s90_hi = np.asarray([r.intervals["90%"].spread_upper_bps for r in results], dtype=np.float64)
    cov90 = (true_spreads >= s90_lo - 1e-6) & (true_spreads <= s90_hi + 1e-6)

    subgroups = [
        ("active_0_5d", (days_stale >= 0.0) & (days_stale < 5.0)),
        ("semi_liquid_5_45d", (days_stale >= 5.0) & (days_stale < 45.0)),
        ("illiquid_45_180d", (days_stale >= 45.0) & (days_stale < 180.0)),
        ("stale_180d_plus", days_stale >= 180.0),
    ]
    subgroup_metrics: Dict[str, Dict[str, float]] = {}
    for name, mask in subgroups:
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        subgroup_metrics[name] = {
            "count": cnt,
            "coverage_90": round(float(np.mean(cov90[mask])), 4),
            "mean_width_90_bps": round(float(np.mean(w90[mask])), 2),
            "spread_mae_bps": round(float(np.mean(np.abs(pred_spreads[mask] - true_spreads[mask]))), 2),
        }

    # Population & rating-stratified Spearman correlation between staleness and width_90
    pop_rho = float(spearmanr(days_stale, w90).statistic)
    rating_rhos: List[float] = []
    ratings_arr = np.asarray([b.rating.value for b in bonds])
    for rating_val in np.unique(ratings_arr):
        m = ratings_arr == rating_val
        if int(np.sum(m)) >= 12:
            rho_r = float(spearmanr(days_stale[m], w90[m]).statistic)
            if np.isfinite(rho_r):
                rating_rhos.append(rho_r)
    stratified_rho = float(np.mean(rating_rhos)) if rating_rhos else pop_rho

    # Single-bond latency probe
    probe_n = min(latency_probe_count, len(bonds))
    single_latencies_ms: List[float] = []
    for b in bonds[:probe_n]:
        t0 = time.perf_counter()
        pricer.valuate_bond(b, curve)
        single_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "n_test": len(bonds),
        "spread_mae_bps": round(spread_mae, 4),
        "spread_rmse_bps": round(spread_rmse, 4),
        "clean_price_mae": round(price_mae, 4),
        "clean_price_rmse": round(price_rmse, 4),
        "expected_calibration_error": round(ece, 6),
        "levels": level_metrics,
        "liquidity_subgroups": subgroup_metrics,
        "spearman_stale_width90_population": round(pop_rho, 4),
        "spearman_stale_width90_rating_stratified": round(stratified_rho, 4),
        "batch_throughput_bonds_per_sec": round(batch_throughput, 2),
        "single_bond_p50_ms": round(float(np.percentile(single_latencies_ms, 50)), 3),
        "single_bond_p95_ms": round(float(np.percentile(single_latencies_ms, 95)), 3),
        "zero_crossing_violations": zero_crossing_violations,
        "nested_interval_violations": nested_violations,
    }
