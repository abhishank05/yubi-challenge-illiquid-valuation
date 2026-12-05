"""Multi-quantile GBDT + Locally-Weighted Conformalized Quantile Regression (LW-CQR) pricer."""

from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from src.data.market_simulator import SimulatedBondObservation
from src.llm.gemini_extractor import GeminiCreditExtractor
from src.models.features import FeatureBatch, LiquidityOODScaler, extract_feature_batch
from src.pricing.bond_math import price_bond_from_yield
from src.pricing.yield_curve import YieldCurve
from src.schemas import (
    BondSpec,
    ConfidenceGrade,
    ConfidenceInterval,
    GeminiCreditSignals,
    ValuationResult,
)

COVERAGE_LEVELS: Tuple[float, ...] = (0.50, 0.80, 0.90, 0.95)
QUANTILE_GRID: Tuple[float, ...] = (0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975)

_LEVEL_TO_QUANTILES: Dict[float, Tuple[int, int]] = {
    0.50: (3, 5),  # (0.25, 0.75)
    0.80: (2, 6),  # (0.10, 0.90)
    0.90: (1, 7),  # (0.05, 0.95)
    0.95: (0, 8),  # (0.025, 0.975)
}


class IlliquidBondCQRPricer:
    """Thread-safe hybrid ML + LW-CQR fixed-income valuation and uncertainty engine."""

    def __init__(
        self,
        extractor: Optional[GeminiCreditExtractor] = None,
        random_state: int = 42,
        max_iter: int = 180,
        max_leaf_nodes: int = 31,
        learning_rate: float = 0.06,
    ) -> None:
        self.extractor = extractor or GeminiCreditExtractor()
        self.random_state = random_state
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.learning_rate = learning_rate

        self._lock = threading.RLock()
        self._ood_scaler = LiquidityOODScaler(n_neighbors=5)
        self._models: Dict[float, HistGradientBoostingRegressor] = {}
        self._conformal_q: Dict[float, float] = {lvl: 0.0 for lvl in COVERAGE_LEVELS}
        self._is_fitted: bool = False
        self._is_calibrated: bool = False

    def _extract_signals_batch(self, bonds: Sequence[BondSpec]) -> List[GeminiCreditSignals]:
        return [self.extractor.extract(b) for b in bonds]

    def fit(
        self,
        train_obs: Sequence[SimulatedBondObservation],
        cal_obs: Sequence[SimulatedBondObservation],
        curve: YieldCurve,
    ) -> "IlliquidBondCQRPricer":
        """Train quantile GBDT models on train_obs and conformalize on cal_obs."""
        with self._lock:
            train_bonds = [o.bond for o in train_obs]
            train_y = np.asarray([o.true_spread_bps for o in train_obs], dtype=np.float64)
            train_signals = self._extract_signals_batch(train_bonds)
            train_batch = extract_feature_batch(train_bonds, train_signals, curve)

            self._ood_scaler.fit(train_batch)

            self._models = {}
            for q in QUANTILE_GRID:
                model = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=q,
                    max_iter=self.max_iter,
                    max_leaf_nodes=self.max_leaf_nodes,
                    min_samples_leaf=20,
                    learning_rate=self.learning_rate,
                    l2_regularization=1.0,
                    random_state=self.random_state,
                )
                model.fit(train_batch.X, train_y)
                self._models[q] = model

            self._is_fitted = True
            self.calibrate(cal_obs, curve)
            return self

    def calibrate(
        self,
        cal_obs: Sequence[SimulatedBondObservation],
        curve: YieldCurve,
    ) -> Dict[float, float]:
        """Compute finite-sample locally-weighted conformity quantiles on held-out calibration data."""
        with self._lock:
            if not self._is_fitted:
                raise RuntimeError("Model must be fitted before calibrate()")

            cal_bonds = [o.bond for o in cal_obs]
            cal_y = np.asarray([o.true_spread_bps for o in cal_obs], dtype=np.float64)
            n_cal = len(cal_y)
            if n_cal < 10:
                raise ValueError("Calibration set must contain at least 10 observations")

            cal_signals = self._extract_signals_batch(cal_bonds)
            cal_batch = extract_feature_batch(cal_bonds, cal_signals, curve)
            sigma_liq, _ = self._ood_scaler.compute(cal_batch)
            raw_q = self._predict_sorted_quantiles(cal_batch.X)

            conformal_q: Dict[float, float] = {}
            for lvl in COVERAGE_LEVELS:
                lo_idx, hi_idx = _LEVEL_TO_QUANTILES[lvl]
                # Normalized LW-CQR conformity score: E_i = max(q_lo - y_i, y_i - q_hi) / sigma_liq
                scores = np.maximum(raw_q[:, lo_idx] - cal_y, cal_y - raw_q[:, hi_idx]) / sigma_liq
                sorted_scores = np.sort(scores)
                rank = int(np.ceil(lvl * (n_cal + 1)))
                idx = min(max(rank - 1, 0), n_cal - 1)
                conformal_q[lvl] = float(sorted_scores[idx])

            self._conformal_q = conformal_q
            self._is_calibrated = True
            return dict(conformal_q)

    def _predict_sorted_quantiles(self, X: np.ndarray) -> np.ndarray:
        """Predict 9 quantiles and sort monotonically per row to eliminate raw crossing."""
        preds = np.column_stack([self._models[q].predict(X) for q in QUANTILE_GRID])
        return np.sort(preds, axis=1)

    def _compute_calibrated_spreads(
        self,
        batch: FeatureBatch,
    ) -> Tuple[np.ndarray, Dict[float, Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
        """Return (median_spread, {level: (lo, hi)}, sigma_liq, ood_dist) with strict nesting."""
        sigma_liq, ood_dist = self._ood_scaler.compute(batch)
        raw_q = self._predict_sorted_quantiles(batch.X)

        median = np.clip(raw_q[:, 4], 0.0, 4000.0)
        raw_bands: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}

        for lvl in COVERAGE_LEVELS:
            lo_idx, hi_idx = _LEVEL_TO_QUANTILES[lvl]
            q_hat = self._conformal_q[lvl]
            lo = raw_q[:, lo_idx] - q_hat * sigma_liq
            hi = raw_q[:, hi_idx] + q_hat * sigma_liq
            raw_bands[lvl] = (lo, hi)

        # Outward nested projection anchored at median: I_50% <= I_80% <= I_90% <= I_95%
        nested_bands: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
        prev_lo = median.copy()
        prev_hi = median.copy()
        for lvl in COVERAGE_LEVELS:  # ascending: 0.50, 0.80, 0.90, 0.95
            lo_raw, hi_raw = raw_bands[lvl]
            lo_nested = np.clip(np.minimum(lo_raw, prev_lo), 0.0, 4000.0)
            hi_nested = np.clip(np.maximum(hi_raw, prev_hi), 0.0, 4000.0)
            # Ensure non-degenerate ordering even after clipping
            lo_nested = np.minimum(lo_nested, median)
            hi_nested = np.maximum(hi_nested, median)
            nested_bands[lvl] = (lo_nested, hi_nested)
            prev_lo = lo_nested
            prev_hi = hi_nested

        return median, nested_bands, sigma_liq, ood_dist

    @staticmethod
    def _assign_confidence_grade(
        width_90_bps: float,
        days_stale: float,
        ood_dist: float,
        event_risk: float,
    ) -> ConfidenceGrade:
        if ood_dist > 3.0 or width_90_bps > 350.0 or days_stale > 270.0 or event_risk >= 0.65:
            return ConfidenceGrade.REVIEW_REQUIRED
        if width_90_bps <= 75.0 and days_stale <= 20.0 and ood_dist <= 1.6:
            return ConfidenceGrade.HIGH
        if width_90_bps <= 175.0 and days_stale <= 90.0:
            return ConfidenceGrade.MEDIUM
        return ConfidenceGrade.LOW

    @staticmethod
    def _build_desk_memo(
        bond: BondSpec,
        spread_bps: float,
        clean_price: float,
        width_90_bps: float,
        grade: ConfidenceGrade,
        signals: GeminiCreditSignals,
        ood_dist: float,
    ) -> str:
        drivers = ", ".join(signals.key_risk_drivers[:3]) if signals.key_risk_drivers else "none"
        return (
            f"[{grade.value}] {bond.rating.value} {bond.sector} ({bond.seniority}) | "
            f"Fair spread {spread_bps:.1f} bps (clean {clean_price:.3f}), 90% width {width_90_bps:.1f} bps | "
            f"Stale {bond.days_since_last_trade:.0f}d, quotes={bond.dealer_quote_count}, "
            f"OOD={ood_dist:.2f}x | Drivers ({signals.extraction_source}): {drivers}."
        )

    def predict_batch(
        self,
        bonds: Sequence[BondSpec],
        curve: YieldCurve,
    ) -> List[ValuationResult]:
        """Valuate a portfolio batch in a single thread-safe vectorized pass."""
        t0 = time.perf_counter()
        with self._lock:
            if not (self._is_fitted and self._is_calibrated):
                raise RuntimeError("IlliquidBondCQRPricer must be fitted and calibrated before prediction")

            signals = self._extract_signals_batch(bonds)
            batch = extract_feature_batch(bonds, signals, curve)
            median_spreads, nested_bands, sigma_liq, ood_dist = self._compute_calibrated_spreads(batch)

        total_ms = (time.perf_counter() - t0) * 1000.0
        per_bond_ms = total_ms / max(len(bonds), 1)

        results: List[ValuationResult] = []
        for i, (bond, sig) in enumerate(zip(bonds, signals)):
            rf = float(batch.rf_rates[i])
            s_med = float(median_spreads[i])
            ytm_med = rf + s_med / 10_000.0
            analytics = price_bond_from_yield(bond, ytm_med)

            intervals: Dict[str, ConfidenceInterval] = {}
            for lvl in COVERAGE_LEVELS:
                s_lo = float(nested_bands[lvl][0][i])
                s_hi = float(nested_bands[lvl][1][i])
                # Exact monotonic spread-to-price bijection: higher spread -> lower clean price
                p_lo = price_bond_from_yield(bond, rf + s_hi / 10_000.0).clean_price
                p_hi = price_bond_from_yield(bond, rf + s_lo / 10_000.0).clean_price
                if p_lo > p_hi:
                    p_lo, p_hi = p_hi, p_lo
                label = f"{int(round(lvl * 100))}%"
                intervals[label] = ConfidenceInterval(
                    level=lvl,
                    spread_lower_bps=round(s_lo, 4),
                    spread_upper_bps=round(s_hi, 4),
                    price_lower=round(p_lo, 6),
                    price_upper=round(p_hi, 6),
                )

            w90 = intervals["90%"].spread_width_bps
            grade = self._assign_confidence_grade(
                width_90_bps=w90,
                days_stale=bond.days_since_last_trade,
                ood_dist=float(ood_dist[i]),
                event_risk=sig.event_risk_score,
            )
            memo = self._build_desk_memo(
                bond=bond,
                spread_bps=s_med,
                clean_price=analytics.clean_price,
                width_90_bps=w90,
                grade=grade,
                signals=sig,
                ood_dist=float(ood_dist[i]),
            )

            results.append(
                ValuationResult(
                    bond_id=bond.bond_id,
                    rating=bond.rating,
                    sector=bond.sector,
                    days_since_last_trade=bond.days_since_last_trade,
                    benchmark_zero_rate=round(rf, 6),
                    predicted_spread_bps=round(s_med, 4),
                    predicted_yield=round(ytm_med, 6),
                    clean_price=round(analytics.clean_price, 6),
                    dirty_price=round(analytics.dirty_price, 6),
                    accrued_interest=round(analytics.accrued_interest, 6),
                    macaulay_duration=round(analytics.macaulay_duration, 6),
                    modified_duration=round(analytics.modified_duration, 6),
                    convexity=round(analytics.convexity, 6),
                    dv01=round(analytics.dv01, 6),
                    liquidity_scale=round(float(sigma_liq[i]), 6),
                    ood_distance=round(float(ood_dist[i]), 6),
                    confidence_grade=grade,
                    intervals=intervals,
                    credit_signals=sig,
                    desk_memo=memo,
                    latency_ms=round(per_bond_ms, 4),
                )
            )

        return results

    def valuate_bond(self, bond: BondSpec, curve: YieldCurve) -> ValuationResult:
        """Valuate a single bond instrument."""
        return self.predict_batch([bond], curve)[0]
