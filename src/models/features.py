"""Feature extraction and kNN out-of-distribution (LiquidityOODScaler) pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.pricing.bond_math import year_fraction
from src.pricing.yield_curve import YieldCurve
from src.schemas import BondSpec, CreditRating, GeminiCreditSignals

KNOWN_SECTORS: Tuple[str, ...] = (
    "Utilities",
    "Healthcare",
    "Industrials",
    "Technology",
    "Financials",
    "Telecom",
    "Energy",
    "RealEstate",
)

RATING_ORDINAL: Dict[CreditRating, float] = {
    CreditRating.AAA: 1.0,
    CreditRating.AA: 2.0,
    CreditRating.A: 3.0,
    CreditRating.BBB: 4.0,
    CreditRating.BB: 5.0,
    CreditRating.B: 6.0,
    CreditRating.CCC: 7.0,
}

RATING_PRIOR_SPREAD_BPS: Dict[CreditRating, float] = {
    CreditRating.AAA: 45.0,
    CreditRating.AA: 75.0,
    CreditRating.A: 115.0,
    CreditRating.BBB: 180.0,
    CreditRating.BB: 325.0,
    CreditRating.B: 515.0,
    CreditRating.CCC: 880.0,
}

SENIORITY_CODE: Dict[str, float] = {
    "senior_secured": 0.0,
    "senior_unsecured": 1.0,
    "subordinated": 2.0,
}

BASE_FEATURE_COUNT = 26


@dataclass(frozen=True)
class FeatureBatch:
    """Vectorized model input matrix and auxiliary liquidity metadata."""

    X: np.ndarray
    rf_rates: np.ndarray
    days_stale: np.ndarray
    quote_dispersion: np.ndarray
    quote_counts: np.ndarray
    rating_priors: np.ndarray
    gemini_uncertainty: np.ndarray


def extract_feature_batch(
    bonds: Sequence[BondSpec],
    signals: Sequence[GeminiCreditSignals],
    curve: YieldCurve,
) -> FeatureBatch:
    """Transform bonds, sovereign curve, and Gemini signals into a dense float64 matrix."""
    n = len(bonds)
    if n == 0:
        raise ValueError("Cannot extract features from an empty bond sequence")
    if len(signals) != n:
        raise ValueError("Length of signals must match length of bonds")

    slope_10_2 = curve.slope_10y_2y_bps()
    n_sectors = len(KNOWN_SECTORS)
    X = np.zeros((n, BASE_FEATURE_COUNT + n_sectors), dtype=np.float64)

    rf_rates = np.zeros(n, dtype=np.float64)
    days_stale_arr = np.zeros(n, dtype=np.float64)
    quote_disp_arr = np.zeros(n, dtype=np.float64)
    quote_cnt_arr = np.zeros(n, dtype=np.float64)
    rating_prior_arr = np.zeros(n, dtype=np.float64)
    gemini_unc_arr = np.zeros(n, dtype=np.float64)

    sector_to_idx = {sec: i for i, sec in enumerate(KNOWN_SECTORS)}

    for i, (bond, sig) in enumerate(zip(bonds, signals)):
        ttm = max(1e-4, year_fraction(bond.settlement_date, bond.maturity_date, bond.day_count))
        rf = curve.zero_rate(ttm)
        r_ord = RATING_ORDINAL[bond.rating]
        r_prior = RATING_PRIOR_SPREAD_BPS[bond.rating]

        days_stale = float(bond.days_since_last_trade)
        sqrt_stale = float(np.sqrt(days_stale))
        log_stale = float(np.log1p(days_stale))
        stale_w = float(np.exp(-days_stale / 60.0))
        blended_prior = stale_w * bond.last_trade_spread_bps + (1.0 - stale_w) * r_prior

        rf_rates[i] = rf
        days_stale_arr[i] = days_stale
        quote_disp_arr[i] = float(bond.quote_dispersion_bps)
        quote_cnt_arr[i] = float(bond.dealer_quote_count)
        rating_prior_arr[i] = r_prior
        gemini_unc_arr[i] = float(sig.uncertainty_multiplier)

        X[i, :BASE_FEATURE_COUNT] = [
            ttm,
            float(np.log1p(ttm)),
            bond.coupon_rate,
            float(bond.coupon_freq),
            1.0 if bond.coupon_freq == 0 else 0.0,
            rf * 100.0,
            slope_10_2,
            r_ord,
            r_prior,
            SENIORITY_CODE.get(bond.seniority, 1.0),
            1.0 if bond.callable_flag else 0.0,
            days_stale,
            sqrt_stale,
            log_stale,
            bond.last_trade_spread_bps,
            blended_prior,
            float(bond.dealer_quote_count),
            float(bond.quote_dispersion_bps),
            float(np.log1p(bond.issue_size_mm)),
            float(bond.bid_ask_bps),
            sig.covenant_strength_score,
            sig.subordination_risk,
            sig.event_risk_score,
            sig.call_optionality_penalty_bps,
            sig.spread_adjustment_bps,
            sig.uncertainty_multiplier,
        ]

        sec_idx = sector_to_idx.get(bond.sector)
        if sec_idx is not None:
            X[i, BASE_FEATURE_COUNT + sec_idx] = 1.0

    return FeatureBatch(
        X=X,
        rf_rates=rf_rates,
        days_stale=days_stale_arr,
        quote_dispersion=quote_disp_arr,
        quote_counts=quote_cnt_arr,
        rating_priors=rating_prior_arr,
        gemini_uncertainty=gemini_unc_arr,
    )


class LiquidityOODScaler:
    """Computes kNN OOD manifold distance and heteroscedastic local scale sigma_liq(x)."""

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = max(1, int(n_neighbors))
        self._scaler = StandardScaler()
        self._knn = NearestNeighbors(n_neighbors=self.n_neighbors, metric="euclidean")
        self._median_train_dist: float = 1.0
        self._is_fitted: bool = False

    def fit(self, batch: FeatureBatch) -> "LiquidityOODScaler":
        X_scaled = self._scaler.fit_transform(batch.X)
        k = min(self.n_neighbors, len(X_scaled))
        self._knn = NearestNeighbors(n_neighbors=k, metric="euclidean")
        self._knn.fit(X_scaled)
        dists, _ = self._knn.kneighbors(X_scaled)
        mean_dists = dists[:, 1:].mean(axis=1) if k > 1 else dists.mean(axis=1)
        self._median_train_dist = max(float(np.median(mean_dists)), 1e-3)
        self._is_fitted = True
        return self

    def compute(self, batch: FeatureBatch) -> Tuple[np.ndarray, np.ndarray]:
        """Return (liquidity_scale, ood_distance) arrays of shape (n,)."""
        if not self._is_fitted:
            raise RuntimeError("LiquidityOODScaler must be fitted before calling compute()")

        X_scaled = self._scaler.transform(batch.X)
        dists, _ = self._knn.kneighbors(X_scaled)
        raw_dist = dists.mean(axis=1)
        ood_ratio = np.clip(raw_dist / self._median_train_dist, 0.0, 15.0)

        staleness_comp = 1.0 + 0.08 * np.sqrt(np.maximum(batch.days_stale, 0.0))
        dispersion_comp = (
            1.0
            + 0.008 * np.maximum(batch.quote_dispersion, 0.0)
            + 0.15 * np.maximum(0.0, 3.0 - batch.quote_counts)
        )
        credit_comp = 0.70 + 0.30 * np.power(np.maximum(batch.rating_priors, 10.0) / 180.0, 0.65)
        ood_comp = 1.0 + 0.35 * np.maximum(0.0, ood_ratio - 1.25)
        gemini_comp = np.clip(batch.gemini_uncertainty, 0.75, 2.5)

        sigma_liq = staleness_comp * dispersion_comp * credit_comp * ood_comp * gemini_comp
        sigma_liq = np.clip(sigma_liq, 0.5, 50.0)
        return sigma_liq, ood_ratio
