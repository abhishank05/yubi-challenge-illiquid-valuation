"""Nelson-Siegel-Svensson (NSS) sovereign benchmark zero-rate yield curve."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class NSSParams:
    """Parameters of a Nelson-Siegel-Svensson sovereign yield curve (rates in decimal)."""

    beta0: float = 0.0445   # Long-run level (~4.45%)
    beta1: float = -0.0120  # Short-end slope adjustment
    beta2: float = -0.0085  # First curvature hump
    beta3: float = 0.0110   # Second curvature hump
    tau1: float = 1.65      # First decay factor (years)
    tau2: float = 4.80      # Second decay factor (years)
    parallel_shift_bps: float = 0.0


class YieldCurve:
    """Parametric Nelson-Siegel-Svensson sovereign zero-rate curve with shock support."""

    def __init__(self, params: NSSParams | None = None) -> None:
        self.params = params or NSSParams()
        if self.params.tau1 <= 0.0 or self.params.tau2 <= 0.0:
            raise ValueError("NSS decay parameters tau1 and tau2 must be strictly positive")

    def zero_rate(self, maturity_years: float) -> float:
        """Return annualized continuously-compounded sovereign zero rate (decimal) at T."""
        t = float(maturity_years)
        p = self.params
        shift = p.parallel_shift_bps / 10_000.0
        if t <= 1e-8:
            return float(np.clip(p.beta0 + p.beta1 + shift, -0.05, 0.40))

        x1 = t / p.tau1
        x2 = t / p.tau2
        e1 = float(np.exp(-x1))
        e2 = float(np.exp(-x2))

        f1 = (1.0 - e1) / x1
        f2 = f1 - e1
        f3 = ((1.0 - e2) / x2) - e2

        rate = p.beta0 + p.beta1 * f1 + p.beta2 * f2 + p.beta3 * f3 + shift
        return float(np.clip(rate, -0.05, 0.40))

    def zero_rates(self, maturities: Iterable[float]) -> np.ndarray:
        """Vectorized evaluation of sovereign zero rates for an array of maturities."""
        t = np.asarray(list(maturities), dtype=np.float64)
        p = self.params
        shift = p.parallel_shift_bps / 10_000.0

        safe_t = np.maximum(t, 1e-8)
        x1 = safe_t / p.tau1
        x2 = safe_t / p.tau2
        e1 = np.exp(-x1)
        e2 = np.exp(-x2)

        f1 = np.where(t <= 1e-8, 1.0, (1.0 - e1) / x1)
        f2 = np.where(t <= 1e-8, 0.0, f1 - e1)
        f3 = np.where(t <= 1e-8, 0.0, ((1.0 - e2) / x2) - e2)

        rates = p.beta0 + p.beta1 * f1 + p.beta2 * f2 + p.beta3 * f3 + shift
        return np.clip(rates, -0.05, 0.40)

    def discount_factor(self, maturity_years: float) -> float:
        """Sovereign risk-free discount factor P(0, T) = exp(-r(T) * T)."""
        t = max(0.0, float(maturity_years))
        return float(np.exp(-self.zero_rate(t) * t))

    def slope_10y_2y_bps(self) -> float:
        """10Y minus 2Y sovereign curve slope in basis points."""
        return (self.zero_rate(10.0) - self.zero_rate(2.0)) * 10_000.0

    def shock(self, parallel_bps: float = 0.0) -> "YieldCurve":
        """Return a new YieldCurve shifted in parallel by `parallel_bps`."""
        p = self.params
        return YieldCurve(
            NSSParams(
                beta0=p.beta0,
                beta1=p.beta1,
                beta2=p.beta2,
                beta3=p.beta3,
                tau1=p.tau1,
                tau2=p.tau2,
                parallel_shift_bps=p.parallel_shift_bps + float(parallel_bps),
            )
        )
