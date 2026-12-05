**Submission Header:** Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Abhishek Shankaran

**Institution & Roll Identifier:** College of Engineering, Guindy, Anna University | 2023103029

**GitHub Repository Link:** https://github.com/abhishank05/yubi-challenge-illiquid-valuation

**Target Commit Hash:** Final HEAD SHA recorded in submission form (verified codebase at `c3d2e56`)

## 1. Problem Definition
Illiquid corporate bonds and private placements suffer from sparse transaction prints, stale historical prices, and opaque covenants. Direct price regression fails due to pull-to-par decay, coupon discontinuities, and rate sensitivity. The core systems challenge is building a deterministic, generalizable engine that estimates fair clean/dirty valuations alongside mathematically valid, heteroscedastic confidence intervals that widen under staleness, credit stress, and out-of-distribution (OOD) exposure.

## 2. Solution Approach with Use Case
From a fixed-income desk perspective, execution runs in four stages:
1. **Ingestion:** Accepts term sheets (`BondSpec`), stale trade metadata, covenant disclosures, and a sovereign zero curve.
2. **Qualitative Credit Extraction:** Calls Gemini (`gemini-4-hydrogen` via `google-genai` Interactions API, `store=False`) for bounded covenant, subordination, and event-risk signals, falling back deterministically offline when `GEMINI_API_KEY` is unset.
3. **Spread & Uncertainty Inference:** Predicts conditional credit spread quantiles and calibrates bands via Locally-Weighted Conformalized Quantile Regression (LW-CQR).
4. **Deterministic Pricing:** Maps calibrated spreads into clean/dirty price intervals, duration, convexity, DV01, confidence grades (`HIGH`–`REVIEW_REQUIRED`), and desk memos.

**Trade-Off Rationale:** Modeling credit spread ($s$) rather than raw price ensures benchmark curve shifts update valuations immediately without retraining, while strict price-yield monotonicity transfers conformal coverage losslessly to price space.

## 3. User Interface Design
Provides three interfaces: (a) single-command CLI (`make run`) generating JSON valuations and a dark-mode HTML Desk Dashboard (`artifacts/valuation_report.html`) with reliability curves, subgroup metrics, and filterable confidence grades; (b) JSON portfolio batch scoring (`valuate`); and (c) a thread-safe FastAPI service (`/v1/valuate`, `/v1/valuate/batch`).

## 4. System Architecture & Technical Approach
Given sovereign zero rate $r_{\text{rf}}(T)$ from a Nelson-Siegel-Svensson (NSS) curve, yield is $y = r_{\text{rf}}(T) + s/10^4$. Nine `HistGradientBoostingRegressor` models (pinball loss) estimate $\hat{q}_{0.5}(x)$ and conditional bounds $(\hat{q}_{\alpha/2}(x), \hat{q}_{1-\alpha/2}(x))$ for $\alpha \in \{0.50, 0.20, 0.10, 0.05\}$. On a calibration split, normalized conformity scores are $E_i = \max(\hat{q}_{\alpha/2}(X_i) - s_i, s_i - \hat{q}_{1-\alpha/2}(X_i)) / \sigma_{\text{liq}}(X_i)$, where $\sigma_{\text{liq}}(x)$ (`LiquidityOODScaler`) combines trade staleness, quote dispersion, kNN OOD distance, and Gemini's uncertainty multiplier. Finite-sample quantile $\hat{Q}_{1-\alpha}$ at rank $\lceil (1-\alpha)(n_{\text{cal}}+1) \rceil$ yields spread bands $[\hat{s}_{\text{lo}}, \hat{s}_{\text{hi}}]$. Because $P(y)$ strictly decreases in $y$, $[P(r_{\text{rf}} + \hat{s}_{\text{hi}}/10^4), P(r_{\text{rf}} + \hat{s}_{\text{lo}}/10^4)]$ preserves exact $(1-\alpha)$ coverage in clean-price space while capturing convexity asymmetry.

## 5. Invariants, Concurrency & Edge Conditions
- **Financial Parity:** Exact $P_{\text{dirty}} = P_{\text{clean}} + AI$ across ACT/365F, ACT/360, 30/360, and ACT/ACT; coupon-date par parity ($<10^{-6}$); $\partial P/\partial y < 0$, positive convexity, and Brent YTM round-trip ($<10^{-9}$).
- **Statistical Invariants:** Outward nested projection anchored at $\hat{q}_{0.5}$ guarantees zero quantile crossing ($I_{50\%} \subseteq I_{80\%} \subseteq I_{90\%} \subseteq I_{95\%}$) and spread-price coverage parity.
- **Adversarial & Concurrency Resilience:** Prompt-injection phrases are sanitized and outputs hard-clamped (`[-25, +150]` bps); malformed LLM JSON triggers safe fallback; stress tests verify zero-coupon, 1000-day stale, unseen-sector, and $\pm 500$ bps curve shocks with zero NaN/Inf; `RLock`-guarded inference ensures bit-identical 8-thread parity.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on Python 3.12 CPU (`n_train=1600`, `n_cal=600`, `n_test=600`, Student-t fat-tailed synthetic corporate bond universe, offline mode):
- **Accuracy:** Spread MAE `27.42 bps` (RMSE `49.39 bps`); Clean Price MAE `1.0616` per 100 face (RMSE `1.9494`).
- **Calibration (ECE = 0.71%):** Empirical spread/price coverages — 50%: `49.83%/49.83%` (`43.5 bps` width), 80%: `79.33%/79.33%` (`91.1 bps`), 90%: `89.17%/89.17%` (`130.5 bps`), 95%: `93.83%/93.83%` (`179.1 bps`); zero crossings; Spearman $\rho(\text{staleness}, \text{width}_{90}) = 0.658$ (rating-stratified `0.728`).
- **Throughput:** Vectorized batch `442.0 bonds/sec`; single-bond P50 `131.3 ms`, P95 `165.6 ms`; end-to-end runtime `55.36s` (<180s mandate).

## 7. Trade-Off Analysis & Scalability Limits
`HistGradientBoostingRegressor` prioritizes fast CPU training and tabular non-linearity over deep ensembles, while split LW-CQR trades calibration sample allocation for $O(1)$ inference calibration. **10x Scale Bottlenecks & Remediation:** (1) Single-row scikit-learn OpenMP overhead (`131 ms` P50 vs `2.3 ms`/bond batched) — remediate via ONNX Runtime/Treelite compilation and `OMP_NUM_THREADS=1` micro-batching; (2) Synchronous Gemini API calls — remediate via async batched calls with Redis content-hash caching; (3) Exact kNN OOD lookup — replace with HNSW (Qdrant/FAISS).

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Google Gemini (`gemini-4-hydrogen` via `google-genai` Interactions API for runtime qualitative extraction; Gemini AI assistant for architecture prototyping and test scaffolding).
- **Caught Defect & Fix:** Initial conformal calibration used naive $(1-\alpha)$ empirical quantiles without outward nested projection, causing occasional quantile crossings on sparse extreme spreads and finite-sample under-coverage. Fixed by enforcing finite-sample rank $\lceil (1-\alpha)(n_{\text{cal}}+1) \rceil$ and median-anchored outward nested projection prior to price bijection, plus `OMP_NUM_THREADS=1` container tuning.
