# Yubi Engineering Campus Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

A deterministic, mathematically calibrated valuation and risk-analytics engine for non-actively traded corporate bonds, private placements, and stale fixed-income instruments.

## Hybrid Architecture

```
BondSpec + Unstructured Covenants + Sovereign NSS Zero Curve
   │
   ├──► Gemini Credit Extractor (google-genai Interactions API, gemini-4-hydrogen, store=False)
   │      └─ Prompt-injection sanitization + hard spread/uncertainty bounds + deterministic offline fallback
   │
   ├──► Feature Pipeline & LiquidityOODScaler
   │      └─ Curve level/slope + stale-trade drift decay + kNN OOD manifold distance + sigma_liq(x)
   │
   ├──► Multi-Quantile HistGradientBoostingRegressor + LW-CQR
   │      └─ Finite-sample conformity rank ceil((1-alpha)*(n_cal+1)) + strict nested projection
   │
   └──► Deterministic Bond Pricing Bijection
          └─ P_clean, P_dirty, AI (ACT/365F, ACT/360, 30/360, ACT/ACT), Duration, Convexity, DV01
          └─ Artifacts: benchmarks.json, sample_valuations.json, valuation_report.html
```

## One-Command Execution

### Local / CI End-to-End Run (< 3 minutes)
```bash
make run
# or directly:
python -m src.cli run
```
Generates:
- `artifacts/benchmarks.json` — Out-of-sample spread/price MAE, ECE, Winkler scores, subgroup calibration, and latency/throughput metrics.
- `artifacts/sample_valuations.json` — Detailed `ValuationResult` payloads with calibrated 50%/80%/90%/95% intervals and desk memos.
- `artifacts/valuation_report.html` — Self-contained dark-mode Desk Valuation & Calibration Dashboard.

### Docker Execution (Offline Deterministic or Live Gemini)

**Offline deterministic mode (no API key required):**
```bash
docker build -t yubi-p2 .
docker run --rm -v "$(pwd)/artifacts:/app/artifacts" yubi-p2
```

**Live Gemini Interactions API mode (`gemini-4-hydrogen`):**
```bash
docker run --rm -e GEMINI_API_KEY="$GEMINI_API_KEY" -e GEMINI_MODEL=gemini-4-hydrogen -v "$(pwd)/artifacts:/app/artifacts" yubi-p2
```

### Automated Invariant & Adversarial Test Suite
```bash
make test
# or directly:
python -m pytest -v tests/
```

### Real-Time Valuation Microservice & Batch CLI
```bash
# Start FastAPI server (/health, /v1/valuate, /v1/valuate/batch)
make serve

# Score an external portfolio JSON
python -m src.cli valuate --input portfolio.json --output artifacts/portfolio_valuations.json
```

## Directory Layout
```
yubi-challenge-illiquid-valuation/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── src/
│   ├── schemas.py
│   ├── cli.py
│   ├── pricing/
│   │   ├── yield_curve.py
│   │   └── bond_math.py
│   ├── llm/
│   │   └── gemini_extractor.py
│   ├── data/
│   │   └── market_simulator.py
│   ├── models/
│   │   ├── features.py
│   │   └── cqr_pricer.py
│   ├── evaluation/
│   │   └── benchmarks.py
│   ├── reporting/
│   │   └── dashboard.py
│   └── api/
│       └── server.py
└── tests/
    ├── test_bond_math_invariants.py
    ├── test_cqr_calibration_invariants.py
    ├── test_gemini_and_adversarial.py
    └── test_end_to_end_pipeline.py
```
