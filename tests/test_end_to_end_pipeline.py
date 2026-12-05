"""End-to-end pipeline, artifact generation, ECE, and throughput guardrail tests."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.server import create_app
from src.cli import run_end_to_end
from src.data.market_simulator import generate_market_dataset
from src.llm.gemini_extractor import GeminiCreditExtractor
from src.models.cqr_pricer import IlliquidBondCQRPricer
from src.pricing.yield_curve import NSSParams, YieldCurve
from src.schemas import BondSpec, CreditRating


def test_end_to_end_pipeline_artifacts_and_guardrails(tmp_path: Path) -> None:
    summary = run_end_to_end(
        n_train=450,
        n_cal=200,
        n_test=200,
        output_dir=tmp_path,
        offline=True,
    )

    bench_file = tmp_path / "benchmarks.json"
    vals_file = tmp_path / "sample_valuations.json"
    html_file = tmp_path / "valuation_report.html"

    assert bench_file.exists() and bench_file.stat().st_size > 100
    assert vals_file.exists() and vals_file.stat().st_size > 500
    assert html_file.exists() and "<html" in html_file.read_text(encoding="utf-8").lower()

    loaded = json.loads(bench_file.read_text(encoding="utf-8"))
    assert loaded["zero_crossing_violations"] == 0
    assert loaded["nested_interval_violations"] == 0
    assert loaded["expected_calibration_error"] < 0.06
    assert loaded["batch_throughput_bonds_per_sec"] > 50.0
    assert loaded["total_pipeline_runtime_sec"] < 120.0


def test_fastapi_service_endpoints() -> None:
    curve = YieldCurve(NSSParams())
    train_obs = generate_market_dataset(n_samples=250, curve=curve, seed=91)
    cal_obs = generate_market_dataset(n_samples=100, curve=curve, seed=92)
    pricer = IlliquidBondCQRPricer(extractor=GeminiCreditExtractor(offline=True), max_iter=60)
    pricer.fit(train_obs, cal_obs, curve)

    app = create_app(pricer=pricer, base_curve=curve)
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    bond_payload = BondSpec(
        bond_id="API-TEST-01",
        rating=CreditRating.A,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        settlement_date=date(2026, 6, 15),
        coupon_rate=0.055,
    ).model_dump(mode="json")

    r1 = client.post("/v1/valuate", json={"bond": bond_payload, "curve_shift_bps": 25.0})
    assert r1.status_code == 200
    assert r1.json()["bond_id"] == "API-TEST-01"

    r2 = client.post("/v1/valuate/batch", json={"bonds": [bond_payload], "curve_shift_bps": 0.0})
    assert r2.status_code == 200
    assert r2.json()["count"] == 1

