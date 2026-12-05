"""Single-command CLI for end-to-end training, calibration, benchmarking, valuation, and serving."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

from src.data.market_simulator import generate_market_dataset
from src.evaluation.benchmarks import evaluate_pricer
from src.llm.gemini_extractor import DEFAULT_GEMINI_MODEL, GeminiCreditExtractor
from src.models.cqr_pricer import IlliquidBondCQRPricer
from src.pricing.yield_curve import NSSParams, YieldCurve
from src.reporting.dashboard import generate_html_dashboard
from src.schemas import BondSpec


def run_end_to_end(
    n_train: int = 1600,
    n_cal: int = 600,
    n_test: int = 600,
    output_dir: Path = Path("artifacts"),
    offline: bool = False,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
) -> Dict[str, Any]:
    """Execute end-to-end training, LW-CQR calibration, out-of-sample evaluation, and reporting."""
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)

    curve = YieldCurve(NSSParams())
    use_offline = offline or not bool(os.getenv("GEMINI_API_KEY", "").strip())
    extractor = GeminiCreditExtractor(model=gemini_model, offline=use_offline)
    pricer = IlliquidBondCQRPricer(extractor=extractor)

    train_obs = generate_market_dataset(n_samples=n_train, curve=curve, seed=101)
    cal_obs = generate_market_dataset(n_samples=n_cal, curve=curve, seed=202)
    test_obs = generate_market_dataset(n_samples=n_test, curve=curve, seed=303)

    pricer.fit(train_obs, cal_obs, curve)
    benchmarks = evaluate_pricer(pricer, test_obs, curve)
    sample_valuations = pricer.predict_batch([o.bond for o in test_obs[:50]], curve)

    runtime_sec = round(time.perf_counter() - t_start, 3)
    benchmarks["total_pipeline_runtime_sec"] = runtime_sec
    benchmarks["gemini_mode"] = "offline_deterministic" if use_offline else f"live:{gemini_model}"
    benchmarks["dataset_splits"] = {"n_train": n_train, "n_cal": n_cal, "n_test": n_test}

    bench_path = output_dir / "benchmarks.json"
    vals_path = output_dir / "sample_valuations.json"
    html_path = output_dir / "valuation_report.html"

    bench_path.write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")
    vals_path.write_text(
        json.dumps([v.model_dump(mode="json") for v in sample_valuations], indent=2),
        encoding="utf-8",
    )
    generate_html_dashboard(benchmarks, sample_valuations, html_path)

    return benchmarks


def valuate_portfolio_file(
    input_path: Path,
    output_path: Path,
    offline: bool = False,
    curve_shift_bps: float = 0.0,
) -> int:
    """Train/calibrate pricer and valuate a JSON array of BondSpec objects."""
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) == 0:
        raise ValueError("Input JSON must be a non-empty array of BondSpec objects")

    bonds: List[BondSpec] = [BondSpec.model_validate(item) for item in raw]
    curve = YieldCurve(NSSParams())
    use_offline = offline or not bool(os.getenv("GEMINI_API_KEY", "").strip())
    pricer = IlliquidBondCQRPricer(extractor=GeminiCreditExtractor(offline=use_offline))
    train_obs = generate_market_dataset(n_samples=1200, curve=curve, seed=101)
    cal_obs = generate_market_dataset(n_samples=400, curve=curve, seed=202)
    pricer.fit(train_obs, cal_obs, curve)

    active_curve = curve.shock(curve_shift_bps) if curve_shift_bps != 0.0 else curve
    results = pricer.predict_batch(bonds, active_curve)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([r.model_dump(mode="json") for r in results], indent=2),
        encoding="utf-8",
    )
    return len(results)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="yubi-illiquid-valuation",
        description="Yubi Challenge Problem 2: Illiquid Asset Valuation & LW-CQR Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run full train/calibrate/benchmark/report pipeline")
    p_run.add_argument("--n-train", type=int, default=1600)
    p_run.add_argument("--n-cal", type=int, default=600)
    p_run.add_argument("--n-test", type=int, default=600)
    p_run.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    p_run.add_argument("--offline", action="store_true", help="Force deterministic offline NLP extractor")
    p_run.add_argument("--gemini-model", type=str, default=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))

    p_val = sub.add_parser("valuate", help="Score a JSON portfolio of BondSpec objects")
    p_val.add_argument("--input", type=Path, required=True)
    p_val.add_argument("--output", type=Path, default=Path("artifacts/portfolio_valuations.json"))
    p_val.add_argument("--offline", action="store_true")
    p_val.add_argument("--curve-shift-bps", type=float, default=0.0)

    p_srv = sub.add_parser("serve", help="Start FastAPI valuation microservice")
    p_srv.add_argument("--host", type=str, default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "run":
        summary = run_end_to_end(
            n_train=args.n_train,
            n_cal=args.n_cal,
            n_test=args.n_test,
            output_dir=args.output_dir,
            offline=args.offline,
            gemini_model=args.gemini_model,
        )
        print(json.dumps(summary, indent=2))
    elif args.command == "valuate":
        cnt = valuate_portfolio_file(
            input_path=args.input,
            output_path=args.output,
            offline=args.offline,
            curve_shift_bps=args.curve_shift_bps,
        )
        print(f"Valuated {cnt} bonds -> {args.output}")
    elif args.command == "serve":
        import uvicorn
        from src.api.server import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
