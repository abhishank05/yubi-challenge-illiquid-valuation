"""Generates a self-contained dark-mode HTML Desk Valuation & Calibration Dashboard."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, Sequence

from src.schemas import ValuationResult


def generate_html_dashboard(
    benchmarks: Dict[str, Any],
    valuations: Sequence[ValuationResult],
    output_path: Path,
) -> Path:
    """Write a standalone dark-mode HTML report to `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    levels = benchmarks["levels"]
    subgroups = benchmarks["liquidity_subgroups"]

    # Build inline SVG calibration reliability plot (nominal vs empirical coverage)
    svg_w, svg_h, pad = 420, 260, 42
    plot_w = svg_w - 2 * pad
    plot_h = svg_h - 2 * pad

    def _xy(nom: float, emp: float) -> tuple[float, float]:
        x = pad + nom * plot_w
        y = svg_h - pad - emp * plot_h
        return x, y

    pts_spread = []
    pts_price = []
    dots_svg = []
    for label in ("50%", "80%", "90%", "95%"):
        row = levels[label]
        nom = float(row["nominal"])
        emp_s = float(row["spread_coverage"])
        emp_p = float(row["price_coverage"])
        xs, ys = _xy(nom, emp_s)
        xp, yp = _xy(nom, emp_p)
        pts_spread.append(f"{xs:.1f},{ys:.1f}")
        pts_price.append(f"{xp:.1f},{yp:.1f}")
        dots_svg.append(
            f'<circle cx="{xs:.1f}" cy="{ys:.1f}" r="5" fill="#38bdf8" />'
            f'<text x="{xs + 7:.1f}" y="{ys - 6:.1f}" fill="#cbd5e1" font-size="11">'
            f'{label}: {emp_s * 100:.1f}%</text>'
        )

    x0, y0 = _xy(0.40, 0.40)
    x1, y1 = _xy(1.00, 1.00)
    calibration_svg = f"""
    <svg viewBox="0 0 {svg_w} {svg_h}" width="100%" height="260" role="img" aria-label="Calibration Reliability Curve">
      <rect x="{pad}" y="{pad}" width="{plot_w}" height="{plot_h}" fill="#0b1220" stroke="#1e293b" />
      <line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#64748b" stroke-dasharray="5,5" stroke-width="1.5" />
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{' '.join(pts_spread)}" />
      <polyline fill="none" stroke="#34d399" stroke-width="1.5" stroke-dasharray="3,3" points="{' '.join(pts_price)}" />
      {''.join(dots_svg)}
      <text x="{svg_w / 2}" y="{svg_h - 10}" text-anchor="middle" fill="#94a3b8" font-size="11">Nominal Confidence Level</text>
      <text x="14" y="{svg_h / 2}" text-anchor="middle" fill="#94a3b8" font-size="11" transform="rotate(-90 14 {svg_h / 2})">Empirical Coverage</text>
    </svg>
    """

    level_rows_html = []
    for label in ("50%", "80%", "90%", "95%"):
        r = levels[label]
        level_rows_html.append(
            f"<tr>"
            f"<td><strong>{label}</strong></td>"
            f"<td>{r['spread_coverage'] * 100:.2f}%</td>"
            f"<td>{r['price_coverage'] * 100:.2f}%</td>"
            f"<td>{r['mean_spread_width_bps']:.1f} bps</td>"
            f"<td>{r['mean_price_width']:.3f}</td>"
            f"<td>{r['winkler_score_bps']:.1f}</td>"
            f"</tr>"
        )

    subgroup_rows_html = []
    for name, s in subgroups.items():
        bar_w = min(100.0, s["mean_width_90_bps"] / 4.0)
        subgroup_rows_html.append(
            f"<tr>"
            f"<td><code>{html.escape(name)}</code></td>"
            f"<td>{s['count']}</td>"
            f"<td>{s['coverage_90'] * 100:.2f}%</td>"
            f"<td>{s['spread_mae_bps']:.1f} bps</td>"
            f"<td>{s['mean_width_90_bps']:.1f} bps"
            f"<div class='bar-bg'><div class='bar-fill' style='width:{bar_w:.1f}%'></div></div></td>"
            f"</tr>"
        )

    grade_css = {
        "HIGH": "badge-high",
        "MEDIUM": "badge-med",
        "LOW": "badge-low",
        "REVIEW_REQUIRED": "badge-rev",
    }

    blotter_rows_html = []
    for v in valuations[:40]:
        ci90 = v.intervals["90%"]
        badge = grade_css.get(v.confidence_grade.value, "badge-med")
        blotter_rows_html.append(
            f"<tr>"
            f"<td><code>{html.escape(v.bond_id)}</code></td>"
            f"<td>{html.escape(v.rating.value)}</td>"
            f"<td>{html.escape(v.sector)}</td>"
            f"<td>{v.days_since_last_trade:.0f}d</td>"
            f"<td>{v.predicted_spread_bps:.1f}</td>"
            f"<td>[{ci90.spread_lower_bps:.1f}, {ci90.spread_upper_bps:.1f}]</td>"
            f"<td><strong>{v.clean_price:.3f}</strong></td>"
            f"<td>[{ci90.price_lower:.3f}, {ci90.price_upper:.3f}]</td>"
            f"<td>{v.modified_duration:.2f} / {v.dv01:.4f}</td>"
            f"<td><span class='badge {badge}'>{html.escape(v.confidence_grade.value)}</span></td>"
            f"<td class='memo'>{html.escape(v.desk_memo)}</td>"
            f"</tr>"
        )

    ece_pct = benchmarks["expected_calibration_error"] * 100.0

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Yubi Illiquid Asset Valuation &amp; LW-CQR Desk Dashboard</title>
<style>
  :root {{
    --bg: #070b14;
    --card: #0f172a;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }}
  h1, h2, h3 {{ margin: 0 0 12px 0; font-weight: 600; }}
  .subtitle {{ color: var(--muted); margin-bottom: 24px; font-size: 14px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px;
    margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 24px; font-weight: 700; margin-top: 4px; color: var(--accent); }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 18px;
    margin-bottom: 22px;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px;
    overflow-x: auto;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }}
  td.memo {{ white-space: normal; min-width: 280px; color: var(--muted); font-size: 12px; }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
  }}
  .badge-high {{ background: rgba(52, 211, 153, 0.16); color: var(--green); border: 1px solid rgba(52, 211, 153, 0.35); }}
  .badge-med {{ background: rgba(56, 189, 248, 0.16); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.35); }}
  .badge-low {{ background: rgba(251, 191, 36, 0.16); color: var(--amber); border: 1px solid rgba(251, 191, 36, 0.35); }}
  .badge-rev {{ background: rgba(248, 113, 113, 0.16); color: var(--red); border: 1px solid rgba(248, 113, 113, 0.35); }}
  .bar-bg {{ width: 100%; height: 6px; background: #1e293b; border-radius: 4px; margin-top: 4px; }}
  .bar-fill {{ height: 6px; background: linear-gradient(90deg, #38bdf8, #818cf8); border-radius: 4px; }}
  input.search {{
    background: #0b1220;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 12px;
    margin-bottom: 12px;
    width: 280px;
  }}
</style>
</head>
<body>
  <h1>Illiquid Fixed-Income Valuation &amp; Uncertainty Calibration Desk</h1>
  <div class="subtitle">
    Problem 2 | Hybrid Multi-Quantile GBDT + Locally-Weighted Conformalized Quantile Regression (LW-CQR) + Gemini Credit Signals
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Out-of-Sample Spread MAE</div><div class="kpi-val">{benchmarks['spread_mae_bps']:.2f} bps</div></div>
    <div class="kpi"><div class="kpi-label">Clean Price MAE</div><div class="kpi-val">{benchmarks['clean_price_mae']:.4f}</div></div>
    <div class="kpi"><div class="kpi-label">Expected Calibration Error</div><div class="kpi-val">{ece_pct:.2f}%</div></div>
    <div class="kpi"><div class="kpi-label">90% Coverage (Spread / Price)</div><div class="kpi-val">{levels['90%']['spread_coverage'] * 100:.1f}% / {levels['90%']['price_coverage'] * 100:.1f}%</div></div>
    <div class="kpi"><div class="kpi-label">Batch Throughput</div><div class="kpi-val">{benchmarks['batch_throughput_bonds_per_sec']:.0f} bonds/s</div></div>
    <div class="kpi"><div class="kpi-label">Quantile Crossings</div><div class="kpi-val" style="color:var(--green)">{benchmarks['zero_crossing_violations']}</div></div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h3>Multi-Level Calibration Reliability</h3>
      {calibration_svg}
      <table>
        <thead><tr><th>Level</th><th>Spread Cov</th><th>Price Cov</th><th>Mean Spread Width</th><th>Mean Price Width</th><th>Winkler</th></tr></thead>
        <tbody>{''.join(level_rows_html)}</tbody>
      </table>
    </div>
    <div class="card">
      <h3>Liquidity Regime Calibration (90% Interval)</h3>
      <p class="subtitle" style="margin-bottom:12px;">
        Heteroscedastic LW-CQR automatically widens uncertainty bounds as staleness rises
        (Ceteris Paribus &amp; Rating-Stratified Spearman &rho; = {benchmarks['spearman_stale_width90_rating_stratified']:.3f}).
      </p>
      <table>
        <thead><tr><th>Regime</th><th>Count</th><th>90% Coverage</th><th>Spread MAE</th><th>Mean 90% Width</th></tr></thead>
        <tbody>{''.join(subgroup_rows_html)}</tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h3>Sample Desk Valuation Blotter</h3>
    <input class="search" id="filterInput" type="text" placeholder="Filter by Bond ID, Rating, Sector, Grade..." onkeyup="filterTable()" />
    <table id="blotterTable">
      <thead>
        <tr>
          <th>Bond ID</th><th>Rating</th><th>Sector</th><th>Stale</th>
          <th>Spread (bps)</th><th>90% Spread Band</th><th>Clean Price</th>
          <th>90% Price Band</th><th>ModDur / DV01</th><th>Grade</th><th>Desk Memo</th>
        </tr>
      </thead>
      <tbody>{''.join(blotter_rows_html)}</tbody>
    </table>
  </div>

<script>
function filterTable() {{
  const q = document.getElementById('filterInput').value.toLowerCase();
  const rows = document.querySelectorAll('#blotterTable tbody tr');
  rows.forEach(r => {{
    r.style.display = r.innerText.toLowerCase().includes(q) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
