"""Render a DriftReport as a single self-contained HTML page."""

from __future__ import annotations

from html import escape
from pathlib import Path

from driftguard.detector import DriftReport, FeatureDrift
from driftguard.handling.recommend import Recommendation, recommend_actions

_CSS = """
:root { --bg:#ffffff; --fg:#1f2328; --muted:#636c76; --card:#f6f8fa; --line:#d0d7de;
        --ref:#8c959f; --cur:#0969da; --high:#cf222e; --medium:#bc4c00; --low:#9a6700; --ok:#1a7f37; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#0d1117; --fg:#e6edf3; --muted:#9198a1; --card:#161b22; --line:#30363d;
          --ref:#6e7681; --cur:#4493f8; --high:#f85149; --medium:#db6d28; --low:#d29922; --ok:#3fb950; }
}
* { box-sizing: border-box; }
body { margin:0; padding:24px 16px; background:var(--bg); color:var(--fg);
       font:14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 1100px; margin: 0 auto; }
h1 { font-size: 24px; margin: 0 0 4px; } h2 { font-size: 18px; margin: 32px 0 12px; }
.muted { color: var(--muted); }
.cards { display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr)); gap:12px; margin-top:16px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px 16px; }
.card .v { font-size: 22px; font-weight: 600; }
table { width:100%; border-collapse:collapse; }
th, td { text-align:left; padding:8px; border-bottom:1px solid var(--line); vertical-align:top; }
th { color: var(--muted); font-weight: 600; }
.wrap { overflow-x:auto; }
.pill { display:inline-block; padding:1px 8px; border-radius:999px; font-size:12px; font-weight:600;
        border:1px solid currentColor; }
.high { color: var(--high); } .medium { color: var(--medium); } .low { color: var(--low); }
.none, .ok { color: var(--ok); }
.legend span { display:inline-block; width:10px; height:10px; border-radius:2px; margin:0 4px 0 12px; }
ul.recs { padding-left: 18px; } ul.recs li { margin-bottom: 6px; }
svg { display:block; max-width:100%; }
"""


def _histogram_svg(feature: FeatureDrift, width: int = 260, height: int = 70) -> str:
    hist = feature.stats.get("histogram")
    if not hist or not hist["labels"]:
        return ""
    ref, cur = hist["reference"], hist["current"]
    n = len(ref)
    top = max(max(ref), max(cur), 1e-9)
    slot = width / n
    bar = max(slot / 2 - 1, 1)
    parts = [f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" '
             f'aria-label="Reference vs current distribution of {escape(feature.name)}">']
    for i, (label, r, c) in enumerate(zip(hist["labels"], ref, cur)):
        x = i * slot
        for offset, value, color in ((0, r, "var(--ref)"), (bar, c, "var(--cur)")):
            h = value / top * (height - 4)
            parts.append(f'<rect x="{x + offset:.1f}" y="{height - h:.1f}" width="{bar:.1f}" height="{h:.1f}" '
                         f'fill="{color}"><title>{escape(str(label))}: {value:.1%}</title></rect>')
    parts.append("</svg>")
    return "".join(parts)


def _fmt(value: float | None, spec: str = ".3f") -> str:
    return "–" if value is None else format(value, spec)


def render_html(
    report: DriftReport,
    recommendations: list[Recommendation] | None = None,
    title: str = "Data drift report",
) -> str:
    recs = recommendations if recommendations is not None else recommend_actions(report)
    verdict = '<span class="pill high">DRIFT</span>' if report.dataset_drift else '<span class="pill ok">STABLE</span>'

    rows = []
    for name in report.to_frame()["feature"]:
        f = report.features[name]
        extra = []
        if f.stats.get("unseen_categories"):
            extra.append("unseen: " + ", ".join(map(str, f.stats["unseen_categories"][:5])))
        miss_ref, miss_cur = f.stats.get("missing_rate_reference", 0), f.stats.get("missing_rate_current", 0)
        if abs(miss_cur - miss_ref) > 0.01:
            extra.append(f"missing {miss_ref:.1%} → {miss_cur:.1%}")
        tests = ", ".join(f"{t.test}={t.statistic:.3g}" for t in f.tests if t.test != "psi")
        rows.append(
            "<tr>"
            f"<td><strong>{escape(f.name)}</strong><div class='muted'>{f.kind.value}</div></td>"
            f"<td><span class='pill {f.severity.value}'>{f.severity.value if f.drift else 'stable'}</span></td>"
            f"<td>{f.psi:.3f}</td><td>{f.adjusted_p_value:.2e}</td>"
            f"<td class='muted'>{escape(tests)}<div>{escape('; '.join(extra))}</div></td>"
            f"<td>{_histogram_svg(f)}</td>"
            "</tr>"
        )

    multi = "".join(
        f"<tr><td>{escape(t.test)}</td><td>{t.statistic:.4f}</td><td>{_fmt(t.p_value, '.3g')}</td>"
        f"<td><span class='pill {'high' if t.drift else 'ok'}'>{'drift' if t.drift else 'stable'}</span></td></tr>"
        for t in report.multivariate
    )
    multi_section = (
        "<h2>Multivariate tests</h2><div class='wrap'><table><tr><th>Test</th><th>Statistic</th>"
        f"<th>p-value</th><th>Result</th></tr>{multi}</table></div>"
    ) if multi else ""

    rec_items = "".join(
        f"<li><span class='pill {escape(r.priority)}'>{escape(r.priority)}</span> "
        f"<strong>{escape(r.action)}</strong>"
        f"{' — ' + escape(', '.join(map(str, r.features))) if r.features else ''}"
        f"<div class='muted'>{escape(r.reason)}</div></li>"
        for r in recs
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>{_CSS}</style></head>
<body><main>
<h1>{escape(title)} {verdict}</h1>
<div class="muted">{report.n_reference:,} reference rows vs {report.n_current:,} current rows ·
alpha={report.config.get('alpha')} · correction={escape(str(report.config.get('correction')))} ·
min PSI={report.config.get('min_psi')}</div>
<div class="cards">
  <div class="card"><div class="muted">Drifted features</div><div class="v">{len(report.drifted_features)} / {len(report.features)}</div></div>
  <div class="card"><div class="muted">Drift share</div><div class="v">{report.drift_share:.0%}</div></div>
  <div class="card"><div class="muted">Dataset threshold</div><div class="v">{report.config.get('drift_share', 0):.0%}</div></div>
</div>
<h2>Recommended actions</h2><ul class="recs">{rec_items}</ul>
<h2>Features</h2>
<div class="legend muted">Distribution:<span style="background:var(--ref)"></span>reference<span style="background:var(--cur)"></span>current</div>
<div class="wrap"><table>
<tr><th>Feature</th><th>Status</th><th>PSI</th><th>Adj. p</th><th>Tests</th><th>Distribution</th></tr>
{''.join(rows)}
</table></div>
{multi_section}
</main></body></html>
"""


def save_html(report: DriftReport, path: str | Path, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(report, **kwargs), encoding="utf-8")
    return path
