"""Write engine/output/interface.html: one self-contained page (no network, no build step) to open in a browser.

Reads engine/output/eval.json (evaluate.py) and engine/output/engine_results.json (predict.py).
Usage: python engine/interface.py      (export_dashboard.py also calls it)
"""
import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "engine" / "output"


def _clean(x):
    """JSON-safe: NaN/inf -> None, recursively."""
    if isinstance(x, float):
        return None if (math.isnan(x) or math.isinf(x)) else x
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def build_interface(path=None):
    ev = json.loads((OUT / "eval.json").read_text())
    res = json.loads((OUT / "engine_results.json").read_text())
    data = _clean({"eval": ev, "res": res})
    blob = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", blob)
    path = Path(path) if path else OUT / "interface.html"
    path.write_text(html, encoding="utf-8")
    return path


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Süper Lig Engine</title>
<style>
:root{
  color-scheme:light;
  --page:#f9f9f9; --surface:#ffffff; --ink:#191919; --ink2:#666666; --grid:#e7e7e7; --axis:#c2c2c2;
  --border:rgba(11,11,11,.10); --wash:rgba(11,11,11,.04);
  --s1:#257de0; --s2:#f47230; --s3:#00b894;
  --good:#0aac23; --good-ink:#006c10; --warn:#fbb315; --crit:#dc3c3d; --crit-ink:#b3282a;
  --mid:#efefef;
}
@media (prefers-color-scheme: dark){
  :root:where(:not([data-theme="light"])){
    color-scheme:dark;
    --page:#0b0b0b; --surface:#191919; --ink:#efefef; --ink2:#9c9c9c; --grid:#303030; --axis:#474747;
    --border:rgba(255,255,255,.10); --wash:rgba(255,255,255,.05);
    --s1:#338ced; --s2:#e76624; --s3:#00a888;
    --good:#0aac23; --good-ink:#53c556; --warn:#fbb315; --crit:#dc3c3d; --crit-ink:#eb6263; --mid:#383838;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --page:#0b0b0b; --surface:#191919; --ink:#efefef; --ink2:#9c9c9c; --grid:#303030; --axis:#474747;
  --border:rgba(255,255,255,.10); --wash:rgba(255,255,255,.05);
  --s1:#338ced; --s2:#e76624; --s3:#00a888;
  --good:#0aac23; --good-ink:#53c556; --warn:#fbb315; --crit:#dc3c3d; --crit-ink:#eb6263; --mid:#383838;
}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--surface);border-bottom:1px solid var(--border)}
.bar{max-width:1240px;margin:0 auto;padding:10px 20px;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
.brand{font-weight:650;font-size:15px}
nav{display:flex;gap:2px;flex-wrap:wrap}
nav a{color:var(--ink2);text-decoration:none;padding:5px 9px;border-radius:6px}
nav a:hover{background:var(--wash);color:var(--ink)}
.theme{margin-left:auto;background:none;border:1px solid var(--border);color:var(--ink);border-radius:6px;padding:4px 10px;cursor:pointer;font:inherit}
main{max-width:1240px;margin:0 auto;padding:20px}
section{margin:0 0 34px}
h2{font-size:18px;margin:0 0 4px}
.sub{color:var(--ink2);margin:0 0 14px;max-width:860px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:16px}
.grid{display:grid;gap:14px}
.g4{grid-template-columns:repeat(auto-fit,minmax(220px,1fr))}
.g3{grid-template-columns:repeat(auto-fit,minmax(330px,1fr))}
.g2{grid-template-columns:repeat(auto-fit,minmax(480px,1fr))}
.tile .lab{color:var(--ink2);font-size:12.5px}
.tile .val{font-size:26px;font-weight:600;margin:2px 0}
.tile .note{color:var(--ink2);font-size:12.5px}
.banner{display:flex;gap:12px;align-items:flex-start;border-radius:10px;padding:14px 16px;border:1px solid var(--border);background:var(--surface);margin-bottom:14px}
.banner .ic{flex:none;width:22px;height:22px;border-radius:50%;display:grid;place-items:center;color:#fff;font-weight:700;font-size:13px}
.banner.closed .ic{background:var(--crit)} .banner.open .ic{background:var(--good)}
.banner b{display:block;margin-bottom:2px}
.status{display:inline-flex;align-items:center;gap:6px;font-size:12.5px}
.status i{width:8px;height:8px;border-radius:50%;display:inline-block}
.tw{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px 8px;text-align:right;border-bottom:1px solid var(--grid);white-space:nowrap}
th{color:var(--ink2);font-weight:500;font-size:12.5px;position:sticky;top:0;background:var(--surface)}
th:first-child,td:first-child,.l{text-align:left}
td.l{white-space:normal;min-width:120px}
.small{font-size:12.5px}
tbody tr:hover{background:var(--wash)}
.muted{color:var(--ink2)} .pos{color:var(--good-ink)} .neg{color:var(--crit-ink)}
.hbar{display:inline-block;height:8px;border-radius:0 4px 4px 0;background:var(--s1);vertical-align:middle;margin-right:6px}
.stack{display:flex;height:10px;width:150px;gap:2px;margin:3px 0 0 auto}
.stack span:first-child{border-radius:2px 0 0 2px} .stack span:last-child{border-radius:0 2px 2px 0}
.legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--ink2);font-size:12.5px;margin:0 0 8px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend i{width:12px;height:3px;border-radius:2px;display:inline-block}
.legend i.dot{width:9px;height:9px;border-radius:50%}
.ctitle{font-weight:600;margin:0 0 2px} .csub{color:var(--ink2);font-size:12.5px;margin:0 0 8px}
svg text{fill:var(--ink2);font-size:11px;font-family:inherit}
svg .gl{stroke:var(--grid);stroke-width:1}
svg .ax{stroke:var(--axis);stroke-width:1}
.tip{position:fixed;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--border);border-radius:8px;padding:7px 9px;font-size:12.5px;box-shadow:0 4px 18px rgba(0,0,0,.15);display:none;z-index:20;max-width:280px}
.tip b{font-weight:600}
details summary{cursor:pointer;color:var(--ink2);margin-top:8px}
.pill{display:inline-block;padding:1px 7px;border-radius:999px;border:1px solid var(--border);font-size:12px}
ul.tight{margin:6px 0;padding-left:18px} ul.tight li{margin:3px 0}
</style>
</head>
<body>
<header><div class="bar">
  <div class="brand">Süper Lig Engine</div>
  <nav>
    <a href="#overview">Overview</a><a href="#next">Next matchweek</a><a href="#corners">Corners</a><a href="#season">Season</a>
    <a href="#market">Model vs market</a><a href="#calibration">Calibration</a><a href="#betting">Betting backtest</a>
    <a href="#teams">Teams</a><a href="#method">Method</a>
  </nav>
  <button class="theme" id="theme" type="button">Theme</button>
</div></header>
<main>
<section id="overview">
  <div id="banner"></div>
  <div class="grid g4" id="tiles"></div>
</section>

<section id="next">
  <h2>Next matchweek</h2>
  <p class="sub" id="next-sub"></p>
  <div class="legend"><span><i class="dot" style="background:var(--s1)"></i>Home</span><span><i class="dot" style="background:var(--mid);outline:1px solid var(--axis)"></i>Draw</span><span><i class="dot" style="background:var(--s2)"></i>Away</span></div>
  <div class="card tw"><table id="next-table"></table></div>
  <details><summary>More markets per match (goal lines, cards, corners)</summary><div class="card tw" style="margin-top:8px"><table id="next-more"></table></div></details>
</section>

<section id="corners">
  <h2>Corners</h2>
  <p class="sub" id="corners-sub"></p>
  <div class="legend"><span><i class="dot" style="background:var(--s1)"></i>Home more</span><span><i class="dot" style="background:var(--mid);outline:1px solid var(--axis)"></i>Equal</span><span><i class="dot" style="background:var(--s2)"></i>Away more</span></div>
  <div class="card tw"><table id="corners-table"></table></div>
  <details><summary>All corner lines (probability · fair odds)</summary><div class="card tw" style="margin-top:8px"><table id="corners-lines"></table></div></details>
  <div class="card tw" style="margin-top:14px"><div class="ctitle">Corner value checks</div><div class="csub" id="cv-sub"></div><table id="cv-table"></table></div>
  <div class="card tw" style="margin-top:14px"><div class="ctitle">Corner accuracy, all test seasons (log loss, lower is better)</div><div class="csub">Bold = best in column. Team corners, most corners and handicaps are where the model has signal; total corners are barely more predictable than the league average.</div><table id="corners-score"></table></div>
</section>

<section id="season">
  <h2>Season simulation</h2>
  <p class="sub" id="season-sub"></p>
  <div class="card tw"><table id="season-table"></table></div>
</section>

<section id="market">
  <h2>Model vs market</h2>
  <p class="sub">Walk-forward test: each season predicted by models trained only on earlier seasons. Market probabilities have the bookmaker margin removed with Shin's method. Lower is better for log loss, RPS and Brier.</p>
  <div class="card tw"><div class="ctitle">Scoreboard, all test seasons</div><div class="csub">Bold = best in column</div><table id="score-table"></table></div>
  <div class="grid g2" style="margin-top:14px">
    <div class="card"><div class="ctitle">1X2 ranked probability score by season</div><div class="csub">Lower is better</div><div class="legend" id="rps-legend"></div><div id="rps-chart"></div></div>
    <div class="card tw"><div class="ctitle">Paired test, per match: model log loss minus market log loss</div><div class="csub">Positive = market better. |t| &gt; 2 is a clear difference.</div><table id="paired-table"></table></div>
  </div>
  <div class="card tw" style="margin-top:14px"><div class="ctitle">Does the model know anything the market doesn't?</div><div class="csub" id="edge-sub"></div><table id="edge-table"></table></div>
</section>

<section id="calibration">
  <h2>Calibration</h2>
  <p class="sub" id="cal-sub"></p>
  <div class="legend"><span><i style="background:var(--s1)"></i>Model, raw</span><span><i style="background:var(--s2)"></i>Model, calibrated</span><span><i style="background:var(--s3)"></i>Market (closing, Shin)</span><span><i style="background:var(--axis)"></i>Perfect calibration</span></div>
  <div class="grid g3" id="cal-grid"></div>
</section>

<section id="betting">
  <h2>Betting backtest</h2>
  <p class="sub" id="bet-sub"></p>
  <div class="card tw"><table id="bet-table"></table></div>
  <div class="grid g2" style="margin-top:14px">
    <div class="card"><div class="ctitle">Cumulative profit, calibrated model at opening odds</div><div class="csub">1-unit stakes, in date order</div><div class="legend"><span><i style="background:var(--s1)"></i>1X2</span><span><i style="background:var(--s2)"></i>Over/Under 2.5</span></div><div id="equity-chart"></div></div>
    <div class="card"><div class="ctitle">ROI by edge threshold</div><div class="csub">A real edge gets more profitable as the threshold rises</div><div class="legend"><span><i style="background:var(--s1)"></i>1X2</span><span><i style="background:var(--s2)"></i>Over/Under 2.5</span></div><div id="thr-chart"></div></div>
  </div>
  <div class="card tw" style="margin-top:14px"><div class="ctitle">Baseline: back every outcome at average closing odds</div><div class="csub">What the margin and the favourite–longshot bias cost before any model is involved</div><table id="base-table"></table></div>
</section>

<section id="teams">
  <h2>Team ratings</h2>
  <p class="sub">Elo rating points; attack and defence are Dixon-Coles multipliers (1 = league average; lower defence is better). Rates are each team's long-run value relative to the league average.</p>
  <div class="card tw"><table id="teams-table"></table></div>
</section>

<section id="method">
  <h2>Method and limits</h2>
  <div class="card" id="method-body"></div>
</section>
</main>
<div class="tip" id="tip"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
(function(){
const D = JSON.parse(document.getElementById('data').textContent);
const EV = D.eval, R = D.res, CAL = "Ensemble (calibrated)", MCAL = "Opening odds, calibrated";
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pct = (x, d=0) => x == null ? '–' : (100*x).toFixed(d) + '%';
const spct = (x, d=1) => x == null ? '–' : (x >= 0 ? '+' : '−') + Math.abs(100*x).toFixed(d) + '%';
const num = (x, d=2) => x == null ? '–' : Number(x).toFixed(d);
const sgn = (x, d=3) => x == null ? '–' : (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(d);
const cls = x => x == null ? '' : (x > 0 ? 'pos' : x < 0 ? 'neg' : '');
const NAMES = {"Ensemble+market blend":"Calibrated ensemble + odds blend","Deep":"Deep network (GRU)","GBM":"Gradient boosting",
  "GBM+market":"Gradient boosting + odds","DixonColes":"Dixon-Coles"};
const nm = m => NAMES[m] || m;
const season = s => s === 'all' ? 'All' : '20' + s.slice(0,2) + '/' + s.slice(2);

// theme toggle
const root = document.documentElement;
$('theme').onclick = () => {
  const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
};

// tooltip
const tip = $('tip');
function showTip(e, html){ tip.innerHTML = html; tip.style.display = 'block';
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14;
  if (y + h > innerHeight - 8) y = e.clientY - h - 14;
  tip.style.left = x + 'px'; tip.style.top = y + 'px'; }
function hideTip(){ tip.style.display = 'none'; }

function table(el, cols, rows){
  const th = cols.map(c => `<th class="${c.l ? 'l' : ''}" scope="col">${c.h}</th>`).join('');
  const tb = rows.map(r => '<tr>' + cols.map(c => `<td class="${(c.l ? 'l ' : '') + (c.c ? c.c(r) : '')}">${c.f(r)}</td>`).join('') + '</tr>').join('');
  el.innerHTML = `<thead><tr>${th}</tr></thead><tbody>${tb}</tbody>`;
}

// ---------- generic SVG chart: lines with dots, optional diagonal, zero line, hover ----------
function chart(el, o){
  const W = el.clientWidth || 460, H = o.height || 240, m = {l:46, r:14, t:10, b:30};
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const X = v => m.l + (v - o.x.min) / (o.x.max - o.x.min) * iw;
  const Y = v => m.t + ih - (v - o.y.min) / (o.y.max - o.y.min) * ih;
  let s = `<svg width="${W}" height="${H}" role="img" aria-label="${esc(o.label || '')}">`;
  for (const t of o.y.ticks) s += `<line class="gl" x1="${m.l}" x2="${W-m.r}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${m.l-6}" y="${Y(t)+4}" text-anchor="end">${o.y.fmt(t)}</text>`;
  for (const t of o.x.ticks) s += `<text x="${X(t)}" y="${H-10}" text-anchor="middle">${o.x.fmt(t)}</text>`;
  s += `<line class="ax" x1="${m.l}" x2="${W-m.r}" y1="${m.t+ih}" y2="${m.t+ih}"/>`;
  if (o.zero && o.y.min < 0 && o.y.max > 0) s += `<line class="ax" x1="${m.l}" x2="${W-m.r}" y1="${Y(0)}" y2="${Y(0)}"/>`;
  if (o.diag) s += `<line stroke="var(--axis)" stroke-width="1.5" x1="${X(o.x.min)}" y1="${Y(o.x.min)}" x2="${X(o.x.max)}" y2="${Y(o.x.max)}"/>`;
  const pts = [];
  o.series.forEach((se, si) => {
    const p = se.points.filter(q => q[1] != null);
    if (p.length > 1) s += `<path d="${p.map((q,i) => (i ? 'L' : 'M') + X(q[0]).toFixed(1) + ',' + Y(q[1]).toFixed(1)).join('')}" fill="none" stroke="${se.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    if (se.dots !== false) p.forEach(q => s += `<circle cx="${X(q[0])}" cy="${Y(q[1])}" r="4.5" fill="${se.color}" stroke="var(--surface)" stroke-width="2"/>`);
    else if (p.length) { const q = p[p.length-1]; s += `<circle cx="${X(q[0])}" cy="${Y(q[1])}" r="4.5" fill="${se.color}" stroke="var(--surface)" stroke-width="2"/>`; }
    p.forEach(q => pts.push({x:X(q[0]), y:Y(q[1]), se, q}));
  });
  s += `<rect x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent" class="hit"/>`;
  s += `<line class="xh" x1="0" x2="0" y1="${m.t}" y2="${m.t+ih}" stroke="var(--axis)" stroke-width="1" style="display:none"/></svg>`;
  el.innerHTML = s;
  const svg = el.querySelector('svg'), hit = svg.querySelector('.hit'), xh = svg.querySelector('.xh');
  hit.addEventListener('mousemove', e => {
    const r = svg.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    if (o.crosshair) {
      // nearest x across series, list each series' value there
      let best = null; for (const p of pts) if (!best || Math.abs(p.x - mx) < Math.abs(best.x - mx)) best = p;
      if (!best) return;
      xh.setAttribute('x1', best.x); xh.setAttribute('x2', best.x); xh.style.display = '';
      const rows = o.series.map(se => { const q = se.points.find(q => q[0] === best.q[0]);
        return q && q[1] != null ? `<div><span class="status"><i style="background:${se.color}"></i>${esc(se.name)}: <b>${o.tipY(q[1], q)}</b></span></div>` : ''; }).join('');
      showTip(e, `<div class="muted">${o.tipX(best.q[0], best.q)}</div>${rows}`);
    } else {
      let best = null, bd = 1e9; for (const p of pts) { const d = Math.hypot(p.x - mx, p.y - my); if (d < bd) { bd = d; best = p; } }
      if (!best || bd > 28) return hideTip();
      showTip(e, `<span class="status"><i style="background:${best.se.color}"></i><b>${esc(best.se.name)}</b></span><div>${o.tip(best.q)}</div>`);
    }
  });
  hit.addEventListener('mouseleave', () => { hideTip(); xh.style.display = 'none'; });
}
function niceTicks(min, max, n){ const span = max - min, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1,2,2.5,5,10].map(k => k*mag).find(k => span / k <= n) || 10*mag; const t = [];
  for (let v = Math.ceil(min/step)*step; v <= max + 1e-9; v += step) t.push(+v.toFixed(10)); return t; }
const COL = ['var(--s1)','var(--s2)','var(--s3)'];
const redraw = [];
function draw(fn){ redraw.push(fn); fn(); }
let rt; addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => redraw.forEach(f => f()), 150); });

// ---------- overview ----------
const gate = EV.betting_gate || {};
const anyOpen = Object.values(gate).some(g => g.enabled);
const rowAll = m => EV.by_model.find(r => r.model === m && r.season === 'all') || {};
const pc = EV.paired.find(p => p.model === CAL && p.benchmark === 'Bookmaker closing odds' && p.market === '1X2') || {};
const es = (EV.edge[CAL] || {}).edge_slope_1x2 || {};
const betCal = EV.betting.filter(b => b.model === CAL && b.odds === 'opening average odds');
const b1 = betCal.find(b => b.market === '1X2') || {}, b2 = betCal.find(b => b.market === 'Over/Under 2.5') || {};
$('banner').innerHTML = `<div class="banner ${anyOpen ? 'open' : 'closed'}"><div class="ic" aria-hidden="true">${anyOpen ? '✓' : '!'}</div><div>
  <b>${anyOpen ? 'Betting gate open for: ' + Object.keys(gate).filter(k => gate[k].enabled).join(', ') : 'Betting gate closed: no proven edge over the market'}</b>
  ${Object.entries(gate).map(([k, g]) => `<div class="muted">${esc(k)}: ${esc(g.reason)}</div>`).join('')}
  <div class="muted">Suggested stakes stay at 0 until the backtest shows positive closing-line value with its 95% interval above 0 and a positive ROI over ${EV.settings.min_gate_bets}+ bets. The forecasts are still useful as a second opinion.</div></div></div>`;
const tiles = [
  {lab:'1X2 log loss: calibrated model vs closing odds', val:`${num(rowAll(CAL)['1x2_logloss'],3)} vs ${num(rowAll('Bookmaker closing odds')['1x2_logloss'],3)}`, note:`Gap ${sgn(pc.diff)} per match, t = ${num(pc.t,1)} (n = ${pc.n})`},
  {lab:'Edge slope (1X2)', val:num(es.slope,2), note:`± ${num(1.96*es.se,2)}. 1 = the model's disagreements with the market are right, 0 = no information, below 0 = the market is right`},
  {lab:'Closing-line value, 1X2 bets at opening odds', val:spct(b1.clv), note:`95%: ${spct(b1.clv_lo)} to ${spct(b1.clv_hi)}; ${pct(b1.beat_close)} beat the close`},
  {lab:'Backtest ROI at opening odds', val:`${spct(b1.roi)} · ${spct(b2.roi)}`, note:`1X2 (${b1.bets} bets) · O/U 2.5 (${b2.bets} bets), 1-unit stakes`},
];
$('tiles').innerHTML = tiles.map(t => `<div class="card tile"><div class="lab">${t.lab}</div><div class="val">${t.val}</div><div class="note">${t.note}</div></div>`).join('');

// ---------- next week ----------
const T = R.temperature || {}, TM = R.market_temperature || {};
const fetched = (R.next.find(r => r.odds_fetched) || {}).odds_fetched;
const mcRow = EV.by_model.find(r => r.model === MCAL && r.season === 'all') || {};
$('next-sub').innerHTML = `<b>Best estimate</b> = the latest average odds (margin removed with Shin's method) corrected for the favourite–longshot bias (temperature ${num(TM['1x2'],2)}); it was the most accurate forecast in testing (1X2 log loss ${num(mcRow['1x2_logloss'],3)} vs the engine's ${num(rowAll(CAL)['1x2_logloss'],3)}). <b>Engine</b> = the calibrated model, shown as a second opinion: where it disagrees strongly with the market, the market has usually been right. Value checks use the engine against the average odds (EV &gt; ${pct(EV.settings.edge)}). Odds fetched ${esc(fetched || '–')}; page generated ${esc(R.generated)} (Istanbul time).`;
const stack = (h,d,a) => `<div class="stack" role="img" aria-label="home ${pct(h)}, draw ${pct(d)}, away ${pct(a)}"><span style="flex:${h};background:var(--s1)"></span><span style="flex:${d};background:var(--mid);box-shadow:inset 0 0 0 1px var(--axis)"></span><span style="flex:${a};background:var(--s2)"></span></div>`;
const OUTL = {home:'Home', draw:'Draw', away:'Away', over25:'Over 2.5', under25:'Under 2.5'};
table($('next-table'), [
  {h:'Match', l:1, f:r => `<b>${esc(r.home)}</b> – <b>${esc(r.away)}</b><div class="muted small">${esc(r.kickoff || r.date)}${r.started ? ' · <b>started</b>' : ''} · referee ${esc(r.referee)} · rest ${r.rest_home ?? '–'}/${r.rest_away ?? '–'} days</div>`},
  {h:'Best estimate H / D / A', f:r => r.mktcal_p_home == null ? '<span class="muted">no odds</span>' : `${pct(r.mktcal_p_home)} / ${pct(r.mktcal_p_draw)} / ${pct(r.mktcal_p_away)}${stack(r.mktcal_p_home, r.mktcal_p_draw, r.mktcal_p_away)}<div class="muted small">odds ${num(r.odds_home)} / ${num(r.odds_draw)} / ${num(r.odds_away)} · margin ${spct((r.overround_1x2||1)-1)}</div>`},
  {h:'Engine H / D / A', f:r => `${pct(r.p_home)} / ${pct(r.p_draw)} / ${pct(r.p_away)}${stack(r.p_home, r.p_draw, r.p_away)}`},
  {h:'Over 2.5<br>best / engine', f:r => `${pct(r.mktcal_p_over25)} / ${pct(r['p_goals_over_2.5'])}`},
  {h:'BTTS', f:r => pct(r.p_btts)},
  {h:'Likeliest scores', l:1, f:r => `<span class="small">${(r.top3 || '').split(' · ').map(esc).join('<br>')}</span>`},
  {h:'Value check', l:1, f:r => {
    const out = [];
    for (const [k, mk] of [['1x2', ['home','draw','away']], ['ou25', ['over25','under25']]]) {
      const p = r['pick_' + k];
      const fl = r['flag_' + k];
      if (p) out.push(`<span class="pill">${OUTL[p]} @ ${num(r['odds_' + p])}</span> <span class="small">EV ${spct(r['ev_' + p])} · ${
        fl ? `<b>${esc(fl)}</b>: no stake` : r['gate_' + k] === 'open' ? 'stake ' + pct(r['stake_' + k], 1) : 'gate closed: no stake'}</span>`);
      else if (fl === 'started') out.push('<span class="muted small">started: no picks</span>');
    }
    return out.length ? out.join('<br>') : '<span class="muted">none above threshold</span>';
  }},
], R.next);
const more = [{h:'Match', l:1, f:r => `${esc(r.home)} – ${esc(r.away)}`},
  {h:'xG home / away', f:r => `${num(r.xg_home)} / ${num(r.xg_away)}`},
  {h:'1X / X2', f:r => `${pct(r.p_1x)} / ${pct(r.p_x2)}`},
  ...[1.5, 3.5].map(l => ({h:`Over ${l}`, f:r => pct(r['p_goals_over_' + l])})),
  {h:'Score if H / D / A', f:r => `${esc(r.score_if_home)} / ${esc(r.score_if_draw)} / ${esc(r.score_if_away)}`},
  {h:'Cards', f:r => num(r.cards_total,1)}, {h:'Cards over 4.5', f:r => pct(r['p_cards_over_4.5'])},
  {h:'Corners', f:r => num(r.corners_total,1)}, {h:'Corners over 9.5', f:r => pct(r['p_corners_over_9.5'])},
  {h:'Market (Shin, uncorrected) H / D / A', f:r => r.mkt_p_home == null ? '–' : `${pct(r.mkt_p_home)} / ${pct(r.mkt_p_draw)} / ${pct(r.mkt_p_away)}`},
  {h:'Raw engine H / D / A', f:r => `${pct(r.p_home_raw)} / ${pct(r.p_draw_raw)} / ${pct(r.p_away_raw)}`}];
table($('next-more'), more, R.next);

// ---------- corners ----------
const CD = R.corner_dispersion || {};
const fo = p => p == null || p <= 0 ? '–' : (1 / p).toFixed(2);
const pf = p => `${pct(p)} <span class="muted small">${fo(p)}</span>`;
$('corners-sub').innerHTML = `Expected corners from the deep network and Dixon-Coles-style corner ratings (team corner attack and defence), averaged. Home and away corners are negatively correlated (about −0.2: when one side attacks, the other doesn't), so the page uses a joint model: total corners (negative binomial, dispersion ${num(CD.alpha_total,3)}) split between the teams (beta-binomial, concentration ${num(CD.conc,1)}). Each cell shows probability and <span class="muted">fair odds</span> (1 / probability): a bookmaker price above the fair odds is value according to the model.`;
table($('corners-table'), [
  {h:'Match', l:1, f:r => `<b>${esc(r.home)}</b> – <b>${esc(r.away)}</b><div class="muted small">${esc(r.kickoff || r.date)}</div>`},
  {h:'Expected<br>home – away', f:r => `${num(r.corners_home,1)} – ${num(r.corners_away,1)}<div class="muted small">total ${num(r.corners_total,1)}</div>`},
  {h:'Most corners H / = / A', f:r => `${pct(r.p_most_corners_home)} / ${pct(r.p_most_corners_draw)} / ${pct(r.p_most_corners_away)}${stack(r.p_most_corners_home, r.p_most_corners_draw, r.p_most_corners_away)}<div class="muted small">fair ${fo(r.p_most_corners_home)} / ${fo(r.p_most_corners_draw)} / ${fo(r.p_most_corners_away)}</div>`},
  {h:'Home over 4.5', f:r => pf(r['p_home_corners_over_4.5'])},
  {h:'Away over 4.5', f:r => pf(r['p_away_corners_over_4.5'])},
  {h:'Home −1.5', f:r => pf(r['p_corner_hcap_home_-1.5'])},
  {h:'Away +1.5', f:r => pf(1 - r['p_corner_hcap_home_-1.5'])},
  {h:'Total over 9.5', f:r => pf(r['p_corners_over_9.5'])},
], R.next);
const TL = [7.5, 8.5, 9.5, 10.5, 11.5, 12.5], SL = [2.5, 3.5, 4.5, 5.5, 6.5];
table($('corners-lines'), [{h:'Match', l:1, f:r => `${esc(r.home)} – ${esc(r.away)}`},
  ...TL.map(l => ({h:`Total o${l}`, f:r => pf(r['p_corners_over_' + l])})),
  ...SL.map(l => ({h:`Home o${l}`, f:r => pf(r['p_home_corners_over_' + l])})),
  ...SL.map(l => ({h:`Away o${l}`, f:r => pf(r['p_away_corners_over_' + l])})),
  ...['-2.5', '+1.5', '+2.5'].map(h => ({h:`Home ${h.replace('-', '−')}`, f:r => pf(r['p_corner_hcap_home_' + h])}))], R.next);
const CV = R.corner_values || [];
$('cv-sub').innerHTML = CV.length ? `Model probability vs the prices entered in <code>${esc(R.corner_odds_file)}</code>. Nothing is staked: there is no history of corner odds yet to test the model against. Every entry is logged to <code>data/current/corner_odds_log.csv</code> so that history builds up week by week.`
  : `No corner odds entered. To check prices, add rows to <code>${esc(R.corner_odds_file)}</code> (columns: date, home, away, market = total | home | away | most | handicap, line, selection = over | under | home | draw | away, odds, bookmaker) and run <code>predict.py</code> again. Entries are logged so a corner backtest becomes possible later.`;
const MKT = {total:'Total', home:'Home corners', away:'Away corners', most:'Most corners', handicap:'Handicap (home)'};
table($('cv-table'), CV.length ? [{h:'Match', l:1, f:r => `${esc(r.home)} – ${esc(r.away)}`}, {h:'Market', l:1, f:r => `${MKT[r.market] || esc(r.market)} ${r.line == null ? '' : (r.market === 'handicap' && r.line > 0 ? '+' : '') + r.line} ${esc(r.selection)}`},
  {h:'Odds', f:r => num(r.odds)}, {h:'Bookmaker', l:1, f:r => esc(r.bookmaker)}, {h:'Model', f:r => pct(r.model_p, 1)}, {h:'Fair odds', f:r => num(r.fair_odds)},
  {h:'EV', c:r => cls(r.ev), f:r => spct(r.ev)}, {h:'', l:1, f:r => r.note ? `<b>${esc(r.note)}</b>` : ''}] : [], CV);
const CS = (EV.corners || {}).by_model || [];
const CC = [['home_o4.5','Home o4.5'],['away_o4.5','Away o4.5'],['most_corners','Most corners'],['hcap_home_-1.5','Home −1.5'],['hcap_home_+1.5','Home +1.5'],['total_o8.5','Total o8.5'],['total_o9.5','Total o9.5'],['total_o10.5','Total o10.5']];
const cbest = {}; CC.forEach(([k]) => cbest[k] = Math.min(...CS.map(r => r[k] ?? Infinity)));
const CN = {CornerRatings:'Corner ratings', Ensemble:'Ensemble (deep + corner ratings)'};
table($('corners-score'), [{h:'Model', l:1, f:r => esc(CN[r.model] || nm(r.model))}, ...CC.map(([k, h]) => ({h, f:r => r[k] === cbest[k] ? `<b>${num(r[k],4)}</b>` : num(r[k],4)}))], CS);

// ---------- season ----------
$('season-sub').textContent = `${(R.sims||0).toLocaleString()} simulated seasons over the ${R.remaining} remaining fixtures, using the ensemble's expected goals and a random strength shift per team. Scores follow the same Dixon-Coles distribution as the match prices. Ties broken by head-to-head points, goal difference and goals among the tied teams, then overall goal difference and goals scored.`;
const bar = (x, max=1) => `<span class="hbar" style="width:${Math.max(0, 70 * x / max)}px"></span>${pct(x)}`;
table($('season-table'), [
  {h:'Team', l:1, f:r => esc(r.team)}, {h:'Points', f:r => r.points_now}, {h:'GD', f:r => r.gd_now},
  {h:'Expected points', f:r => num(r.exp_points,1)}, {h:'Expected position', f:r => num(r.exp_position,1)},
  {h:'Title', l:1, f:r => bar(r.p_title)}, {h:'Top 4', l:1, f:r => bar(r.p_top4)}, {h:'Bottom 3', l:1, f:r => bar(r.p_bottom3)},
], R.simulation);

// ---------- model vs market ----------
const ORDER = ["Pinnacle closing odds","Bookmaker closing odds",MCAL,"Bookmaker opening odds","Ensemble+market blend",CAL,"Ensemble","Deep","GBM","GBM+market","DixonColes","League average"];
const sb = EV.by_model.filter(r => r.season === 'all').sort((a,b) => ORDER.indexOf(a.model) - ORDER.indexOf(b.model));
const SC = [['1x2_logloss','1X2 log loss',4],['1x2_rps','1X2 RPS',4],['1x2_brier','1X2 Brier',4],['o25_logloss','O/U 2.5 log loss',4],['cards_dev','Cards deviance',3],['corners_dev','Corners deviance',3]];
const bestOf = {}; SC.forEach(([k]) => bestOf[k] = Math.min(...sb.map(r => r[k] ?? Infinity)));
table($('score-table'), [{h:'Model', l:1, f:r => esc(nm(r.model)) + (r.n && r.n < 1000 ? ` <span class="muted">(n=${r.n})</span>` : '')},
  ...SC.map(([k, h, d]) => ({h, f:r => r[k] == null ? '–' : (r[k] === bestOf[k] ? `<b>${num(r[k], d)}</b>` : num(r[k], d))}))], sb);
const seasons = [...new Set(EV.by_model.filter(r => r.season !== 'all').map(r => r.season))].sort();
const rpsSeries = [['Bookmaker closing odds','Closing odds'],[CAL,'Calibrated ensemble'],['Ensemble','Raw ensemble']].map(([m, label], i) => ({
  name:label, color:COL[i], points:seasons.map((s, j) => [j, (EV.by_model.find(r => r.model === m && r.season === s) || {})['1x2_rps'] ?? null])}));
$('rps-legend').innerHTML = rpsSeries.map(s => `<span><i style="background:${s.color}"></i>${s.name}</span>`).join('');
const allR = rpsSeries.flatMap(s => s.points.map(p => p[1])).filter(v => v != null);
draw(() => chart($('rps-chart'), {label:'RPS by season', series:rpsSeries, crosshair:true,
  x:{min:-0.3, max:seasons.length - 0.7, ticks:seasons.map((_, i) => i), fmt:i => season(seasons[i])},
  y:(() => { const lo = Math.min(...allR) - 0.004, hi = Math.max(...allR) + 0.004; return {min:lo, max:hi, ticks:niceTicks(lo, hi, 4), fmt:v => v.toFixed(3)}; })(),
  tipX:i => season(seasons[i]), tipY:v => v.toFixed(4)}));
table($('paired-table'), [{h:'Model', l:1, f:r => esc(nm(r.model))}, {h:'Benchmark', l:1, f:r => esc(r.benchmark)}, {h:'Market', l:1, f:r => esc(r.market)},
  {h:'n', f:r => r.n}, {h:'Difference', c:r => cls(-r.diff), f:r => sgn(r.diff, 4)}, {h:'t', f:r => num(r.t, 1)}],
  EV.paired.filter(p => p.model === CAL || p.model === MCAL));
const E = EV.edge[CAL] || {};
$('edge-sub').textContent = 'Encompassing test: result regressed on market and model log-odds together. A model weight near 0 (or negative) with p > 0.05 means the model adds nothing to the market. Edge slope: 1 = disagreements fully right, 0 = no information.';
const erows = [['home','Home win'],['draw','Draw'],['away','Away win'],['over25','Over 2.5']].map(([k, l]) => ({l, ...(E['encompass_' + k] || {})}));
table($('edge-table'), [{h:'Outcome', l:1, f:r => r.l}, {h:'Market weight', f:r => num(r.market_coef)}, {h:'Model weight', f:r => num(r.model_coef)}, {h:'p (model)', f:r => num(r.model_p, 3)}],
  [...erows]);
$('edge-table').insertAdjacentHTML('beforeend', `<tbody><tr><td class="l">Edge slope 1X2</td><td colspan="3">${num((E.edge_slope_1x2||{}).slope)} ± ${num(1.96*((E.edge_slope_1x2||{}).se||0))}</td></tr><tr><td class="l">Edge slope O/U 2.5</td><td colspan="3">${num((E.edge_slope_over25||{}).slope)} ± ${num(1.96*((E.edge_slope_over25||{}).se||0))}</td></tr></tbody>`);

// ---------- calibration ----------
const temps = EV.temperature || {};
$('cal-sub').innerHTML = `Out-of-sample predictions in five equal-size groups, predicted vs actual frequency. Slope above 1 = too cautious, below 1 = overconfident. Calibration uses temperature scaling fitted only on earlier seasons (per test season: ${Object.entries(temps).map(([s, t]) => `${season(s)} 1X2 ${num(t['1x2'])}`).join(', ')}).`;
const CL = {home_win:'Home win', draw:'Draw', away_win:'Away win', 'goals_over_2.5':'Over 2.5 goals', btts:'Both teams score', 'cards_over_4.5':'Over 4.5 cards',
  'corners_home_over_4.5':'Home corners over 4.5', 'corners_away_over_4.5':'Away corners over 4.5', most_corners_home:'Home team most corners', 'corners_over_9.5':'Total corners over 9.5'};
const cg = $('cal-grid');
const calCards = Object.entries(EV.calibration_detail || {}).map(([k, d]) => {
  const same = JSON.stringify(d.raw) === JSON.stringify(d.calibrated);
  const div = document.createElement('div'); div.className = 'card';
  div.innerHTML = `<div class="ctitle">${CL[k] || k}</div><div class="csub">${same ? `Not calibrated · slope ${num(d.slope_raw)} (±${num(1.96*d.slope_se_raw)})` : `Slope raw ${num(d.slope_raw)} · calibrated ${num(d.slope_calibrated)}`}</div><div class="c"></div>`;
  cg.appendChild(div); return [k, d, div, same];
});
calCards.forEach(([k, d, div, same]) => {
  const ser = [['raw','Model, raw'],['calibrated','Model, calibrated'],['market','Market']].filter(([s]) => d[s] && !(same && s === 'calibrated')).map(([s, l]) => ({name:l, color:COL[['raw','calibrated','market'].indexOf(s)], points:d[s].map(b => [b.pred, b.actual, b.n])}));
  const vals = ser.flatMap(s => s.points.flatMap(p => [p[0], p[1]]));
  const lo = Math.max(0, Math.floor((Math.min(...vals) - 0.03) * 20) / 20), hi = Math.min(1, Math.ceil((Math.max(...vals) + 0.03) * 20) / 20);
  const tk = niceTicks(lo, hi, 4);
  draw(() => chart(div.querySelector('.c'), {label:CL[k], series:ser, diag:true, height:230,
    x:{min:lo, max:hi, ticks:tk, fmt:v => Math.round(v*100) + '%'}, y:{min:lo, max:hi, ticks:tk, fmt:v => Math.round(v*100) + '%'},
    tip:q => `Predicted ${pct(q[0],1)} · actual ${pct(q[1],1)} · ${q[2]} matches`}));
});

// ---------- betting ----------
$('bet-sub').innerHTML = `One bet per match and market: the outcome with the highest expected value, if above ${pct(EV.settings.edge)}. Bets are placed at the <b>opening</b> average odds (where a real bet could be struck) and, for reference, at closing odds. CLV = odds taken × de-vigged closing probability (Pinnacle where available) − 1; positive CLV is the most reliable sign of a real edge. Best-available odds are not used: they add up to less than 1 in about a quarter of matches.`;
const bets = EV.betting.slice().sort((a, b) => (a.odds > b.odds ? -1 : 1));
table($('bet-table'), [
  {h:'Model', l:1, f:r => esc(nm(r.model))}, {h:'Market', l:1, f:r => esc(r.market)}, {h:'Odds', f:r => r.odds.startsWith('opening') ? 'Opening' : 'Closing'},
  {h:'Bets', f:r => r.bets}, {h:'Avg odds', f:r => num(r.avg_odds)}, {h:'Hit rate', f:r => pct(r.hit_rate,1)},
  {h:'ROI', c:r => cls(r.roi), f:r => spct(r.roi)}, {h:'ROI 95%', f:r => `${spct(r.roi_lo)} to ${spct(r.roi_hi)}`},
  {h:'CLV', c:r => cls(r.clv), f:r => spct(r.clv)}, {h:'CLV 95%', f:r => `${spct(r.clv_lo)} to ${spct(r.clv_hi)}`},
  {h:'Beat close', f:r => pct(r.beat_close)}, {h:'Max drawdown', f:r => num(r.max_drawdown_units,0) + 'u'},
  {h:'¼ Kelly bankroll', c:r => cls(r.kelly_q_bankroll - 1), f:r => num(r.kelly_q_bankroll,2) + '×'}], bets);
const eqS = [['1X2', 0], ['Over/Under 2.5', 1]].map(([mk, i]) => { const b = betCal.find(x => x.market === mk) || {equity:[]};
  return {name:mk, color:COL[i], dots:false, points:b.equity.map((v, j) => [j + 1, v])}; });
const eqAll = eqS.flatMap(s => s.points.map(p => p[1])), eqMaxX = Math.max(...eqS.map(s => s.points.length), 1);
draw(() => { const lo = Math.min(0, ...eqAll), hi = Math.max(1, ...eqAll);
  chart($('equity-chart'), {label:'Cumulative profit', series:eqS, zero:true, crosshair:true,
    x:{min:0, max:eqMaxX, ticks:niceTicks(0, eqMaxX, 5), fmt:v => v}, y:{min:lo, max:hi, ticks:niceTicks(lo, hi, 5), fmt:v => v + 'u'},
    tipX:v => `Bet ${v}`, tipY:v => (v >= 0 ? '+' : '') + v.toFixed(1) + ' units'}); });
const thr = EV.threshold_curve || [], ths = [...new Set(thr.map(t => t.threshold))].sort((a, b) => a - b);
const thS = [['1X2', 0], ['Over/Under 2.5', 1]].map(([mk, i]) => ({name:mk, color:COL[i], points:thr.filter(t => t.market === mk).map(t => [t.threshold, t.roi, t.bets])}));
draw(() => { const v = thS.flatMap(s => s.points.map(p => p[1])), lo = Math.min(-0.05, ...v) - 0.02, hi = Math.max(0.05, ...v) + 0.02;
  chart($('thr-chart'), {label:'ROI by threshold', series:thS, zero:true, crosshair:true,
    x:{min:-0.01, max:Math.max(...ths, 0.3) + 0.01, ticks:ths, fmt:v => Math.round(v*100) + '%'}, y:{min:lo, max:hi, ticks:niceTicks(lo, hi, 5), fmt:v => Math.round(v*100) + '%'},
    tipX:v => `EV threshold ${Math.round(v*100)}%`, tipY:(v, q) => `${spct(v)} ROI (${q[2]} bets)`}); });
const base = EV.baseline_all_outcomes || [];
table($('base-table'), [{h:'Market', l:1, f:r => esc(r.market)}, {h:'Outcome', l:1, f:r => r.k}, {h:'ROI', c:r => cls(r.v), f:r => spct(r.v)}],
  base.flatMap(b => Object.entries(b.by_outcome).map(([k, v]) => ({market:b.market, k:({h:'Home',d:'Draw',a:'Away',over:'Over',under:'Under'})[k] || k, v}))));

// ---------- teams ----------
table($('teams-table'), [{h:'Team', l:1, f:r => esc(r.team)}, {h:'Elo', f:r => Math.round(r.elo)}, {h:'Attack', f:r => num(r.attack)}, {h:'Defence', f:r => num(r.defence)},
  {h:'Goals for', f:r => num(r.g_f)}, {h:'Goals against', f:r => num(r.g_a)}, {h:'Shots for', f:r => num(r.s_f)}, {h:'Shots against', f:r => num(r.s_a)},
  {h:'Corners for', f:r => num(r.c_f)}, {h:'Cards', f:r => num(r.k_f)}, {h:'Fouls', f:r => num(r.f_f)}], R.teams);

// ---------- method ----------
const ns = EV.n_by_season || {};
$('method-body').innerHTML = `<ul class="tight">
<li><b>Models:</b> Dixon-Coles, gradient boosting and a GRU deep network, averaged; probabilities then temperature-calibrated. Low-score correction rho = ${num(R.rho)}.</li>
<li><b>Test:</b> walk-forward over ${Object.entries(ns).map(([s, n]) => `${season(s)} (${n})`).join(', ')}; each season predicted by models trained only on earlier seasons. ${esc((EV.settings.warmup||[]).map(season).join(', '))} is predicted only to fit the first season's calibration and is not scored.</li>
<li><b>Holdout:</b> matches from ${esc(EV.holdout_start)} are kept out of every score until <code>evaluate.py --final</code>, so they can test the final settings once.</li>
<li><b>Market:</b> margin removed with Shin's method, which takes more of the margin from longshots than proportional scaling does. The best estimate then corrects the remaining favourite–longshot bias with a temperature fitted on past seasons' opening odds (from 2017/18).</li>
<li><b>Flags:</b> a value check above ${pct(0.15)} EV is marked "implausible edge" and never staked; matches that have kicked off get no picks.</li>
<li><b>Stakes:</b> quarter Kelly, capped at 5% of bankroll, and only when the betting gate is open.</li>
<li><b>Not in the models:</b> injuries, suspensions, lineups, transfers, European fixtures (shown as information only on the claude.ai dashboard). These are the most likely reasons the market is better informed.</li>
<li><b>Cards and corners:</b> there are no historical odds for them, so their profitability can't be tested; bookmakers' settlement rules may also count cards differently from football-data.</li>
</ul>`;
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    print("wrote", build_interface())
