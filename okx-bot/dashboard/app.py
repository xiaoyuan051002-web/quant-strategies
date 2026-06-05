"""
OKX_bot 实时监控面板 v3 — 白色简洁主题
"""
from __future__ import annotations

import json, sys
from pathlib import Path
from datetime import datetime

from flask import Flask, render_template_string, jsonify

sys.path.insert(0, str(Path(__file__).parent.parent))
from live.metrics import metrics

app = Flask(__name__)

HTML = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="default">
<meta name="apple-mobile-web-app-title" content="OKX_bot">
<link rel="manifest" href="/manifest.json">
<title>OKX_bot</title>
<script src="https://cdn.plot.ly/plotly-3.0.1.min.js"></script>
<style>
:root{--bg:#f8f9fa;--card:#fff;--text:#1a1a2e;--muted:#6c757d;--border:#e9ecef;
  --green:#00a878;--red:#e63946;--blue:#4361ee;--accent:#f72585;--radius:12px}
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:var(--bg);color:var(--text);min-height:100vh}
.topbar{background:var(--card);border-bottom:1px solid var(--border);padding:14px 28px;
  display:flex;justify-content:space-between;align-items:center;position:sticky;top:0;z-index:10}
.topbar h1{font-size:1.15em;font-weight:600;letter-spacing:-.3px}
.topbar .meta{display:flex;gap:20px;align-items:center;font-size:.82em;color:var(--muted)}
.pulse{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
.pulse.live{background:var(--green);animation:pulse 2s infinite}
.pulse.off{background:var(--red)}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.3}}
.main{padding:20px 28px;max-width:1400px;margin:0 auto}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:14px;margin-bottom:20px}
.kpi{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:18px 20px}
.kpi .label{font-size:.78em;color:var(--muted);text-transform:uppercase;letter-spacing:.5px;margin-bottom:6px}
.kpi .val{font-size:1.7em;font-weight:700;letter-spacing:-.5px}
.kpi .sub{font-size:.78em;color:var(--muted);margin-top:4px}
.val.up{color:var(--green)} .val.down{color:var(--red)}
.charts{display:grid;grid-template-columns:2fr 1fr;gap:14px}
.chart-card{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);padding:16px}
.chart-card h3{font-size:.85em;font-weight:600;margin-bottom:10px;color:var(--text)}
.chart-box{min-height:320px}
.orders{grid-column:1/-1}
.orders table{width:100%;border-collapse:collapse;font-size:.82em}
.orders th{text-align:left;padding:8px 12px;color:var(--muted);font-weight:500;border-bottom:2px solid var(--border)}
.orders td{padding:8px 12px;border-bottom:1px solid var(--border)}
.orders .bid-row{color:var(--green)} .orders .ask-row{color:var(--red)}
.footer{text-align:center;padding:16px;color:var(--muted);font-size:.72em}
.error-banner{background:#fff3cd;border:1px solid #ffc107;border-radius:8px;padding:12px 16px;margin-bottom:16px;display:none}
@media(max-width:1100px){.kpis{grid-template-columns:repeat(3,1fr)}.charts{grid-template-columns:1fr}}
@media(max-width:700px){
  .topbar{padding:10px 14px}
  .topbar h1{font-size:.95em}
  .topbar .meta{font-size:.7em;gap:10px}
  .main{padding:10px 12px}
  .kpis{grid-template-columns:repeat(2,1fr);gap:8px}
  .kpi{padding:12px 14px}
  .kpi .val{font-size:1.3em}
  .charts{grid-template-columns:1fr}
  .chart-box{min-height:240px}
  table{font-size:.72em}
  th,td{padding:6px 8px}
}
@media(max-width:400px){
  .kpis{grid-template-columns:1fr 1fr;gap:6px}
  .kpi{padding:10px 12px}
  .kpi .val{font-size:1.15em}
  .kpi .label{font-size:.68em}
}
</style>
</head>
<body>

<div class="topbar">
  <h1>OKX_bot <span style="font-weight:400;color:var(--muted)">Market Making Monitor</span></h1>
  <div class="meta">
    <span><span class="pulse live" id="pulse"></span><span id="statusText">Live</span></span>
    <span id="runtime">--</span>
    <span id="symbol">BTC-USDT-SWAP</span>
  </div>
</div>

<div class="main">
  <div class="error-banner" id="errorBanner"></div>

  <div class="kpis">
    <div class="kpi"><div class="label">USDT Balance</div><div class="val" id="kpiBalance">--</div><div class="sub">Exchange Account</div></div>
    <div class="kpi"><div class="label">Strategy Equity</div><div class="val" id="kpiEquity">--</div><div class="sub" id="kpiReturn"></div></div>
    <div class="kpi"><div class="label">Position</div><div class="val" id="kpiPos">--</div><div class="sub" id="kpiPnlShort"></div></div>
    <div class="kpi"><div class="label">Total P&L</div><div class="val" id="kpiPnl">--</div><div class="sub" id="kpiDD"></div></div>
    <div class="kpi"><div class="label">Est. Fees / Orders</div><div class="val" id="kpiFees">--</div><div class="sub" id="kpiFills"></div></div>
    <div class="kpi"><div class="label">Bid / Ask</div><div class="val" style="font-size:1.1em" id="kpiBA">--</div><div class="sub" id="kpiGamma"></div></div>
  </div>

  <div class="charts">
    <div class="chart-card"><h3>USDT Balance</h3><div class="chart-box" id="chartEquity"></div></div>
    <div class="chart-card"><h3>Quote Prices</h3><div class="chart-box" id="chartQuotes"></div></div>
  </div>

  <div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:14px">
    <div class="chart-card">
      <h3>Active Orders</h3>
      <table><thead><tr><th>Time</th><th>Side</th><th>Price</th><th>Size</th></tr></thead><tbody id="openOrderRows"><tr><td colspan="4" style="text-align:center;color:var(--muted)">--</td></tr></tbody></table>
    </div>
    <div class="chart-card">
      <h3>Trade History</h3>
      <table><thead><tr><th>Time</th><th>Type</th><th>Side</th><th>Price</th><th>Size</th><th>P&L</th></tr></thead><tbody id="tradeRows"><tr><td colspan="6" style="text-align:center;color:var(--muted)">Waiting for fills...</td></tr></tbody></table>
    </div>
  </div>
</div>

<div class="footer">OKX_bot v3.0 &middot; Auto-refresh 5s</div>

<script>
let lastEquity = null;
let errorCount = 0;

async function fetchJSON(url) {
  try {
    const r = await fetch(url);
    if (!r.ok) throw new Error(r.status);
    return await r.json();
  } catch(e) {
    errorCount++;
    if (errorCount <= 1) showError('Connection issue: ' + e.message);
    return null;
  }
}

function showError(msg) {
  const b = document.getElementById('errorBanner');
  b.textContent = msg;
  b.style.display = msg ? 'block' : 'none';
  if (!msg) errorCount = 0;
}
function hideError(){showError('')}

function fmtUSD(v){return '$'+Number(v).toLocaleString('en-US',{minimumFractionDigits:0,maximumFractionDigits:0})}
function fmtPct(v){return (v>=0?'+':'')+Number(v).toFixed(2)+'%'}
function cls(v,up){return v>=0?'up':'down'}

async function refresh(){
  const [sum, ser] = await Promise.all([
    fetchJSON('/api/summary'),
    fetchJSON('/api/series')
  ]);
  if (!sum) return;

  hideError();

  // Status
  const live = sum.status==='running';
  document.getElementById('pulse').className = 'pulse ' + (live?'live':'off');
  document.getElementById('statusText').textContent = live ? 'Live' : sum.message||'Offline';
  document.getElementById('runtime').textContent = sum.runtime||'--';
  document.getElementById('symbol').textContent = sum.symbol||'--';

  // KPIs
  // Actual USDT balance
  const bal = sum.actual_balance||sum.current_equity||0;
  document.getElementById('kpiBalance').textContent = fmtUSD(bal);
  document.getElementById('kpiBalance').className = 'val';

  // Strategy equity (10000 base)
  const eq = sum.current_equity||0;
  document.getElementById('kpiEquity').textContent = fmtUSD(eq);
  document.getElementById('kpiReturn').textContent = fmtPct(sum.total_return_pct||0);
  document.getElementById('kpiReturn').className = 'sub ' + cls(sum.total_return_pct||0, true);

  document.getElementById('kpiPos').textContent = (sum.position||0).toFixed(0)+' ct';
  document.getElementById('kpiPos').className = 'val ' + ((sum.position||0)>=0?'':'down');

  document.getElementById('kpiPnl').textContent = fmtUSD(sum.cumulative_pnl||sum.daily_pnl||0);
  document.getElementById('kpiPnl').className = 'val ' + cls((sum.cumulative_pnl||sum.daily_pnl||0), true);
  document.getElementById('kpiDD').textContent = 'Max DD: '+(sum.max_drawdown_pct||0).toFixed(2)+'%';
  document.getElementById('kpiPnlShort').textContent = 'Spread '+ (sum.spread_pct||0).toFixed(4)+'% | Mid '+fmtUSD(sum.mid_price||0);

  // Fees and orders
  const fees = sum.estimated_fees||0;
  const active = sum.active_orders||0;
  const filled = sum.total_trades||0;
  document.getElementById('kpiFees').textContent = '$'+fees.toFixed(2);
  document.getElementById('kpiFees').className = 'val down';
  const vol = sum.volume||0;
  document.getElementById('kpiFills').textContent = 'Vol: $'+Number(vol).toLocaleString()+' | '+active+' active / '+filled+' filled';

  // Bid / Ask
  document.getElementById('kpiBA').textContent = fmtUSD(sum.bid||0).slice(0,7)+' / '+fmtUSD(sum.ask||0).slice(0,7);
  document.getElementById('kpiGamma').textContent = 'Gamma x'+(sum.gamma_multiplier||1).toFixed(2)+' | Vol '+(sum.volatility||0)+'%';

  document.getElementById('kpiPF').textContent = (sum.profit_factor||0).toFixed(2);
  document.getElementById('kpiPF').className = 'val ' + ((sum.profit_factor||0)>=1?'up':'down');
  document.getElementById('kpiWinrate').textContent = 'Win: '+(sum.win_rate||0).toFixed(1)+'% | '+ (sum.total_trades||0) +' trades';

  // Charts
  if (ser && ser.timestamps.length > 1) {
    // Equity chart — based on actual USDT balance
    const eqValues = ser.equity.filter(v => v > 100);  // Filter noise, keep real balances
    if (eqValues.length < 2) {
      if (eqValues.length === 0) eqValues.push(10000);
      eqValues.push(eqValues[0]);
    }
    const yMin = Math.min(...eqValues);
    const yMax = Math.max(...eqValues);
    const yPad = Math.max((yMax - yMin) * 0.15, 50);
    const yRange = [Math.floor((yMin - yPad) / 100) * 100, Math.ceil((yMax + yPad) / 100) * 100];

    const eqLayout = {
      paper_bgcolor:'#fff',plot_bgcolor:'#fff',font:{color:'#1a1a2e',size:11},
      margin:{t:10,r:15,b:30,l:65},showlegend:false,
      xaxis:{gridcolor:'#f0f0f0',showgrid:true,zeroline:false},
      yaxis:{gridcolor:'#f0f0f0',showgrid:true,zeroline:false,
             tickprefix:'$',range:yRange}
    };

    Plotly.newPlot('chartEquity', [{
      x:ser.timestamps,y:ser.equity,name:'USDT Balance',type:'scatter',mode:'lines',
      line:{color:'#4361ee',width:2.5},
      fill:'tozeroy',fillcolor:'rgba(67,97,238,0.06)'}
    ], eqLayout, {responsive:true,displayModeBar:false});

    Plotly.newPlot('chartQuotes', [
      {x:ser.timestamps,y:ser.ask,name:'Ask',type:'scatter',mode:'lines',line:{color:'#e63946',width:1.5}},
      {x:ser.timestamps,y:ser.bid,name:'Bid',type:'scatter',mode:'lines',line:{color:'#00a878',width:1.5}},
      {x:ser.timestamps,y:ser.mid,name:'Mid',type:'scatter',mode:'lines',line:{color:'#adb5bd',width:1,dash:'dot'}}
    ], {...layout,yaxis:{...layout.yaxis,tickprefix:'$'},showlegend:true,legend:{x:0,y:1}},{responsive:true,displayModeBar:false});
  }

  // Open orders
  const openOrders = sum.open_orders || [];
  if (openOrders.length > 0) {
    document.getElementById('openOrderRows').innerHTML = openOrders.map(o =>
      `<tr>
        <td>${o.time||''}</td>
        <td style="color:${o.side==='BUY'?'var(--green)':'var(--red)'};font-weight:600">${o.side}</td>
        <td>$${Number(o.price||0).toLocaleString()}</td>
        <td>${o.size||0} ct</td>
      </tr>`
    ).join('');
  } else {
    document.getElementById('openOrderRows').innerHTML = '<tr><td colspan="4" style="text-align:center;color:var(--muted)">No active orders</td></tr>';
  }

  // Trade history
  const trades = sum.trades || [];
  if (trades.length > 0) {
    const rows = trades.slice(-20).reverse().map(t => {
      const isTP = (t.type||'').includes('TP');
      const typeStyle = isTP ? 'color:var(--green);font-weight:700' : '';
      const pnlClass = (t.pnl||0) > 0 ? 'bid-row' : ((t.pnl||0) < 0 ? 'ask-row' : '');
      const pnlStr = (t.pnl||0) === 0 ? '-' : ('$'+(t.pnl||0).toFixed(2));
      return `<tr>
        <td>${t.time||''}</td>
        <td style="${typeStyle}">${t.type||t.side||''}</td>
        <td style="color:${t.side==='BUY'?'var(--green)':'var(--red)'}">${t.side||''}</td>
        <td>$${Number(t.price||0).toLocaleString()}</td>
        <td>${t.size||0} ct</td>
        <td class="${pnlClass}">${pnlStr}</td>
      </tr>`;
    });
    document.getElementById('tradeRows').innerHTML = rows.join('');
  } else {
    document.getElementById('tradeRows').innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--muted)">No fills yet</td></tr>';
  }
}

refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>"""


@app.route("/")
def dashboard():
    return render_template_string(HTML)


@app.route("/api/summary")
def api_summary():
    s = metrics.get_summary()
    return jsonify(s)


@app.route("/api/series")
def api_series():
    return jsonify(metrics.get_series())


@app.route("/health")
def health():
    return jsonify({"status": "ok", "time": datetime.now().isoformat()})


@app.route("/manifest.json")
def manifest():
    return jsonify({
        "name": "OKX_bot Monitor",
        "short_name": "OKX_bot",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#f8f9fa",
        "theme_color": "#4361ee",
        "icons": [{"src": "data:image/svg+xml," + __import__("urllib").parse.quote(
            '<svg xmlns="http://www.w3.org/2000/svg" width="192" height="192"><rect width="192" height="192" rx="40" fill="#4361ee"/><text x="96" y="120" font-size="100" text-anchor="middle" fill="white">B</text></svg>'
        ), "sizes": "192x192", "type": "image/svg+xml"}]
    })


def run_dashboard(host="0.0.0.0", port=8050, debug=False):
    print(f"\n  Dashboard: http://localhost:{port}")
    app.run(host=host, port=port, debug=debug, use_reloader=False)


if __name__ == "__main__":
    run_dashboard(debug=True)
