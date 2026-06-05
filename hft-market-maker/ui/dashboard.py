"""
ui/dashboard.py — HFT Market Maker 实时仪表盘 (Google Material Design)

前端：Streamlit 渲染，通过后端 API 获取数据。

启动:
  1. 后端: uvicorn ui.server:app --port 8502
  2. 前端: streamlit run ui/dashboard.py
"""

from __future__ import annotations

import time

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# ── Config ──────────────────────────────────────────────

API_BASE = "http://localhost:8502"
REFRESH_SEC = 1.0

# Google Material color palette
BLUE = "#4285F4"
GREEN = "#0F9D58"
RED = "#DB4437"
YELLOW = "#F4B400"
SURFACE = "#1E1E1E"
BG = "#121212"
ON_SURFACE = "#E8EAED"
ON_SURFACE_VARIANT = "#9AA0A6"
CARD_BORDER = "1px solid #2D2D2D"

st.set_page_config(
    page_title="HFT Market Maker",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Google-style CSS
st.markdown("""
<style>
    .stApp { background: #121212; }
    .stMetric { background: #1E1E1E; border-radius: 12px; padding: 16px; border: 1px solid #2D2D2D; }
    .stMetric label { color: #9AA0A6 !important; font-size: 0.75rem; font-weight: 500; text-transform: uppercase; letter-spacing: 0.5px; }
    .stMetric [data-testid="stMetricValue"] { color: #E8EAED !important; font-size: 1.5rem; font-weight: 600; }
    .stMetric [data-testid="stMetricDelta"] { font-size: 0.85rem; }
    .stDataFrame { border-radius: 12px; border: 1px solid #2D2D2D; }
    .stDivider { border-color: #2D2D2D; }
    section[data-testid="stSidebar"] { display: none; }
    h1 { color: #E8EAED; font-weight: 500; font-size: 1.5rem; }
    h2 { color: #9AA0A6; font-weight: 400; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; }
    .status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
    .status-normal { background: #0F9D58; }
    .status-warning { background: #F4B400; }
    .status-emergency { background: #DB4437; }
</style>
""", unsafe_allow_html=True)


# ── Data loading ────────────────────────────────────────

@st.cache_data(ttl=REFRESH_SEC, show_spinner=False)
def fetch_snapshot() -> dict | None:
    """从后端 API 获取快照。"""
    try:
        r = requests.get(f"{API_BASE}/api/snapshot", timeout=2)
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        pass
    return None


@st.cache_data(ttl=REFRESH_SEC, show_spinner=False)
def fetch_equity() -> list:
    """从后端 API 获取净值曲线。"""
    try:
        r = requests.get(f"{API_BASE}/api/equity", timeout=2)
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        pass
    return []


@st.cache_data(ttl=REFRESH_SEC, show_spinner=False)
def fetch_trades(limit: int = 50) -> list:
    """从后端 API 获取最近成交。"""
    try:
        r = requests.get(f"{API_BASE}/api/trades", params={"limit": limit}, timeout=2)
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        pass
    return []


def load_metrics() -> dict | None:
    """组合多个 API 调用为一个统一数据结构。"""
    snap = fetch_snapshot()
    if snap is None:
        return None
    equity = fetch_equity()
    trades = fetch_trades()
    return {"snapshot": snap, "equity_curve": equity, "recent_trades": trades}


def status_color(status: str) -> str:
    return {"normal": GREEN, "warning": YELLOW, "paused": RED, "emergency": RED}.get(status, ON_SURFACE_VARIANT)


def pnl_color(val: float) -> str:
    return GREEN if val >= 0 else RED


# ── Main ────────────────────────────────────────────────

def main() -> None:
    # Header
    col_title, col_status = st.columns([4, 1])
    with col_title:
        st.markdown("# HFT Market Maker")
    with col_status:
        st.caption(f"⏱ {REFRESH_SEC}s refresh")

    data = load_metrics()

    if data is None:
        st.info("⏳ Waiting for trading system...")
        time.sleep(0.5)
        st.rerun()
        return

    snap = data.get("snapshot", {})
    equity_curve = data.get("equity_curve", [])
    recent_trades = data.get("recent_trades", [])

    # ═══════════════ Row 1 — P&L Hero ═══════════════════
    pnl = snap.get("daily_pnl", 0)
    pnl_pct = snap.get("daily_pnl_pct", 0)
    eq = snap.get("equity", 0)
    init_eq = snap.get("initial_equity", 0)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Today's P&L", f"{pnl:+,.2f} USDT", delta=f"{pnl_pct:+.2f}%")

    with c2:
        st.metric("Equity", f"{eq:,.2f}")

    with c3:
        trades = snap.get("total_trades", 0)
        vol = snap.get("total_volume", 0)
        st.metric("Volume", f"{vol:.4f} BTC", delta=f"{trades} trades")

    with c4:
        spread = snap.get("spread_bps", 0)
        st.metric("Spread", f"{spread:.1f} bps", delta=f"Mid {snap.get('mid_price', 0):,.1f}")

    # ═══════════════ Row 2 — Chart + Sidebar ═════════════
    left, right = st.columns([3, 1])

    with left:
        if equity_curve:
            df = pd.DataFrame(equity_curve, columns=["ts", "eq"])
            if len(df) > 1:
                df["t"] = df["ts"] - df["ts"].iloc[0]
            else:
                df["t"] = 0

            fig = go.Figure()

            # Area fill
            fig.add_trace(go.Scatter(
                x=df["t"], y=df["eq"], mode="lines",
                line=dict(color=BLUE, width=2),
                fill="tozeroy",
                fillcolor="rgba(66,133,244,0.08)",
                name="Equity",
            ))

            if init_eq:
                fig.add_hline(y=init_eq, line_dash="dot", line_color=ON_SURFACE_VARIANT,
                              annotation_text="Initial")

            fig.update_layout(
                height=380, margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor=BG, plot_bgcolor=BG,
                font=dict(color=ON_SURFACE_VARIANT, size=11),
                xaxis=dict(title="Seconds", gridcolor="#2D2D2D", zeroline=False),
                yaxis=dict(title="USDT", gridcolor="#2D2D2D", zeroline=False),
                showlegend=False, hovermode="x",
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Collecting equity data...")

    with right:
        st.markdown("#### Market Data")

        risk = snap.get("risk_status", "normal")
        sc = status_color(risk)
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:8px;padding:8px 0'>"
            f"<span class='status-dot status-{risk}'></span>"
            f"<span style='color:{ON_SURFACE};font-weight:500'>Risk: {risk.upper()}</span></div>",
            unsafe_allow_html=True,
        )

        regime = snap.get("regime", "stable")
        rd = {"stable": (GREEN, "Stable"), "transition": (YELLOW, "Transition"), "turbulent": (RED, "Turbulent")}
        rc, rn = rd.get(regime, (ON_SURFACE_VARIANT, regime))
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:8px;padding:4px 0'>"
            f"<span class='status-dot' style='background:{rc}'></span>"
            f"<span style='color:{ON_SURFACE}'>Regime: {rn}</span></div>",
            unsafe_allow_html=True,
        )

        st.divider()

        items = [
            ("Bid", f"{snap.get('bid_price', 0):,.1f}"),
            ("Ask", f"{snap.get('ask_price', 0):,.1f}"),
            ("Fair", f"{snap.get('fair_price', 0):,.1f}"),
            ("OBI", f"{snap.get('obi_smooth', 0):.4f}"),
            ("Skew", f"{snap.get('skew_value', 0):.6f}"),
            ("Inventory", f"{snap.get('inventory_ratio', 0):.1%}"),
            ("Volatility", f"{snap.get('volatility', 0):.6f}"),
            ("Buy Vol", f"{snap.get('buy_volume', 0):.4f}"),
            ("Sell Vol", f"{snap.get('sell_volume', 0):.4f}"),
        ]
        for label, val in items:
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;padding:2px 0'>"
                f"<span style='color:{ON_SURFACE_VARIANT};font-size:0.8rem'>{label}</span>"
                f"<span style='color:{ON_SURFACE};font-size:0.8rem;font-weight:500'>{val}</span></div>",
                unsafe_allow_html=True,
            )

    # ═══════════════ Row 3 — Trades Table ════════════════
    st.divider()
    st.markdown("#### Recent Trades")

    if recent_trades:
        df = pd.DataFrame(recent_trades)
        df["Time"] = pd.to_datetime(df["ts"], unit="s").dt.strftime("%H:%M:%S")
        df["Side"] = df["side"].apply(lambda x: f"🔴 SELL" if x == "SELL" else f"🟢 BUY")
        df["Price"] = df["price"].apply(lambda x: f"{x:,.1f}")
        df["Qty"] = df["qty"].apply(lambda x: f"{x:.4f}")
        df["PnL"] = df["pnl"].apply(lambda x: f"{x:+.4f}")

        st.dataframe(
            df[["Time", "Side", "Price", "Qty", "PnL"]].tail(15),
            use_container_width=True, hide_index=True, height=260,
        )
    else:
        st.caption("No trades yet — waiting for fills...")

    # Footer
    st.divider()
    st.caption(
        f"Mid: {snap.get('mid_price', 0):,.1f}  ·  "
        f"Bid: {snap.get('bid_price', 0):,.1f}  ·  "
        f"Ask: {snap.get('ask_price', 0):,.1f}  ·  "
        f"Last update: {snap.get('timestamp', 0):.0f}"
    )

    time.sleep(REFRESH_SEC)
    st.rerun()


if __name__ == "__main__":
    main()
