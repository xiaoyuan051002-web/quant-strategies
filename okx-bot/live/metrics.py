"""
共享指标模块 v3 — SQLite 持久化，重启不丢失
"""
from __future__ import annotations

import json, threading
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from live.db import db


@dataclass
class MetricPoint:
    """指标快照"""
    timestamp: str = ""
    equity: float = 0.0
    cash: float = 0.0
    position: float = 0.0
    position_value: float = 0.0
    mid_price: float = 0.0
    bid: float = 0.0
    ask: float = 0.0
    spread_pct: float = 0.0
    gamma_multiplier: float = 1.0
    daily_pnl: float = 0.0
    total_trades: int = 0
    active_orders: int = 0
    actual_balance: float = 0.0
    estimated_fees: float = 0.0
    volume: float = 0.0          # 累计成交量 (USDT)
    funding_rate: float = 0.0
    volatility: float = 0.0


class MetricsStore:
    """SQLite 驱动的指标存储"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    # ── 写入（Executor 调用）─

    def record(self, point):
        db.insert_metric({
            "ts": point.timestamp,
            "balance": getattr(point, 'actual_balance', 0),
            "equity": point.equity,
            "position": point.position,
            "mid_price": point.mid_price,
            "bid": point.bid,
            "ask": point.ask,
            "spread_pct": point.spread_pct,
            "gamma": point.gamma_multiplier,
            "daily_pnl": point.daily_pnl,
            "total_trades": point.total_trades,
            "active_orders": point.active_orders,
            "estimated_fees": getattr(point, 'estimated_fees', 0),
            "volume": getattr(point, 'volume', 0),
            "funding_rate": point.funding_rate,
            "volatility": point.volatility,
        })

    def set_trades(self, trades: list[dict]):
        # Only insert new trades (dedup by time+side+price)
        existing = {(t["time"], t["side"], t["price"]) for t in db.get_trades(50)}
        for t in trades[-10:]:
            key = (t.get("time", ""), t.get("side", ""), t.get("price", 0))
            if key not in existing:
                db.insert_trade(t)

    def set_open_orders(self, orders: list[dict]):
        db.set_orders(orders)

    def set_stats(self, stats: dict):
        for k, v in stats.items():
            db.set_stat(k, str(v))

    # ── 读取（Dashboard 调用）─

    def get_summary(self) -> dict:
        rows = db.get_metrics(500)
        if not rows:
            return {"status": "waiting", "message": "Waiting for data..."}

        latest = rows[-1]
        balances = [r["balance"] for r in rows if r["balance"] > 0]

        # Use actual USDT balance as primary equity
        current_equity = latest["balance"] or latest["equity"]
        initial_equity = balances[0] if balances else current_equity
        total_return = (current_equity / initial_equity - 1) * 100 if initial_equity > 0 else 0

        # Max drawdown
        if balances:
            peak = max(balances)
            max_dd = (min(balances) - peak) / peak * 100 if peak > 0 else 0
        else:
            max_dd = 0

        stats = db.get_all_stats()
        trades = db.get_trades(50)
        orders = db.get_orders()

        return {
            "status": "running",
            "runtime": "--",
            "symbol": "BTC-USDT-SWAP",
            "strategy": "A-S V1",
            "mode": "Demo",
            "initial_equity": round(initial_equity, 2),
            "current_equity": round(current_equity, 2),
            "actual_balance": round(current_equity, 2),
            "total_return_pct": round(total_return, 3),
            "max_drawdown_pct": round(max_dd, 3),
            "position": latest.get("position", 0),
            "mid_price": latest.get("mid_price", 0),
            "bid": latest.get("bid", 0),
            "ask": latest.get("ask", 0),
            "spread_pct": latest.get("spread_pct", 0),
            "gamma_multiplier": latest.get("gamma", 1.0),
            "daily_pnl": latest.get("daily_pnl", 0),
            "total_trades": latest.get("total_trades", 0),
            "active_orders": latest.get("active_orders", 0),
            "estimated_fees": latest.get("estimated_fees", 0),
            "volume": latest.get("volume", 0),
            "funding_rate": latest.get("funding_rate", 0),
            "volatility": latest.get("volatility", 0),
            "profit_factor": float(stats.get("profit_factor", 0)),
            "win_rate": float(stats.get("win_rate", 0)),
            "gross_profit": float(stats.get("gross_profit", 0)),
            "gross_loss": float(stats.get("gross_loss", 0)),
            "cumulative_pnl": float(stats.get("cumulative_pnl", 0)),
            "trades": trades,
            "open_orders": orders,
        }

    def get_series(self) -> dict:
        rows = db.get_metrics(500)
        return {
            "timestamps": [r["timestamp"] for r in rows],
            "equity": [r["balance"] for r in rows],  # Use balance as equity
            "position": [r["position"] for r in rows],
            "bid": [r["bid"] for r in rows],
            "ask": [r["ask"] for r in rows],
            "mid": [r["mid_price"] for r in rows],
            "spread_pct": [r["spread_pct"] for r in rows],
            "gamma": [r["gamma"] for r in rows],
            "daily_pnl": [r["daily_pnl"] for r in rows],
        }

    def get_trades_list(self, n: int = 50) -> list:
        return db.get_trades(n)


# 单例
metrics = MetricsStore()
