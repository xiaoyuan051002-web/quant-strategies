"""
core/metrics.py — 共享实时指标存储，线程安全。

所有 Agent 写入指标 → UI 读取展示。
使用 threading.Lock 保护，兼容 asyncio + Streamlit 多线程场景。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TradeRecord:
    """单笔成交记录。"""
    timestamp: float
    side: str           # "BUY" / "SELL"
    price: float
    qty: float
    pnl: float = 0.0    # 逐笔盈亏（成交时估计）


@dataclass
class Snapshot:
    """单次指标快照，供 UI 消费。"""
    timestamp: float = 0.0
    # 净值
    equity: float = 0.0
    initial_equity: float = 0.0
    daily_pnl: float = 0.0
    daily_pnl_pct: float = 0.0
    # 持仓
    position: float = 0.0
    position_notional: float = 0.0
    # 报价
    bid_price: float = 0.0
    ask_price: float = 0.0
    fair_price: float = 0.0
    spread_bps: float = 0.0
    mid_price: float = 0.0
    # 因子
    obi_smooth: float = 0.0
    # 三层防御
    regime: str = "stable"          # stable / transition / turbulent
    skew_value: float = 0.0
    # 风控
    risk_status: str = "normal"
    risk_reason: str = ""
    inventory_ratio: float = 0.5
    volatility: float = 0.0
    # 统计
    total_trades: int = 0
    total_volume: float = 0.0
    buy_volume: float = 0.0
    sell_volume: float = 0.0
    avg_trade_pnl: float = 0.0


class MetricsStore:
    """全局单例指标存储。

    使用方式
    ────────
    store = MetricsStore.instance()
    store.update_equity(5000.0)
    snapshot = store.snapshot()
    """

    _instance: MetricsStore | None = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        # 净值曲线
        self.equity_curve: list[tuple[float, float]] = []  # [(ts, equity), ...]
        self.initial_equity: float = 0.0

        # 成交记录
        self.trades: list[TradeRecord] = []

        # 最新状态
        self._latest: Snapshot = Snapshot()

        # 实时报价
        self.bid_price: float = 0.0
        self.ask_price: float = 0.0
        self.fair_price: float = 0.0
        self.mid_price: float = 0.0

        # 因子
        self.obi_smooth: float = 0.0

        # 三层防御
        self.regime: str = "stable"
        self.skew_value: float = 0.0

        # 风控
        self.risk_status: str = "normal"
        self.risk_reason: str = ""
        self.inventory_ratio: float = 0.5
        self.volatility: float = 0.0

    @classmethod
    def instance(cls) -> MetricsStore:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # ── 更新方法（各 Agent 调用） ──────────────────────────

    def set_initial_equity(self, eq: float) -> None:
        with self._lock:
            self.initial_equity = eq

    def update_equity(self, ts: float, equity: float) -> None:
        with self._lock:
            self.equity_curve.append((ts, equity))
            # 保留最近 10000 点
            if len(self.equity_curve) > 10000:
                self.equity_curve = self.equity_curve[-10000:]

    def add_trade(self, side: str, price: float, qty: float, pnl: float = 0.0) -> None:
        with self._lock:
            self.trades.append(TradeRecord(
                timestamp=time.time(),
                side=side,
                price=price,
                qty=qty,
                pnl=pnl,
            ))
            if len(self.trades) > 5000:
                self.trades = self.trades[-5000:]

    def update_quote(self, bid: float, ask: float, fair: float) -> None:
        with self._lock:
            self.bid_price = bid
            self.ask_price = ask
            self.fair_price = fair

    def update_mid_price(self, mid: float) -> None:
        with self._lock:
            self.mid_price = mid

    def update_factor(self, obi_smooth: float) -> None:
        with self._lock:
            self.obi_smooth = obi_smooth

    def update_defense(self, regime: str, skew: float) -> None:
        with self._lock:
            self.regime = regime
            self.skew_value = skew

    def update_risk(self, status: str, reason: str, inv_ratio: float, vol: float) -> None:
        with self._lock:
            self.risk_status = status
            self.risk_reason = reason
            self.inventory_ratio = inv_ratio
            self.volatility = vol

    # ── 快照（UI 读取） ───────────────────────────────────

    def snapshot(self) -> Snapshot:
        with self._lock:
            eq = self.equity_curve[-1][1] if self.equity_curve else 0.0
            pnl = eq - self.initial_equity if self.initial_equity else 0.0
            pnl_pct = (pnl / self.initial_equity * 100) if self.initial_equity else 0.0

            n_trades = len(self.trades)
            total_vol = sum(t.qty for t in self.trades)
            buy_vol = sum(t.qty for t in self.trades if t.side == "BUY")
            sell_vol = sum(t.qty for t in self.trades if t.side == "SELL")
            total_pnl = sum(t.pnl for t in self.trades)
            avg_pnl = total_pnl / n_trades if n_trades > 0 else 0.0

            spread = 0.0
            if self.mid_price > 0:
                spread = (self.ask_price - self.bid_price) / self.mid_price * 10000.0

            return Snapshot(
                timestamp=time.time(),
                equity=eq,
                initial_equity=self.initial_equity,
                daily_pnl=pnl,
                daily_pnl_pct=pnl_pct,
                position=0.0,  # 由 RiskAgent 更新
                bid_price=self.bid_price,
                ask_price=self.ask_price,
                fair_price=self.fair_price,
                spread_bps=spread,
                mid_price=self.mid_price,
                obi_smooth=self.obi_smooth,
                regime=self.regime,
                skew_value=self.skew_value,
                risk_status=self.risk_status,
                risk_reason=self.risk_reason,
                inventory_ratio=self.inventory_ratio,
                volatility=self.volatility,
                total_trades=n_trades,
                total_volume=total_vol,
                buy_volume=buy_vol,
                sell_volume=sell_vol,
                avg_trade_pnl=avg_pnl,
            )

    def get_equity_curve(self) -> list[tuple[float, float]]:
        with self._lock:
            return list(self.equity_curve)

    def get_recent_trades(self, n: int = 100) -> list[TradeRecord]:
        with self._lock:
            return list(self.trades[-n:])

    # ── JSON 持久化（跨进程共享给 Streamlit UI） ──────────

    def dump_json(self, path: str) -> None:
        """将当前完整快照 + 历史曲线写入 JSON 文件。"""
        import json

        snap = self.snapshot()
        equity_curve = self.get_equity_curve()
        recent_trades = self.get_recent_trades(200)

        data = {
            "snapshot": {
                "timestamp": snap.timestamp,
                "equity": snap.equity,
                "initial_equity": snap.initial_equity,
                "daily_pnl": snap.daily_pnl,
                "daily_pnl_pct": snap.daily_pnl_pct,
                "position": snap.position,
                "bid_price": snap.bid_price,
                "ask_price": snap.ask_price,
                "fair_price": snap.fair_price,
                "spread_bps": snap.spread_bps,
                "mid_price": snap.mid_price,
                "obi_smooth": snap.obi_smooth,
                "regime": snap.regime,
                "skew_value": snap.skew_value,
                "risk_status": snap.risk_status,
                "risk_reason": snap.risk_reason,
                "inventory_ratio": snap.inventory_ratio,
                "volatility": snap.volatility,
                "total_trades": snap.total_trades,
                "total_volume": snap.total_volume,
                "buy_volume": snap.buy_volume,
                "sell_volume": snap.sell_volume,
                "avg_trade_pnl": snap.avg_trade_pnl,
            },
            "equity_curve": [{"ts": ts, "eq": eq} for ts, eq in equity_curve],
            "recent_trades": [
                {"ts": t.timestamp, "side": t.side, "price": t.price,
                 "qty": t.qty, "pnl": t.pnl}
                for t in recent_trades
            ],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
