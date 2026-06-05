"""
strategy.py — 将实时策略逻辑桥接到 hftbacktest 的回测 API。

hftbacktest 的策略接口要求实现：
    def update(self, hbt, current_timestamp, order_book_snapshot, trade_simulator)

本模块包装 FactorAgent + PricingAgent 的纯计算逻辑，
输出 hftbacktest 可识别的订单指令。

依赖：hftbacktest（pip install hftbacktest）
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

import numpy as np

from config import cfg
from core.models import FactorSignal, OrderBook

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 回测上下文（在每轮 update 中流转）
# ---------------------------------------------------------------------------


@dataclass
class BacktestState:
    """回测中的可变状态。"""

    obi_deque: deque[float]          # OBI 滚动窗口
    position: float = 0.0             # 当前净持仓 (base)
    cash: float = 0.0                 # 当前现金 (quote)
    initial_equity: float = 0.0       # 初始净值
    bid_order_id: str = ""            # 当前买单 ID
    ask_order_id: str = ""            # 当前卖单 ID
    bid_price: float = 0.0
    ask_price: float = 0.0
    bid_ts: float = 0.0
    ask_ts: float = 0.0


# ---------------------------------------------------------------------------
# 顶层入口
# ---------------------------------------------------------------------------


def create_state(initial_base: float, initial_quote: float, mid_price: float) -> BacktestState:
    """创建回测初始状态。"""
    state = BacktestState(
        obi_deque=deque(maxlen=cfg.window_size),
        position=initial_base,
        cash=initial_quote,
    )
    state.initial_equity = initial_base * mid_price + initial_quote
    return state


# ---------------------------------------------------------------------------
# hftbacktest update 回调
# ---------------------------------------------------------------------------

# 注意：hftbacktest 的回调签名因版本而异，以下为 v2.x 常见签名
# def update(self, hbt, recv: int, local: int, symbol: str, ...)


class HFTStrategy:
    """适配 hftbacktest 的策略类。"""

    def __init__(self, state: BacktestState):
        self.state = state
        self._pending_bid = False
        self._pending_ask = False

    # ------------------------------------------------------------------
    # hftbacktest 回调入口
    # ------------------------------------------------------------------

    def update(
        self,
        hbt,           # hftbacktest.HftBacktest 实例
        recv: int,     # 当前时间 (ns)
        local: int,    # 本地时间
        symbol: str,
        # --- 订单簿快照（由 hftbacktest 填入）---
        bid_px: np.ndarray,
        bid_sz: np.ndarray,
        ask_px: np.ndarray,
        ask_sz: np.ndarray,
        # --- 状态 ---
        position: float,
        balance: float,
        fee: float,
        trade_num: int,
    ) -> None:
        """hftbacktest 每 tick 调用一次。"""

        # 1. 构造 OrderBook（取前 obi_depth 档）
        depth = min(cfg.obi_depth, len(bid_px))
        bid_levels = [(float(bid_px[i]), float(bid_sz[i])) for i in range(depth)]
        ask_levels = [(float(ask_px[i]), float(ask_sz[i])) for i in range(depth)]

        best_bid = float(bid_px[0]) if len(bid_px) > 0 else 0.0
        best_ask = float(ask_px[0]) if len(ask_px) > 0 else 0.0

        ob = OrderBook(
            ts=recv / 1e9,
            symbol=symbol,
            best_bid=best_bid,
            best_ask=best_ask,
            bid_levels=bid_levels[:20],
            ask_levels=ask_levels[:20],
        )

        # 2. 计算因子
        signal = self._compute_factors(ob)
        if signal is None:
            return

        # 3. 生成报价
        bid_p, ask_p = self._compute_quote(signal, position, balance)

        # 4. 下单（给 hftbacktest）
        now_s = recv / 1e9
        self._manage_orders(hbt, ob, bid_p, ask_p, now_s)

    # ------------------------------------------------------------------
    # 因子计算（从 FactorAgent._compute 移植）
    # ------------------------------------------------------------------

    def _compute_factors(self, ob: OrderBook) -> FactorSignal | None:
        bid_vol = sum(q for _, q in ob.bid_levels[: cfg.obi_depth])
        ask_vol = sum(q for _, q in ob.ask_levels[: cfg.obi_depth])

        denom = bid_vol + ask_vol
        if denom == 0:
            return None

        obi_raw = (bid_vol - ask_vol) / denom
        self.state.obi_deque.append(obi_raw)

        half = cfg.window_size // 2
        obi_smooth = (
            float(np.mean(self.state.obi_deque))
            if len(self.state.obi_deque) >= half
            else None
        )

        bid_vol1 = ob.bid_levels[0][1] if ob.bid_levels else 0.0
        ask_vol1 = ob.ask_levels[0][1] if ob.ask_levels else 0.0
        denom_mp = bid_vol1 + ask_vol1

        if denom_mp == 0:
            microprice = (ob.best_bid + ob.best_ask) / 2.0
        else:
            microprice = (
                ask_vol1 * ob.best_bid + bid_vol1 * ob.best_ask
            ) / denom_mp

        return FactorSignal(
            ts=ob.ts,
            obi_raw=obi_raw,
            microprice=microprice,
            mid_price=(ob.best_bid + ob.best_ask) / 2.0,
            obi_smooth=obi_smooth,
        )

    # ------------------------------------------------------------------
    # 报价计算（从 PricingAgent._compute_quote 移植）
    # ------------------------------------------------------------------

    def _compute_quote(
        self, signal: FactorSignal, position: float, balance: float
    ) -> tuple[float, float]:
        import math

        if signal.obi_smooth is None:
            return (0.0, 0.0)

        base = signal.microprice if signal.microprice else signal.mid_price
        adjusted_mid = base + cfg.c1 * signal.obi_smooth * base

        # 库存偏移
        mid = signal.mid_price
        inventory_ratio = position / (position + balance / mid) if (position + balance / mid) > 0 else 0.5
        if inventory_ratio > 0.7:
            skew = cfg.skew_factor * (inventory_ratio - 0.7) / 0.1
        elif inventory_ratio < 0.3:
            skew = -cfg.skew_factor * (0.3 - inventory_ratio) / 0.1
        else:
            skew = 0.0

        adjusted_mid -= skew * adjusted_mid

        spread = max(cfg.tick_size, adjusted_mid * cfg.spread_bps / 10000.0)
        tick = cfg.tick_size

        bid_price = math.floor((adjusted_mid * (1 - spread / 2)) / tick) * tick
        ask_price = math.ceil((adjusted_mid * (1 + spread / 2)) / tick) * tick

        return (bid_price, ask_price)

    # ------------------------------------------------------------------
    # 订单管理（简化版，不含 dry_run 判断）
    # ------------------------------------------------------------------

    def _manage_orders(
        self,
        hbt,
        ob: OrderBook,
        bid_p: float,
        ask_p: float,
        now_s: float,
    ) -> None:
        qty = cfg.order_size

        # 盘口保护
        bid_p = min(bid_p, ob.best_bid) if ob.best_bid > 0 else bid_p
        ask_p = max(ask_p, ob.best_ask) if ob.best_ask > 0 else ask_p

        if bid_p <= 0 or ask_p <= 0:
            return

        # 撤单重挂：买单
        need_bid = (
            not self.state.bid_order_id
            or now_s - self.state.bid_ts > cfg.ttl
            or abs(bid_p - self.state.bid_price) > cfg.reprice_threshold * cfg.tick_size
        )
        if need_bid:
            if self.state.bid_order_id:
                hbt.cancel(0, self.state.bid_order_id, False)
            self.state.bid_order_id = hbt.submit_buy_order(
                0, 0, bid_p, qty, "GTX", 0, 0
            ) or ""
            self.state.bid_price = bid_p
            self.state.bid_ts = now_s

        # 撤单重挂：卖单
        need_ask = (
            not self.state.ask_order_id
            or now_s - self.state.ask_ts > cfg.ttl
            or abs(ask_p - self.state.ask_price) > cfg.reprice_threshold * cfg.tick_size
        )
        if need_ask:
            if self.state.ask_order_id:
                hbt.cancel(0, self.state.ask_order_id, True)
            self.state.ask_order_id = hbt.submit_sell_order(
                0, 0, ask_p, qty, "GTX", 0, 0
            ) or ""
            self.state.ask_price = ask_p
            self.state.ask_ts = now_s
