"""
run_backtest.py — 基于合成 .npz 数据运行 5H 回测（纯 Python，无需 hftbacktest）。

使用方式
────────
    python hft_maker/backtest/run_backtest.py --data data/BTC-USDT_synth_5H.npz
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections import deque
from pathlib import Path

import numpy as np

import sys

# Ensure hft_maker is on path
_src = Path(__file__).resolve().parent.parent
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from config import cfg

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 策略逻辑（从 FactorAgent + PricingAgent 移植）
# ---------------------------------------------------------------------------

class BacktestStrategy:
    """简化版做市策略：每 tick 计算信号 → 模拟成交 → 更新 PnL。"""

    def __init__(self, initial_base: float, initial_quote: float):
        self.position = initial_base       # base 持仓
        self.cash = initial_quote          # quote 现金
        self.initial_equity = 0.0

        self.obi_deque: deque[float] = deque(maxlen=cfg.window_size)

        # 当前挂单
        self._bid_price = 0.0
        self._ask_price = 0.0
        self._bid_ts = 0.0
        self._ask_ts = 0.0
        self._bid_active = False
        self._ask_active = False

        # 交易记录
        self.trades: list[dict] = []
        self.equity_curve: list[float] = []
        self.pnl_series: list[float] = []

    # ------------------------------------------------------------------
    # 每 tick 回调
    # ------------------------------------------------------------------

    def on_tick(
        self,
        ts: float,               # 秒
        mid_price: float,
        best_bid: float,
        best_ask: float,
        bid_levels: list[tuple[float, float]],
        ask_levels: list[tuple[float, float]],
    ) -> None:
        """处理一个 tick：计算因子 → 生成报价 → 模拟成交。"""

        # ---- 1. 因子计算 ----
        bid_vol = sum(q for _, q in bid_levels[: cfg.obi_depth])
        ask_vol = sum(q for _, q in ask_levels[: cfg.obi_depth])
        denom = bid_vol + ask_vol
        if denom == 0:
            return
        obi_raw = (bid_vol - ask_vol) / denom
        self.obi_deque.append(obi_raw)

        half = cfg.window_size // 2
        if len(self.obi_deque) < half:
            return  # 窗口不足，不报价
        obi_smooth = float(np.mean(self.obi_deque))

        # microprice
        bid_vol1 = bid_levels[0][1] if bid_levels else 0.0
        ask_vol1 = ask_levels[0][1] if ask_levels else 0.0
        if bid_vol1 + ask_vol1 > 0:
            micro = (ask_vol1 * best_bid + bid_vol1 * best_ask) / (bid_vol1 + ask_vol1)
        else:
            micro = mid_price

        base = micro if micro else mid_price

        # ---- 2. 公允价 ----
        adjusted_mid = base + cfg.c1 * obi_smooth * base

        # ---- 3. 库存偏移 ----
        equity_now = self.position * mid_price + self.cash
        if equity_now > 0:
            inv_ratio = self.position / (self.position + self.cash / mid_price) if (self.position + self.cash / mid_price) > 0 else 0.5
            if inv_ratio > 0.7:
                skew = cfg.skew_factor * (inv_ratio - 0.7) / 0.1
            elif inv_ratio < 0.3:
                skew = -cfg.skew_factor * (0.3 - inv_ratio) / 0.1
            else:
                skew = 0.0
        else:
            skew = 0.0

        adjusted_mid -= skew * adjusted_mid

        # ---- 4. 报价 ----
        spread = max(cfg.tick_size, adjusted_mid * cfg.spread_bps / 10000.0)
        tick = cfg.tick_size

        bid_p = math.floor((adjusted_mid * (1 - spread / 2)) / tick) * tick
        ask_p = math.ceil((adjusted_mid * (1 + spread / 2)) / tick) * tick

        # 盘口保护
        bid_p = min(bid_p, best_bid) if best_bid > 0 else bid_p
        ask_p = max(ask_p, best_ask) if best_ask > 0 else ask_p

        # ---- 5. 撤单判断 ----
        need_bid = (
            not self._bid_active
            or ts - self._bid_ts > cfg.ttl
            or abs(bid_p - self._bid_price) > cfg.reprice_threshold * tick
        )
        need_ask = (
            not self._ask_active
            or ts - self._ask_ts > cfg.ttl
            or abs(ask_p - self._ask_price) > cfg.reprice_threshold * tick
        )

        if need_bid:
            self._bid_active = True
            self._bid_price = bid_p
            self._bid_ts = ts

        if need_ask:
            self._ask_active = True
            self._ask_price = ask_p
            self._ask_ts = ts

        # ---- 6. 模拟成交 ----
        # 简化：若 bid ≥ best_ask 则成交买；若 ask ≤ best_bid 则成交卖
        # 实际做市是 post_only（不交叉），这里简化模拟
        qty = cfg.order_size

        if self._bid_active and bid_p >= best_ask:
            self.position += qty
            self.cash -= qty * best_ask
            self._bid_active = False
            self.trades.append({"side": "buy", "px": best_ask, "qty": qty, "ts": ts})

        if self._ask_active and ask_p <= best_bid:
            self.position -= qty
            self.cash += qty * best_bid
            self._ask_active = False
            self.trades.append({"side": "sell", "px": best_bid, "qty": qty, "ts": ts})

        # ---- 7. 记录净值 ----
        eq = self.position * mid_price + self.cash
        self.equity_curve.append(eq)

    # ------------------------------------------------------------------
    # 绩效
    # ------------------------------------------------------------------

    def compute_metrics(self, final_mid: float) -> dict:
        eq_arr = np.array(self.equity_curve, dtype=np.float64)
        if len(eq_arr) < 2:
            return {}

        # PnL
        total_pnl = float(eq_arr[-1] - self.initial_equity)

        # 收益率序列
        returns = np.diff(eq_arr) / (eq_arr[:-1] + 1e-12)
        ann_sharpe = float(np.mean(returns) / np.std(returns) * np.sqrt(365 * 24 * 36000)) if np.std(returns) > 0 else 0.0

        # 最大回撤
        peak = np.maximum.accumulate(eq_arr)
        dd = (eq_arr - peak) / peak
        max_dd = float(abs(np.min(dd))) * 100

        # 交易统计
        n_trades = len(self.trades)
        trade_pnls: list[float] = []
        buy_qty = sell_qty = 0.0
        for t in self.trades:
            if t["side"] == "buy":
                buy_qty += t["qty"]
                trade_pnls.append(-t["px"] * t["qty"])  # simplified
            else:
                sell_qty += t["qty"]
                trade_pnls.append(t["px"] * t["qty"])

        win_rate = sum(1 for p in trade_pnls if p > 0) / max(n_trades, 1) * 100

        return {
            "total_pnl": total_pnl,
            "sharpe": ann_sharpe,
            "max_drawdown_pct": max_dd,
            "win_rate_pct": win_rate,
            "total_trades": n_trades,
            "total_volume": buy_qty + sell_qty,
            "final_equity": float(eq_arr[-1]),
            "final_position": self.position,
        }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run(data_path: str) -> dict:
    print(f"Loading {data_path} ...")
    data = np.load(data_path)
    n_ticks = len(data["timestamp"])
    print(f"  {n_ticks:,} ticks loaded")

    # 初始化策略
    initial_base = 0.0
    initial_quote = 5000.0
    mid_init = (float(data["bid_px_00"][0]) + float(data["ask_px_00"][0])) / 2.0
    strategy = BacktestStrategy(initial_base, initial_quote)
    strategy.initial_equity = initial_base * mid_init + initial_quote

    # 预加载所有列到内存（避免 npz 内存映射磁盘 IO）
    print("  Preloading arrays into RAM ...")
    depth = min(20, cfg.obi_depth)
    bid_px_cols = [data[f"bid_px_{lv:02d}"].astype(np.float64) for lv in range(depth)]
    bid_sz_cols = [data[f"bid_sz_{lv:02d}"].astype(np.float64) for lv in range(depth)]
    ask_px_cols = [data[f"ask_px_{lv:02d}"].astype(np.float64) for lv in range(depth)]
    ask_sz_cols = [data[f"ask_sz_{lv:02d}"].astype(np.float64) for lv in range(depth)]
    ts_arr = data["timestamp"].astype(np.float64)

    # 回测主循环
    t0 = time.perf_counter()
    for i in range(n_ticks):
        # 读取订单簿（从预加载 RAM 数组）
        bid_levels = []
        ask_levels = []
        for lv in range(depth):
            bp = bid_px_cols[lv][i]
            bq = bid_sz_cols[lv][i]
            ap = ask_px_cols[lv][i]
            aq = ask_sz_cols[lv][i]
            if not np.isnan(bp) and not np.isnan(bq):
                bid_levels.append((bp, bq))
            if not np.isnan(ap) and not np.isnan(aq):
                ask_levels.append((ap, aq))

        best_bid = bid_levels[0][0] if bid_levels else 0.0
        best_ask = ask_levels[0][0] if ask_levels else 0.0
        mid_price = (best_bid + best_ask) / 2.0 if best_bid and best_ask else 50000.0
        ts = ts_arr[i] / 1e6

        strategy.on_tick(
            ts=ts,
            mid_price=mid_price,
            best_bid=best_bid,
            best_ask=best_ask,
            bid_levels=bid_levels,
            ask_levels=ask_levels,
        )

    elapsed = time.perf_counter() - t0
    metrics = strategy.compute_metrics(mid_price)

    # 报告
    print()
    print("=" * 56)
    print("  HFT Market Maker — 5H Backtest Report")
    print("=" * 56)
    print(f"  Ticks processed:   {n_ticks:>12,}")
    print(f"  Elapsed:           {elapsed:>10.1f}s  ({n_ticks/elapsed:,.0f} ticks/s)")
    print(f"  Total PnL:         {metrics['total_pnl']:>+12.4f}")
    print(f"  Sharpe (ann):      {metrics['sharpe']:>12.2f}")
    print(f"  Max Drawdown:      {metrics['max_drawdown_pct']:>11.2f}%")
    print(f"  Win Rate:          {metrics['win_rate_pct']:>11.1f}%")
    print(f"  Total Trades:      {metrics['total_trades']:>12d}")
    print(f"  Total Volume:      {metrics['total_volume']:>12.4f}")
    print(f"  Final Equity:      {metrics['final_equity']:>12.2f}")
    print(f"  Final Position:    {metrics['final_position']:>12.4f}")
    print("=" * 56)
    print()

    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5H Backtest Runner")
    parser.add_argument(
        "--data",
        default="hft_maker/data/BTC-USDT_synth_5H.npz",
        help="Path to .npz order book data",
    )
    args = parser.parse_args()

    run(args.data)
