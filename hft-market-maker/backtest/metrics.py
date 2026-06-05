"""
metrics.py — 独立于 hftbacktest 的纯 Python 绩效指标计算。

可以从 CSV / npz / 自定义交易记录计算指标，不依赖 hftbacktest。
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def sharpe_ratio(
    pnl_series: Sequence[float], periods_per_year: int = 365
) -> float:
    """年化夏普比率。"""
    arr = np.asarray(pnl_series, dtype=np.float64)
    if len(arr) < 2:
        return 0.0
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    if std == 0:
        return 0.0
    return (mean / std) * math.sqrt(periods_per_year)


def max_drawdown(equity_curve: Sequence[float]) -> float:
    """最大回撤（百分比）。"""
    arr = np.asarray(equity_curve, dtype=np.float64)
    if len(arr) == 0:
        return 0.0
    peak = np.maximum.accumulate(arr)
    dd = (arr - peak) / peak
    return float(abs(np.min(dd))) * 100


def win_rate(trade_pnls: Sequence[float]) -> float:
    """胜率（百分比）。"""
    arr = np.asarray(trade_pnls, dtype=np.float64)
    if len(arr) == 0:
        return 0.0
    return float(np.sum(arr > 0)) / len(arr) * 100


def profit_factor(trade_pnls: Sequence[float]) -> float:
    """盈亏比 = 总盈利 / 总亏损。"""
    arr = np.asarray(trade_pnls, dtype=np.float64)
    gross_profit = float(np.sum(arr[arr > 0]))
    gross_loss = float(abs(np.sum(arr[arr < 0])))
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def avg_trade_pnl(trade_pnls: Sequence[float]) -> float:
    """平均每笔交易盈亏。"""
    arr = np.asarray(trade_pnls, dtype=np.float64)
    if len(arr) == 0:
        return 0.0
    return float(np.mean(arr))


def avg_spread_capture_bps(
    filled_prices: Sequence[float],
    mid_prices: Sequence[float],
    sides: Sequence[int],  # 1=buy, -1=sell
) -> float:
    """平均捕获价差 (bps)。"""
    if len(filled_prices) == 0:
        return 0.0
    captures = []
    for px, mid, side in zip(filled_prices, mid_prices, sides):
        if mid > 0:
            capture = side * (mid - px) / mid * 10000  # bps
            captures.append(capture)
    return float(np.mean(captures)) if captures else 0.0


# ---------------------------------------------------------------------------
# 综合报告
# ---------------------------------------------------------------------------


def full_report(
    pnl_series: Sequence[float],
    equity_curve: Sequence[float],
    trade_pnls: Sequence[float],
    filled_prices: Sequence[float] = (),
    mid_prices: Sequence[float] = (),
    sides: Sequence[int] = (),
) -> dict:
    """一站式生成所有指标。"""
    return {
        "sharpe": sharpe_ratio(pnl_series),
        "max_drawdown_pct": max_drawdown(equity_curve),
        "win_rate_pct": win_rate(trade_pnls),
        "profit_factor": profit_factor(trade_pnls),
        "avg_trade_pnl": avg_trade_pnl(trade_pnls),
        "total_trades": len(trade_pnls),
        "avg_spread_capture_bps": avg_spread_capture_bps(
            filled_prices, mid_prices, sides
        ),
    }
