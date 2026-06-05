"""
runner.py — 用 hftbacktest 运行回测，输出绩效报告。

使用方式
────────
    python -m backtest.runner --data data/BTC-USDT_2025-01-15.npz

依赖：hftbacktest
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 回测入口
# ---------------------------------------------------------------------------


def run_backtest(data_path: str, output_dir: str = "backtest_results") -> dict:
    """运行单日回测，返回绩效指标字典。

    参数
    ----
    data_path:  .npz 数据文件路径（由 recorder.py 录制或外部获取）
    output_dir: 结果输出目录

    返回
    ----
    {
        "total_pnl":    float,     # 总盈亏 (quote)
        "sharpe":        float,     # 年化夏普（假设 365 个交易日）
        "max_drawdown":  float,     # 最大回撤 (%)
        "win_rate":      float,     # 胜率 (%)
        "total_trades":  int,       # 总成交笔数
        "total_volume":  float,     # 总成交量 (base)
        "avg_spread_capture": float, # 平均捕获价差 (bps)
    }
    """
    try:
        import hftbacktest as hbt
    except ImportError:
        logger.error(
            "hftbacktest not installed. Run: pip install hftbacktest"
        )
        return {}

    # 加载数据
    data = np.load(data_path)

    # 配置回测参数
    asset_type = hbt.LinearAsset
    hbt_config = hbt.Config(
        feed_latency_ns=10_000,       # 10μs 行情延迟
        order_latency_ns=100_000,     # 100μs 下单延迟
        queue_model=hbt.QueueModel(   # 简化队列模型
            max_depth=20,
            tick_size=0.1,
        ),
    )

    # 从我们的 strategy.py 加载策略
    from backtest.strategy import HFTStrategy, create_state

    initial_base = 0.1    # 初始持仓 0.1 BTC
    initial_quote = 5000.0  # 初始现金 5000 USDT
    mid_init = (float(data["bid_px_00"][0]) + float(data["ask_px_00"][0])) / 2.0
    state = create_state(initial_base, initial_quote, mid_init)
    strategy = HFTStrategy(state)

    # 运行回测
    logger.info("Running backtest on %d ticks ...", len(data["timestamp"]))
    stats = hbt.run_backtest(
        data=data,
        strategy=strategy,
        config=hbt_config,
        asset_type=asset_type,
    )

    # 提取绩效
    metrics = _extract_metrics(stats, state)
    _print_report(metrics)
    return metrics


# ---------------------------------------------------------------------------
# 绩效提取
# ---------------------------------------------------------------------------


def _extract_metrics(stats, state) -> dict:
    """从 hftbacktest 的统计输出和 state 中提取关键指标。"""
    import math

    # hftbacktest stats 对象通常包含 .pnl, .trade_num, .daily_pnl 等
    total_pnl = getattr(stats, "pnl", 0.0)
    trade_num = getattr(stats, "trade_num", 0)
    total_volume = getattr(stats, "volume", 0.0)

    # 夏普：从逐笔 PnL 计算
    daily_pnls = getattr(stats, "daily_pnl", None)
    if daily_pnls is not None and len(daily_pnls) > 1:
        sharpe = float(np.mean(daily_pnls) / np.std(daily_pnls) * math.sqrt(365))
    else:
        sharpe = 0.0

    # 最大回撤
    max_dd = float(getattr(stats, "max_drawdown", 0.0))

    # 胜率
    win_count = getattr(stats, "win_count", 0)
    win_rate = (win_count / trade_num * 100) if trade_num > 0 else 0.0

    # 平均价差捕获
    avg_spread_capture = 0.0
    if hasattr(stats, "avg_spread") and hasattr(stats, "total_trades"):
        avg_spread_capture = float(stats.avg_spread * 10000)  # bps

    return {
        "total_pnl": total_pnl,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "total_trades": trade_num,
        "total_volume": total_volume,
        "avg_spread_capture_bps": avg_spread_capture,
    }


def _print_report(metrics: dict) -> None:
    """格式化打印回测报告。"""
    print()
    print("=" * 56)
    print("  HFT Market Maker — Backtest Report")
    print("=" * 56)
    print(f"  Total PnL:         {metrics['total_pnl']:>+12.4f}")
    print(f"  Sharpe (ann):      {metrics['sharpe']:>12.2f}")
    print(f"  Max Drawdown:      {metrics['max_drawdown']:>11.2f}%")
    print(f"  Win Rate:          {metrics['win_rate']:>11.1f}%")
    print(f"  Total Trades:      {metrics['total_trades']:>12d}")
    print(f"  Total Volume:      {metrics['total_volume']:>12.4f}")
    print(f"  Avg Spread Cap:    {metrics['avg_spread_capture_bps']:>11.2f} bps")
    print("=" * 56)
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HFT Market Maker Backtest")
    parser.add_argument("--data", required=True, help="Path to .npz order book data")
    parser.add_argument(
        "--output", default="backtest_results", help="Output directory"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    run_backtest(args.data, args.output)
