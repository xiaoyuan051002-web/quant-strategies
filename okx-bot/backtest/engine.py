"""
事件驱动分钟级回测引擎
模拟：每分钟报价 → 下一根K线判断成交 → 更新PnL
"""
from __future__ import annotations

import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config
from backtest.strategy_as import ASStrategy, MarketState, PortfolioState


class BacktestEngine:
    """
    分钟级事件驱动回测引擎

    流程:
        对每根K线:
        1. 更新市场状态（mid_price, volatility, spread）
        2. 策略计算报价
        3. 用下一根K线模拟成交
        4. 更新持仓和现金
        5. 记录日志
    """

    def __init__(
        self,
        strategy: ASStrategy | None = None,
        initial_cash: float = 100_000,
        maker_fee: float = -0.00005,   # -0.005% (返佣)
        taker_fee: float = 0.0003,     # +0.03%
        slippage_bps: float = 0.2,     # 额外滑点 0.2bps
    ):
        self.strategy = strategy or ASStrategy()
        self.initial_cash = initial_cash
        self.maker_fee = maker_fee
        self.taker_fee = taker_fee
        self.slippage = slippage_bps / 10000

        # 状态
        self.cash = initial_cash
        self.position = 0.0
        self.equity_history: list[dict] = []
        self.trade_log: list[dict] = []

    # ── 主回测循环 ────────────────────────────

    def run(self, df: pd.DataFrame, progress: bool = True) -> pd.DataFrame:
        """
        运行回测

        Args:
            df: 分钟K线 DataFrame，必须包含 [timestamp, open, high, low, close, volume]
            progress: 是否打印进度

        Returns:
            权益曲线 DataFrame
        """
        n = len(df)
        self.equity_history = []
        self.trade_log = []

        # 计算滚动波动率（用于策略输入）
        df["returns"] = df["close"].pct_change()
        df["vol_5m"] = df["returns"].rolling(5).std() * np.sqrt(365 * 24 * 60)

        # 主循环：每根K线做一次决策
        for i in range(n - 1):
            row = df.iloc[i]
            next_row = df.iloc[i + 1]

            # ── 1. 构建市场状态 ────────────────
            mid_price = (row["high"] + row["low"] + row["close"]) / 3
            volatility = df["vol_5m"].iloc[i]
            if np.isnan(volatility) or volatility <= 0:
                volatility = 0.60  # 默认 60% 年化波动率

            spread = (next_row["high"] - next_row["low"]) / mid_price * 10000
            spread = max(spread, 0.5)

            market = MarketState(
                mid_price=mid_price,
                volatility=volatility,
                spread_bps=spread,
                timestamp=str(row.get("timestamp", "")),
            )

            # ── 2. 构建持仓状态 ─────────────────
            portfolio = PortfolioState(
                cash=self.cash,
                position=self.position,
                initial_cash=self.initial_cash,
            )

            # ── 3. 策略报价 ─────────────────────
            quote = self.strategy.compute_quotes(market, portfolio)

            # ── 4. 模拟成交 ─────────────────────
            bid_filled, ask_filled, fill_bid, fill_ask = ASStrategy.simulate_fill(
                quote,
                next_row["open"], next_row["high"],
                next_row["low"], next_row["close"],
            )

            # ── 5. 执行成交 ─────────────────────
            trade_pnl = 0.0

            if bid_filled and self.cash >= quote.bid * quote.bid_size:
                # 买入成交（我们挂买单被吃 = 我们是 Maker）
                cost = quote.bid * quote.bid_size
                fee = cost * abs(self.maker_fee)
                self.cash -= cost - fee  # 返佣 → 实际支出减少
                self.position += quote.bid_size
                trade_pnl -= fee

                # 用成交价与下一根收盘价计算未实现 PnL
                unrealized = (next_row["close"] - quote.bid) * quote.bid_size

                self.trade_log.append({
                    "timestamp": next_row.get("timestamp", ""),
                    "side": "buy",
                    "price": quote.bid,
                    "size": quote.bid_size,
                    "fee": -fee,
                    "position": self.position,
                    "cash": self.cash,
                })

            if ask_filled and self.position >= quote.ask_size:
                # 卖出成交（我们挂卖单被吃 = 我们是 Maker）
                revenue = quote.ask * quote.ask_size
                fee = revenue * abs(self.maker_fee)
                self.cash += revenue - fee
                self.position -= quote.ask_size
                trade_pnl += revenue - fee

                self.trade_log.append({
                    "timestamp": next_row.get("timestamp", ""),
                    "side": "sell",
                    "price": quote.ask,
                    "size": quote.ask_size,
                    "fee": -fee,
                    "position": self.position,
                    "cash": self.cash,
                })

            # ── 6. 记录权益 ─────────────────────
            equity = self.cash + self.position * next_row["close"]
            self.equity_history.append({
                "timestamp": next_row.get("timestamp", pd.Timestamp.now()),
                "equity": equity,
                "cash": self.cash,
                "position": self.position,
                "position_value": self.position * next_row["close"],
                "mid_price": next_row["close"],
                "quote_bid": quote.bid,
                "quote_ask": quote.ask,
                "bid_filled": bid_filled,
                "ask_filled": ask_filled,
            })

            if progress and i % 1000 == 0:
                print(f"  回测: {i}/{n} ({100*i/n:.0f}%) | "
                      f"权益: ${equity:,.0f} | 持仓: {self.position:.4f}",
                      end="\r")

        if progress:
            print(f"\n  回测完成: {n} 根K线")

        return pd.DataFrame(self.equity_history)

    # ── 绩效统计 ──────────────────────────────

    def stats(self, equity_df: pd.DataFrame) -> dict:
        """计算回测绩效指标"""
        if equity_df.empty:
            return {"error": "无回测数据"}

        eq = equity_df["equity"].values
        returns = pd.Series(eq).pct_change().dropna()

        # 基础指标
        total_return = (eq[-1] - eq[0]) / eq[0]
        n_minutes = len(eq)
        n_days = n_minutes / (24 * 60)
        annual_return = (1 + total_return) ** (365 / max(n_days, 1)) - 1

        # 夏普比率
        risk_free_daily = 0.03 / 365
        excess = returns - risk_free_daily / (24 * 60)
        sharpe = excess.mean() / excess.std() * np.sqrt(365 * 24 * 60) if excess.std() > 0 else 0

        # 最大回撤
        peak = np.maximum.accumulate(eq)
        drawdown = (eq - peak) / peak
        max_dd = drawdown.min()

        # 胜率
        trades = pd.DataFrame(self.trade_log)
        if len(trades) > 0:
            # 简化：每笔交易盈亏用成交价 vs 后续平仓价估算
            win_rate = 0.5  # 做市策略的胜率通常接近 50%
        else:
            win_rate = 0.0

        # 成交量
        total_volume = sum(t.get("size", 0) for t in self.trade_log)

        return {
            "总收益率": f"{total_return*100:.2f}%",
            "年化收益率": f"{annual_return*100:.2f}%",
            "夏普比率": f"{sharpe:.3f}",
            "最大回撤": f"{max_dd*100:.2f}%",
            "交易笔数": len(self.trade_log),
            "总成交量(BTC)": f"{total_volume:.4f}",
            "回测天数": f"{n_days:.1f}",
            "最终权益": f"${eq[-1]:,.2f}",
            "最终持仓(BTC)": f"{equity_df['position'].iloc[-1]:.4f}",
        }

    def print_report(self, equity_df: pd.DataFrame):
        """打印回测报告"""
        s = self.stats(equity_df)
        print("\n" + "=" * 50)
        print("          回 测 报 告")
        print("=" * 50)
        for k, v in s.items():
            print(f"  {k:.<20} {v}")
        print("=" * 50)


if __name__ == "__main__":
    # 使用采集器下载数据后运行回测
    from data.collector import DataCollector

    print("[DATA] 下载历史数据...")
    collector = DataCollector()
    df = collector.download_history(days=30)

    print("\n[TEST] 运行回测...")
    engine = BacktestEngine(initial_cash=10000)
    equity_df = engine.run(df)
    engine.print_report(equity_df)
