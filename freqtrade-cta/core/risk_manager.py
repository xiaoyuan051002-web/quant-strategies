"""
风险管理模块 — 支持杠杆和做空

参考: Clenow (2023) "Following the Trend", Zarattini et al. (2025)
"""

import numpy as np
import pandas as pd


class RiskManager:
    """
    CTA 风险管理器 (支持多空 + 杠杆)

    核心功能:
    1. 波动率目标仓位计算 — 风险控制在资本的固定百分比
    2. 杠杆上限 — 名义价值不超过 capital × max_leverage
    3. 双向持仓 — long/short 同时支持
    4. Chandelier Exit 追踪止损
    5. 最大回撤熔断
    """

    def __init__(self,
                 capital: float = 10000,
                 risk_per_trade: float = 0.02,
                 atr_stop_mult: float = 2.0,
                 chandelier_mult: float = 3.0,
                 max_drawdown_pct: float = 0.30,
                 max_leverage: float = 10.0,
                 allow_short: bool = True,
                 compound: bool = True):
        """
        Args:
            capital: 初始资金
            risk_per_trade: 每笔交易风险比例 (0.02 = 2%)
            atr_stop_mult: 初始止损 ATR 倍数
            chandelier_mult: 吊灯止损 ATR 倍数
            max_drawdown_pct: 最大回撤阈值
            max_leverage: 最大杠杆倍数 (10 = 10x)
            allow_short: 是否允许做空
            compound: 是否复利
        """
        self.initial_capital = capital
        self.capital = capital
        self.risk_per_trade = risk_per_trade
        self.atr_stop_mult = atr_stop_mult
        self.chandelier_mult = chandelier_mult
        self.max_drawdown_pct = max_drawdown_pct
        self.max_leverage = max_leverage
        self.allow_short = allow_short
        self.compound = compound

        self.peak_capital = capital
        self.current_drawdown = 0.0
        self.positions: dict = {}
        self.trade_history: list = []

    def update_capital(self, current_value: float):
        """更新当前资本并检查回撤"""
        self.capital = current_value
        if current_value > self.peak_capital:
            self.peak_capital = current_value
        self.current_drawdown = (self.peak_capital - current_value) / self.peak_capital

    def is_circuit_breaker(self) -> bool:
        """回撤熔断检查"""
        return self.current_drawdown >= self.max_drawdown_pct

    def calc_position_size(self, price: float, atr_value: float,
                           leverage: float = None) -> float:
        """
        杠杆化波动率目标仓位计算

        两步:
          1. 风险基础: size = (capital × risk%) / (ATR × stop_mult)
             确保止损触发时损失不超过资本的 risk%
          2. 杠杆上限: max_notional = capital × max_leverage
             名义价值不超过总杠杆上限

        Args:
            price: 当前价格
            atr_value: 当前 ATR 值
            leverage: 实际使用杠杆 (默认 max_leverage)

        Returns:
            合约数量 (BTC)
        """
        if atr_value <= 0 or price <= 0:
            return 0.0

        lev = leverage if leverage is not None else self.max_leverage
        active_capital = self.capital if self.compound else self.initial_capital

        # Step 1: 风险基础仓位
        risk_amount = active_capital * self.risk_per_trade
        stop_distance = atr_value * self.atr_stop_mult
        risk_size = risk_amount / stop_distance

        # Step 2: 杠杆上限 — 名义价值不超过 capital × max_leverage
        max_notional = active_capital * lev
        max_size_by_notional = max_notional / price

        # 取较小值 (风险控制优先)
        position_size = min(risk_size, max_size_by_notional)

        return position_size

    def calc_position_metrics(self, entry_price: float, size: float,
                              atr_value: float, side: str, leverage: float = 1.0) -> dict:
        """
        计算仓位关键指标

        Returns:
            dict: notional_value, margin_used, risk_amount, liq_price_est
        """
        notional = size * entry_price
        margin = notional / self.max_leverage
        stop_distance = atr_value * self.atr_stop_mult
        risk_amount = size * stop_distance

        # 估算强平价格 (简化: 保证金耗尽时)
        if side == "long":
            liq_est = entry_price * (1 - 1.0 / self.max_leverage + 0.005)
        else:
            liq_est = entry_price * (1 + 1.0 / self.max_leverage - 0.005)

        return {
            "notional_value": notional,
            "margin_used": margin,
            "risk_amount": risk_amount,
            "liq_price_est": liq_est,
        }

    def calc_chandelier_stop(self,
                             df_since_entry: pd.DataFrame,
                             atr_series_since: pd.Series,
                             side: str) -> float:
        """
        Chandelier Exit 追踪止损

        Long:  stop = max(high since entry) - ATR × mult
        Short: stop = min(low since entry) + ATR × mult
        """
        if side == "long":
            highest = df_since_entry["high"].max()
            return highest - self.chandelier_mult * atr_series_since.iloc[-1]
        elif side == "short":
            lowest = df_since_entry["low"].min()
            return lowest + self.chandelier_mult * atr_series_since.iloc[-1]
        return 0.0

    def calc_initial_stop(self, entry_price: float, atr_value: float, side: str) -> float:
        """初始止损价"""
        if side == "long":
            return entry_price - self.atr_stop_mult * atr_value
        else:
            return entry_price + self.atr_stop_mult * atr_value

    def open_position(self, timestamp: pd.Timestamp, side: str, price: float,
                      size: float, stop_loss: float, signal_score: float,
                      leverage: float = 1.0):
        """记录开仓"""
        self.positions[side] = {
            "entry_time": timestamp,
            "entry_price": price,
            "size": size,
            "stop_loss": stop_loss,
            "signal_score": signal_score,
            "leverage": leverage,
            "highest_high": price,
            "lowest_low": price,
        }

    def close_position(self, side: str, exit_price: float, exit_time: pd.Timestamp,
                       exit_reason: str) -> dict:
        """记录平仓并返回交易统计"""
        if side not in self.positions:
            return {}

        pos = self.positions.pop(side)
        entry = pos["entry_price"]
        size = pos["size"]

        if side == "long":
            pnl = (exit_price - entry) * size
            pnl_pct = (exit_price / entry - 1) * 100
        else:  # short
            pnl = (entry - exit_price) * size
            pnl_pct = (1 - exit_price / entry) * 100

        trade = {
            "entry_time": pos["entry_time"],
            "exit_time": exit_time,
            "side": side,
            "entry_price": entry,
            "exit_price": exit_price,
            "size": size,
            "pnl": pnl,
            "pnl_pct": pnl_pct,
            "exit_reason": exit_reason,
            "holding_bars": (exit_time - pos["entry_time"]).total_seconds() / 3600,
        }
        self.trade_history.append(trade)
        return trade

    def has_position(self, side: str = None) -> bool:
        """检查是否有持仓"""
        if side:
            return side in self.positions
        return len(self.positions) > 0

    def get_stats(self) -> dict:
        """交易统计"""
        if not self.trade_history:
            return {"total_trades": 0}
        trades = self.trade_history
        wins = [t for t in trades if t["pnl"] > 0]
        losses = [t for t in trades if t["pnl"] <= 0]

        longs = [t for t in trades if t["side"] == "long"]
        shorts = [t for t in trades if t["side"] == "short"]

        return {
            "total_trades": len(trades),
            "win_rate": len(wins) / len(trades) * 100 if trades else 0,
            "avg_win": np.mean([t["pnl"] for t in wins]) if wins else 0,
            "avg_loss": np.mean([t["pnl"] for t in losses]) if losses else 0,
            "total_pnl": sum(t["pnl"] for t in trades),
            "avg_holding_hours": np.mean([t["holding_bars"] for t in trades]) if trades else 0,
            "max_drawdown": self.current_drawdown * 100,
            "profit_factor": (abs(sum(t["pnl"] for t in wins)) /
                              abs(sum(t["pnl"] for t in losses))) if losses else float("inf"),
            "long_trades": len(longs),
            "short_trades": len(shorts),
            "long_pnl": sum(t["pnl"] for t in longs),
            "short_pnl": sum(t["pnl"] for t in shorts),
        }
