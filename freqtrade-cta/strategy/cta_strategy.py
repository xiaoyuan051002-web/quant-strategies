"""
Multi-Timeframe CTA 趋势跟踪策略 — 专为 BTC/USDT 设计

理论基础:
  - Zarattini, Pagani, Barbon (2025): "Catching Crypto Trends"
    Donchian Channel 多周期 ensemble 在加密货币上的有效性验证
  - Clenow (2023): "Following the Trend" — 波动率目标仓位管理
  - Sandberg & Öhman (2014): 11种仓位管理方法比较 → Target Volatility 最优
  - Hurst, Ooi, Pedersen: "A Century of Evidence on Trend-Following"

核心设计:
  1. 多时间框架趋势信号 Ensemble (快/中/慢三级)
  2. ADX 市场状态过滤器 (区分趋势/震荡)
  3. 波动率目标仓位管理 (ATR-based position sizing)
  4. Chandelier Exit 追踪止损
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional

from core.indicators import ema, atr, donchian, adx, chandelier_exit, volatility_ratio
from core.risk_manager import RiskManager


@dataclass
class StrategyConfig:
    """策略参数配置"""
    # Donchian 快速信号
    donchian_fast_period: int = 20
    donchian_fast_weight: float = 0.30

    # EMA 交叉信号
    ema_fast_period: int = 20
    ema_slow_period: int = 50
    ema_weight: float = 0.35

    # Donchian 慢速信号
    donchian_slow_period: int = 50
    donchian_slow_weight: float = 0.35

    # ADX 过滤器
    adx_period: int = 14
    adx_trend_threshold: float = 25.0
    adx_weak_threshold: float = 20.0
    adx_exit_threshold: float = 20.0

    # 波动率
    atr_period: int = 14

    # 风险管理
    risk_per_trade: float = 0.02
    atr_stop_mult: float = 2.0
    chandelier_mult: float = 3.0
    max_drawdown: float = 0.30
    max_leverage: float = 10.0
    allow_short: bool = True

    # 过滤器
    min_volume_btc: float = 100
    volatility_expand_threshold: float = 1.0


class MultiTF_CTA_Strategy:
    """
    多时间框架 CTA 趋势跟踪策略

    信号 Ensemble:
      - Donchian 20 (30%): 捕捉短期突破
      - EMA 20/50 (35%): 捕捉中期趋势转折
      - Donchian 50 (35%): 捕捉长期趋势方向

    市场状态 (ADX):
      - ADX > 25: 趋势市场 → 全仓
      - ADX 20-25: 弱趋势 → 半仓
      - ADX < 20: 震荡 → 空仓

    出场:
      - Chandelier Exit: 3× ATR 追踪止损
      - 信号反转: ensemble 信号反转时出场
      - ADX 退出: ADX < 20 强制平仓
    """

    def __init__(self, config: Optional[StrategyConfig] = None):
        self.cfg = config or StrategyConfig()

    # ── 趋势信号计算 ──────────────────────────────────────

    def _donchian_signal(self, df: pd.DataFrame, period: int) -> pd.Series:
        """
        Donchian Channel 突破信号
        收盘价突破上轨 → +1 (看涨)
        收盘价跌破下轨 → -1 (看跌)
        在通道内 → 0 (中性)
        """
        upper, mid, lower = donchian(df, period)
        close = df["close"]
        signal = pd.Series(0.0, index=df.index)
        signal[close > upper.shift(1)] = 1.0
        signal[close < lower.shift(1)] = -1.0
        return signal

    def _ema_signal(self, df: pd.DataFrame) -> pd.Series:
        """EMA 交叉信号"""
        fast = ema(df["close"], self.cfg.ema_fast_period)
        slow = ema(df["close"], self.cfg.ema_slow_period)
        signal = pd.Series(0.0, index=df.index)
        signal[fast > slow] = 1.0
        signal[fast < slow] = -1.0
        return signal

    def compute_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算所有信号和指标

        Returns:
            DataFrame with columns: signal_donchian_fast, signal_ema,
                                    signal_donchian_slow, ensemble_raw,
                                    signal, adx_value, atr_value,
                                    regime, chandelier_long, chandelier_short
        """
        result = df[["open", "high", "low", "close", "volume"]].copy()

        # --- 趋势信号 ---
        result["signal_donchian_fast"] = self._donchian_signal(df, self.cfg.donchian_fast_period)
        result["signal_ema"] = self._ema_signal(df)
        result["signal_donchian_slow"] = self._donchian_signal(df, self.cfg.donchian_slow_period)

        # --- 信号 Ensemble (加权平均) ---
        result["ensemble_raw"] = (
            result["signal_donchian_fast"] * self.cfg.donchian_fast_weight +
            result["signal_ema"] * self.cfg.ema_weight +
            result["signal_donchian_slow"] * self.cfg.donchian_slow_weight
        )

        # --- ADX 市场状态 ---
        result["adx_value"], result["pdi"], result["ndi"] = adx(df, self.cfg.adx_period)

        # --- 市场 regime ---
        result["regime"] = self._classify_regime(result["adx_value"])

        # --- 半仓缩放因子 ---
        result["position_scale"] = 1.0
        result.loc[result["adx_value"] < self.cfg.adx_trend_threshold, "position_scale"] = 0.5
        result.loc[result["adx_value"] < self.cfg.adx_weak_threshold, "position_scale"] = 0.0

        # --- ATR ---
        result["atr_value"] = atr(df, self.cfg.atr_period)

        # --- Chandelier Exit ---
        result["chandelier_long"], result["chandelier_short"] = chandelier_exit(
            df, result["atr_value"], self.cfg.chandelier_mult
        )

        # --- 波动率扩张 ---
        result["vol_ratio"] = volatility_ratio(df)

        # --- 最终信号 ---
        result["signal"] = self._generate_final_signal(result)

        return result

    def _classify_regime(self, adx_series: pd.Series) -> pd.Series:
        """市场状态分类"""
        regime = pd.Series("ranging", index=adx_series.index)
        regime[adx_series >= self.cfg.adx_weak_threshold] = "weak_trend"
        regime[adx_series >= self.cfg.adx_trend_threshold] = "trending"
        return regime

    def _generate_final_signal(self, df: pd.DataFrame) -> pd.Series:
        """
        综合信号生成

        最终信号 = ensemble_raw × position_scale

        ensemble_raw > 0.2 → long
        ensemble_raw < -0.2 → short
        """
        raw = df["ensemble_raw"]
        scale = df["position_scale"]
        final = raw * scale

        signal = pd.Series(0.0, index=df.index)  # 0 = flat
        signal[final > 0.2] = 1.0   # long
        signal[final < -0.2] = -1.0  # short
        return signal

    # ── 出场逻辑 ──────────────────────────────────────

    def check_exit(self, row: pd.Series, position_side: str,
                   risk_mgr: RiskManager) -> tuple[bool, str]:
        """
        检查是否需要出场

        Returns:
            (should_exit: bool, reason: str)
        """
        # 1. ADX 强制出场
        if row["adx_value"] < self.cfg.adx_exit_threshold:
            return True, "adx_exit"

        # 2. Chandelier Exit
        if position_side == "long" and row["close"] < row["chandelier_long"]:
            return True, "chandelier_long_hit"
        elif position_side == "short" and row["close"] > row["chandelier_short"]:
            return True, "chandelier_short_hit"

        # 3. 信号反转
        if position_side == "long" and row["signal"] == -1.0:
            return True, "signal_reversal"
        elif position_side == "short" and row["signal"] == 1.0:
            return True, "signal_reversal"

        # 4. 波动率突变 (避险)
        if row["vol_ratio"] < 0.3:
            return True, "volatility_collapse"

        return False, ""

    # ── 回测运行 ──────────────────────────────────────

    def run_backtest(self, df: pd.DataFrame, capital: float = 10000) -> tuple[pd.DataFrame, dict]:
        """
        运行回测

        Returns:
            (equity_curve: DataFrame, stats: dict)
        """
        df = self.compute_signals(df)
        rm = RiskManager(
            capital=capital,
            risk_per_trade=self.cfg.risk_per_trade,
            atr_stop_mult=self.cfg.atr_stop_mult,
            chandelier_mult=self.cfg.chandelier_mult,
            max_drawdown_pct=self.cfg.max_drawdown,
            max_leverage=self.cfg.max_leverage,
            allow_short=self.cfg.allow_short,
        )

        equity = []
        current_side = None  # "long" or "short" or None
        cash = capital       # 可用现金 (仅在平仓时变化)
        position_size = 0.0  # 当前持仓数量
        entry_price = 0.0    # 入场价格

        for idx in range(len(df)):
            row = df.iloc[idx]
            timestamp = df.index[idx]
            price = row["close"]

            # 当前持仓市值和权益
            if current_side == "long":
                position_value = position_size * price
                unrealized = (price - entry_price) * position_size
            elif current_side == "short":
                position_value = position_size * price
                unrealized = (entry_price - price) * position_size
            else:
                position_value = 0.0
                unrealized = 0.0

            current_equity = cash + unrealized

            if pd.isna(row["atr_value"]) or pd.isna(row["adx_value"]):
                equity.append({"timestamp": timestamp, "equity": current_equity,
                               "position": 1 if current_side == "long" else -1 if current_side == "short" else 0,
                               "action": "skip"})
                continue

            # 熔断检查
            peak = max(rm.peak_capital, current_equity)
            if (peak - current_equity) / peak >= rm.max_drawdown_pct:
                if current_side:
                    cash += unrealized  # 平仓时 cash 变化
                    trade = rm.close_position(current_side, price, timestamp, "circuit_breaker")
                    current_side = None
                    position_size = 0.0
                equity.append({"timestamp": timestamp, "equity": cash,
                               "position": 0, "action": "circuit_breaker"})
                continue

            action = "hold"
            exit_reason = ""

            if current_side:
                should_exit, exit_reason = self.check_exit(row, current_side, rm)

                if should_exit:
                    cash += unrealized  # 锁定盈亏
                    trade = rm.close_position(current_side, price, timestamp, exit_reason)
                    current_side = None
                    position_size = 0.0
                    action = f"close_{exit_reason}"

            if current_side is None and cash > capital * 0.01:
                signal = row["signal"]
                if signal == 1.0:
                    atr_val = row["atr_value"]
                    size = rm.calc_position_size(price, atr_val)
                    size *= row["position_scale"]
                    if size * price > cash * 0.005:
                        current_side = "long"
                        position_size = size
                        entry_price = price
                        rm.open_position(timestamp, "long", price, size,
                                         rm.calc_initial_stop(price, atr_val, "long"),
                                         row["ensemble_raw"])
                        action = "open_long"

                elif signal == -1.0 and self.cfg.allow_short:
                    atr_val = row["atr_value"]
                    size = rm.calc_position_size(price, atr_val)
                    size *= row["position_scale"]
                    if size * price > cash * 0.005:
                        current_side = "short"
                        position_size = size
                        entry_price = price
                        rm.open_position(timestamp, "short", price, size,
                                         rm.calc_initial_stop(price, atr_val, "short"),
                                         row["ensemble_raw"])
                        action = "open_short"

            # 重新计算当前权益 (可能刚开仓/平仓)
            if current_side == "long":
                unrealized = (price - entry_price) * position_size
            elif current_side == "short":
                unrealized = (entry_price - price) * position_size
            else:
                unrealized = 0.0
            current_equity = cash + unrealized

            rm.update_capital(current_equity)
            equity.append({"timestamp": timestamp, "equity": current_equity,
                           "position": 1 if current_side == "long" else -1 if current_side == "short" else 0,
                           "action": action, "price": price,
                           "adx": row["adx_value"], "regime": row["regime"]})

        equity_df = pd.DataFrame(equity)
        stats = self._calc_stats(equity_df, rm, capital)
        return equity_df, stats

    def _calc_stats(self, equity_df: pd.DataFrame, rm: RiskManager,
                    initial_capital: float) -> dict:
        """计算回测统计指标"""
        if equity_df.empty:
            return {}

        eq = equity_df["equity"].values
        final_equity = eq[-1]
        total_return = (final_equity - initial_capital) / initial_capital * 100

        # 日收益率
        equity_df["returns"] = equity_df["equity"].pct_change()
        daily = equity_df.set_index("timestamp")["equity"].resample("D").last().dropna()
        daily_ret = daily.pct_change().dropna()

        # 年化指标
        n_days = len(daily_ret)
        ann_return = ((1 + total_return / 100) ** (365 / max(n_days, 1)) - 1) * 100
        ann_vol = daily_ret.std() * np.sqrt(365) * 100
        sharpe = (ann_return - 3.0) / ann_vol if ann_vol > 0 else 0

        # 最大回撤
        peak = np.maximum.accumulate(eq)
        drawdown = (peak - eq) / peak
        max_dd = drawdown.max() * 100

        # Calmar ratio
        calmar = ann_return / max_dd if max_dd > 0 else 0

        trade_stats = rm.get_stats()

        return {
            "initial_capital": initial_capital,
            "final_equity": final_equity,
            "total_return_pct": total_return,
            "ann_return_pct": ann_return,
            "ann_volatility_pct": ann_vol,
            "sharpe_ratio": sharpe,
            "max_drawdown_pct": max_dd,
            "calmar_ratio": calmar,
            **trade_stats,
        }
