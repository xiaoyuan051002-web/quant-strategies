"""
纯 Python 技术指标实现 — 无外部 TA 库依赖
所有指标均为向量化实现，适用于 pandas DataFrame
"""

import numpy as np
import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    """指数移动平均"""
    return series.ewm(span=period, adjust=False).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    """简单移动平均"""
    return series.rolling(window=period).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range — 波动率度量"""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range.ewm(span=period, adjust=False).mean()


def donchian(df: pd.DataFrame, period: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Donchian Channel — 返回 (upper, middle, lower)"""
    high = df["high"]
    low = df["low"]
    upper = high.rolling(window=period).max()
    lower = low.rolling(window=period).min()
    middle = (upper + lower) / 2
    return upper, middle, lower


def adx(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Average Directional Index — 趋势强度指标，返回 (adx, pdi, ndi)"""
    high, low, close = df["high"], df["low"], df["close"]

    dm_plus = high.diff()
    dm_minus = -low.diff()
    dm_plus = dm_plus.where(dm_plus > dm_minus, 0)
    dm_plus = dm_plus.where(dm_plus > 0, 0)
    dm_minus = dm_minus.where(dm_minus > dm_plus, 0)
    dm_minus = dm_minus.where(dm_minus > 0, 0)

    tr = atr(df, 1) * (period - 1)  # single-period TR, then smooth
    # Recalculate properly
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr_raw = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    tr_smooth = tr_raw.ewm(span=period, adjust=False).mean()

    di_plus = 100 * dm_plus.ewm(span=period, adjust=False).mean() / tr_smooth
    di_minus = 100 * dm_minus.ewm(span=period, adjust=False).mean() / tr_smooth

    dx = 100 * (di_plus - di_minus).abs() / (di_plus + di_minus)
    adx_series = dx.ewm(span=period, adjust=False).mean()

    return adx_series, di_plus, di_minus


def chandelier_exit(df: pd.DataFrame, atr_series: pd.Series, mult: float = 3.0
                    ) -> tuple[pd.Series, pd.Series]:
    """Chandelier Exit 吊灯止损 — 返回 (long_stop, short_stop)"""
    high = df["high"]
    low = df["low"]

    highest_high = high.rolling(window=22).max()
    lowest_low = low.rolling(window=22).min()

    long_stop = highest_high - mult * atr_series
    short_stop = lowest_low + mult * atr_series

    return long_stop, short_stop


def volatility_ratio(df: pd.DataFrame, period: int = 21) -> pd.Series:
    """
    波动率比率 — 用于判断市场是否在扩张/收缩
    > 1: 波动率在扩大（趋势可能启动）
    < 1: 波动率在收缩（可能进入盘整）
    """
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    short_tr = tr.ewm(span=period, adjust=False).mean()
    long_tr = tr.ewm(span=period * 3, adjust=False).mean()
    return short_tr / long_tr


def momentum_score(close: pd.Series, fast: int = 20, slow: int = 50) -> pd.Series:
    """
    动量分数 — 多周期收益率加权
    正值表示上行趋势，负值表示下行趋势
    """
    ret_short = close.pct_change(fast)
    ret_long = close.pct_change(slow)
    return (ret_short * 0.6 + ret_long * 0.4) * 100


def rolling_sharpe(close: pd.Series, period: int = 60) -> pd.Series:
    """滚动夏普比率 — 用于风控过滤"""
    returns = close.pct_change()
    roll_mean = returns.rolling(period).mean()
    roll_std = returns.rolling(period).std()
    return (roll_mean / roll_std) * np.sqrt(365)
