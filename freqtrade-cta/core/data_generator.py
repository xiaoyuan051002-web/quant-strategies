"""
生成 BTC/USDT 模拟数据 — 用于离线回测和策略验证

基于几何布朗运动 + 多周期趋势叠加，模拟 BTC 价格特征：
  - 长期上升趋势
  - 4年减半周期牛熊转换
  - 波动率聚集效应
  - 日内 OHLC 结构
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_btc_data(days: int = 1460, timeframe: str = "1h",
                      start_price: float = 46000, seed: int = 42) -> pd.DataFrame:
    """
    生成模拟的 BTC/USDT OHLCV 数据

    价格模型: 几何布朗运动 + 周期性趋势
      dS/S = μ(t)dt + σ(t)dW

    其中 μ(t) 包含4年减半周期趋势
    σ(t) 包含波动率聚集效应

    Args:
        days: 数据天数 (默认1460 ≈ 4年)
        timeframe: K线周期 ('1h' 或 '1d')
        start_price: 起始价格
        seed: 随机种子

    Returns:
        OHLCV DataFrame with datetime index
    """
    rng = np.random.default_rng(seed)

    if timeframe == "1h":
        n_bars = days * 24
    elif timeframe == "1d":
        n_bars = days
    else:
        n_bars = days * 24

    bars_per_year = 365 * (24 if timeframe == "1h" else 1)

    # ── 基础参数 ──
    annual_drift = 0.40       # 年化期望收益 40%
    annual_vol = 0.75         # 年化波动率 75%
    bar_dt = 1 / bars_per_year
    bar_drift = annual_drift * bar_dt
    bar_vol = annual_vol * np.sqrt(bar_dt)

    # ── 趋势分量: 多周期正弦叠加 ──
    t = np.arange(n_bars)
    phase = t / bars_per_year  # 以年为单位

    # 趋势用年化收益率 = 累计收益率，不需要乘以 bar_vol
    # 正弦波直接在年化收益率上叠加 (单位: %/年)
    trend_4y = 0.80 * np.sin(2 * np.pi * phase / 4 + 1.5)
    trend_1y = 0.15 * np.sin(2 * np.pi * phase + 0.5)
    trend_half = 0.05 * np.sin(2 * np.pi * phase * 2)

    annual_trend = annual_drift + trend_4y + trend_1y + trend_half
    combined_trend = annual_trend * bar_dt

    # ── 波动率聚集: 使用 EMA 平滑的已实现波动率反馈 ──
    # 先生成基础随机冲击
    base_shocks = rng.normal(0, 1, n_bars)

    # 波动率状态: 初始 = 1, 有反馈机制
    vol_mult = np.ones(n_bars)
    ema_alpha = 0.05  # EMA 衰减因子 (~20天半衰期 for 1d, ~480h for 1h)

    for i in range(1, n_bars):
        # 波动率反馈: 近期大波动 → 当前波动升高
        recent_vol = np.abs(base_shocks[max(0, i-100):i]).mean() if i > 0 else 1.0
        target_vol = 0.3 + 0.7 * min(recent_vol, 4.0)
        vol_mult[i] = vol_mult[i-1] * (1 - ema_alpha) + target_vol * ema_alpha

    vol_mult = np.clip(vol_mult, 0.3, 3.0)

    # ── 生成价格 ──
    effective_vol = bar_vol * vol_mult

    # 对数收益率
    log_returns = combined_trend + effective_vol * base_shocks

    # 价格
    close = start_price * np.exp(np.cumsum(log_returns))

    # ── 生成 OHLC ──
    open_price = np.zeros(n_bars)
    high = np.zeros(n_bars)
    low = np.zeros(n_bars)

    open_price[0] = start_price
    for i in range(n_bars):
        if i > 0:
            open_price[i] = close[i - 1]

        # 日内振幅与波动率成正比
        bar_range = effective_vol[i] * close[i] * 1.5

        h = max(open_price[i], close[i])
        l = min(open_price[i], close[i])

        # 上影线 / 下影线
        high[i] = h + bar_range * rng.random() * 0.4
        low[i] = l - bar_range * rng.random() * 0.4

        low[i] = max(low[i], close[i] * 0.92)
        high[i] = max(high[i], h * 1.001)

    # ── 成交量 ──
    base_vol = 10000
    ret_abs = np.abs(log_returns)
    norm_ret = ret_abs / (ret_abs.std() + 1e-10)
    volume = base_vol * (0.3 + 0.7 * norm_ret) * (0.5 + rng.random(n_bars))
    volume = volume.astype(int)

    # ── DataFrame ──
    if timeframe == "1h":
        start_dt = datetime(2022, 1, 1)
        timestamps = [start_dt + timedelta(hours=i) for i in range(n_bars)]
    else:
        start_dt = datetime(2022, 1, 1)
        timestamps = [start_dt + timedelta(days=i) for i in range(n_bars)]

    df = pd.DataFrame({
        "timestamp": timestamps,
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })
    df.set_index("timestamp", inplace=True)

    return df


def save_sample_data(df: pd.DataFrame, path: str):
    """保存数据"""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path)


if __name__ == "__main__":
    # 生成 4 年 1h 数据
    df_1h = generate_btc_data(days=1460, timeframe="1h")
    print(f"1h 数据: {len(df_1h)} 条 K线")
    print(f"日期范围: {df_1h.index[0]} → {df_1h.index[-1]}")
    print(f"价格范围: ${df_1h['close'].min():,.2f} → ${df_1h['close'].max():,.2f}")
    print(f"年化波动率: {df_1h['close'].pct_change().std() * np.sqrt(365 * 24) * 100:.1f}%")
    print(f"总涨跌幅: {(df_1h['close'].iloc[-1] / df_1h['close'].iloc[0] - 1) * 100:+.1f}%")
    print(f"最高/最低比: {df_1h['close'].max() / df_1h['close'].min():.1f}x")

    # 日线数据
    df_d = generate_btc_data(days=1460, timeframe="1d")
    print(f"\n日线数据: {len(df_d)} 条 K线")
    print(f"价格范围: ${df_d['close'].min():,.2f} → ${df_d['close'].max():,.2f}")
    print(f"年化波动率: {df_d['close'].pct_change().std() * np.sqrt(365) * 100:.1f}%")
    print(f"总涨跌幅: {(df_d['close'].iloc[-1] / df_d['close'].iloc[0] - 1) * 100:+.1f}%")

    save_sample_data(df_1h, "user_data/data/BTC_USDT_1h.parquet")
    save_sample_data(df_d, "user_data/data/BTC_USDT_1d.parquet")
    print("\n模拟数据已保存到 user_data/data/")
