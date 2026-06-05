"""
generate_synthetic.py — 生成 5H 合成订单簿数据用于回测验证。

使用方式
────────
    python hft_maker/backtest/generate_synthetic.py
    → 输出 data/BTC-USDT_synth_5H.npz (180,000 ticks)

模型
────
- 中间价：GBM with realistic BTC volatility (σ=0.5% per tick annualized)
- 价差：均值回复 OU 过程，均值 1-2 bps
- 订单簿：指数衰减量分布，买入/卖出对称
- 噪声：泊松到达率的量变动
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------

DURATION_HOURS = 5
TICK_MS = 100                       # 100ms per tick
NUM_TICKS = DURATION_HOURS * 3600 * 1000 // TICK_MS  # 180,000

INITIAL_PRICE = 50000.0
ANNUAL_VOL = 0.60                   # BTC 年化波动 60%
TICK_YEAR = 365 * 24 * 3600 * 10    # 每年 100ms tick 数
SIGMA_PER_TICK = ANNUAL_VOL / np.sqrt(TICK_YEAR)  # ≈ 0.0000057

SPREAD_MEAN_BPS = 1.5               # 平均价差 1.5 bps
SPREAD_MIN_BPS = 0.5
SPREAD_MAX_BPS = 5.0
SPREAD_OU_THETA = 0.01              # 均值回复速度

DEPTH_LEVELS = 20
BASE_QTY = 1.0                      # 第一档基准量
QTY_DECAY = 0.75                    # 每档量衰减因子

OUTPUT_DIR = Path("hft_maker/data")
OUTPUT_FILE = "BTC-USDT_synth_5H.npz"


# ---------------------------------------------------------------------------
# 生成
# ---------------------------------------------------------------------------


def generate() -> None:
    rng = np.random.RandomState(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Generating {NUM_TICKS:,} ticks ({DURATION_HOURS}H at {TICK_MS}ms) ...")
    t0 = time.perf_counter()

    # ---- 价格路径 (GBM) ----
    log_returns = rng.randn(NUM_TICKS) * SIGMA_PER_TICK
    log_price = np.cumsum(log_returns) + np.log(INITIAL_PRICE)
    mid_prices = np.exp(log_price)

    # ---- 价差路径 (OU 均值回复, bps) ----
    spread_bps = np.zeros(NUM_TICKS)
    spread_bps[0] = SPREAD_MEAN_BPS
    for i in range(1, NUM_TICKS):
        spread_bps[i] = (
            spread_bps[i - 1]
            + SPREAD_OU_THETA * (SPREAD_MEAN_BPS - spread_bps[i - 1])
            + rng.randn() * 0.3
        )
    spread_bps = np.clip(spread_bps, SPREAD_MIN_BPS, SPREAD_MAX_BPS)

    # ---- 构建数组 ----
    timestamp_us = np.arange(NUM_TICKS, dtype=np.int64) * TICK_MS * 1000

    arrays: dict[str, np.ndarray] = {"timestamp": timestamp_us.astype(np.float64)}

    for level in range(DEPTH_LEVELS):
        # 量衰减: base * decay^level + 噪声
        base_qty_level = BASE_QTY * (QTY_DECAY ** level)
        noise_bid = rng.exponential(base_qty_level * 0.3, NUM_TICKS)
        noise_ask = rng.exponential(base_qty_level * 0.3, NUM_TICKS)

        bid_qty = np.maximum(0.001, base_qty_level + noise_bid)
        ask_qty = np.maximum(0.001, base_qty_level + noise_ask)

        # 价格偏移: 随 level 递增的价差累积 + 扰动
        half_spread_price = mid_prices * spread_bps / 10000.0 / 2.0
        level_offset = half_spread_price * (1 + level * 0.8)

        bid_px = mid_prices - level_offset + rng.randn(NUM_TICKS) * 0.5
        ask_px = mid_prices + level_offset + rng.randn(NUM_TICKS) * 0.5

        # 确保 bid < mid < ask 且 bid 不高于 mid，ask 不低于 mid
        bid_px = np.minimum(bid_px, mid_prices - 0.05)
        ask_px = np.maximum(ask_px, mid_prices + 0.05)

        arrays[f"bid_px_{level:02d}"] = bid_px.astype(np.float64)
        arrays[f"bid_sz_{level:02d}"] = bid_qty.astype(np.float64)
        arrays[f"ask_px_{level:02d}"] = ask_px.astype(np.float64)
        arrays[f"ask_sz_{level:02d}"] = ask_qty.astype(np.float64)

    # ---- 保存 ----
    output_path = OUTPUT_DIR / OUTPUT_FILE
    np.savez_compressed(output_path, **arrays)

    elapsed = time.perf_counter() - t0
    size_mb = output_path.stat().st_size / 1_048_576
    print(f"Done in {elapsed:.1f}s → {output_path} ({size_mb:.1f} MB)")
    print(f"  Ticks:     {NUM_TICKS:,}")
    print(f"  Price:     {INITIAL_PRICE} → {mid_prices[-1]:.2f}")
    print(f"  Spread:    {spread_bps.mean():.1f} bps avg")
    print(f"  Vol (ann): {float(np.std(log_returns) * np.sqrt(TICK_YEAR)):.1%}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    generate()
