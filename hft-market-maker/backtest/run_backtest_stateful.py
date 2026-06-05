"""
run_backtest_stateful.py — 混合回测：向量化因子 + 逐 tick 状态机。

三层单边行情防御（基于学术文献）：
  L0 — 状态检测：波动率分位数 + 趋势斜率 → 湍流/过渡/稳定
  L1 — 非线性 Skew：库存偏离越大，偏移平方级放大 (Barzykin 2025)
  L2 — 不对称 Spread：过渡态中逆势侧加宽
  L3 — To-Quote-or-Not：湍流态直接停挂 (Wang 2023)

速度：180k ticks ≈ 0.5-1s
"""

from __future__ import annotations

import argparse
import math
import time
from collections import deque
from pathlib import Path

import numpy as np

import sys

_src = Path(__file__).resolve().parent.parent
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from config import cfg

# ---------------------------------------------------------------------------
# 手续费
# ---------------------------------------------------------------------------

MAKER_FEE = 0.0002   # 挂单成交费率 0.02%
TAKER_FEE = 0.0005   # 吃单成交费率 0.05%

# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------

REGIME_WINDOW = 300         # 状态检测窗口 (ticks), 300 ticks = 30s
VOL_PERCENTILE_HIGH = 90    # 湍流阈值：波动率超过此分位数（收严，少停）
VOL_PERCENTILE_MID = 70     # 过渡阈值
TREND_SLOPE_THRESHOLD = 2e-6  # 趋势斜率绝对值阈值（收严）
SKEW_POWER = 2.0            # L1: 非线性 skew 指数（2=平方）
SKEW_BOOST = 1.5            # L1: 过渡态额外倍率
SPREAD_ASYMMETRY = 1.5      # L2: 逆势侧 spread 倍率（降低）
SPREAD_TIGHTEN = 0.7        # L2: 顺势侧 spread 收紧系数（放宽）

# 状态枚举
REGIME_STABLE = 0
REGIME_TRANSITION = 1
REGIME_TURBULENT = 2


# ---------------------------------------------------------------------------
# Phase 1 — 向量化因子预计算（无状态）
# ---------------------------------------------------------------------------


def precompute_vectors(data: np.lib.npyio.NpzFile) -> dict:
    """一次性计算所有无状态的因子序列。"""
    N = len(data["timestamp"])
    depth = min(20, cfg.obi_depth)
    window = cfg.window_size
    half = window // 2
    rw = REGIME_WINDOW

    # 盘口
    ts = data["timestamp"].astype(np.float64) / 1e6
    bid_px_arr = np.column_stack([data[f"bid_px_{i:02d}"] for i in range(depth)])
    bid_sz_arr = np.column_stack([data[f"bid_sz_{i:02d}"] for i in range(depth)])
    ask_px_arr = np.column_stack([data[f"ask_px_{i:02d}"] for i in range(depth)])
    ask_sz_arr = np.column_stack([data[f"ask_sz_{i:02d}"] for i in range(depth)])

    best_bid = bid_px_arr[:, 0]
    best_ask = ask_px_arr[:, 0]
    mid_price = (best_bid + best_ask) / 2.0

    # OBI
    bid_vol = np.sum(bid_sz_arr, axis=1)
    ask_vol = np.sum(ask_sz_arr, axis=1)
    denom = bid_vol + ask_vol
    denom[denom == 0] = 1e-12
    obi_raw = (bid_vol - ask_vol) / denom

    # OBI 平滑 (cumsum 滚动均值)
    obi_cumsum = np.cumsum(np.insert(obi_raw, 0, 0))
    obi_smooth = np.full(N, np.nan, dtype=np.float64)
    for i in range(window - 1, N):
        obi_smooth[i] = (obi_cumsum[i + 1] - obi_cumsum[i - window + 1]) / window
    for i in range(half, window - 1):
        obi_smooth[i] = (obi_cumsum[i + 1] - obi_cumsum[0]) / (i + 1)
    if half > 0 and not np.isnan(obi_smooth[half]):
        obi_smooth[:half] = obi_smooth[half]

    # microprice
    bid_vol1 = bid_sz_arr[:, 0]
    ask_vol1 = ask_sz_arr[:, 0]
    denom_mp = bid_vol1 + ask_vol1
    denom_mp[denom_mp == 0] = 1e-12
    microprice = (ask_vol1 * best_bid + bid_vol1 * best_ask) / denom_mp
    base_price = np.where(microprice > 0, microprice, mid_price)

    # ── 状态检测特征 ──
    # 对数收益率
    log_ret = np.diff(np.log(np.maximum(mid_price, 1e-8)))
    log_ret = np.insert(log_ret, 0, 0.0)

    # 波动率：rw 窗口滚动 std（cumsum 向量化 O(N)）
    ret_sq_cumsum = np.cumsum(np.insert(log_ret ** 2, 0, 0.0))
    rolling_vol = np.full(N, np.nan, dtype=np.float64)
    for i in range(rw, N):
        rolling_vol[i] = np.sqrt((ret_sq_cumsum[i + 1] - ret_sq_cumsum[i - rw + 1]) / rw)
    for i in range(1, min(rw, N)):
        rolling_vol[i] = np.sqrt(ret_sq_cumsum[i + 1] / (i + 1))

    # 趋势斜率：用 convolution 向量化 O(N) 替代逐窗回归
    # slope = (n*sum(xy) - sum(x)*sum(y)) / (n*sum(x^2) - sum(x)^2)
    x = np.arange(rw, dtype=np.float64)
    sx = x.sum()
    sx2 = (x ** 2).sum()
    denom_slope = rw * sx2 - sx ** 2
    # sum_y via cumsum of mid_price
    mp_cumsum = np.cumsum(np.insert(mid_price, 0, 0.0))
    # sum_xy via cumsum of x * mid_price (convolution approach)
    # Actually, use np.convolve for sum_y and use cumsum trick for sum_xy
    # sum_y[i] = cumsum[i+1] - cumsum[i-rw+1]
    sum_y = np.zeros(N, dtype=np.float64)
    sum_y[rw-1:] = mp_cumsum[rw:] - mp_cumsum[:N-rw+1]
    # sum_xy: convolve mid_price with reversed x
    sum_xy = np.convolve(mid_price, x[::-1], mode='valid')
    sum_xy_full = np.zeros(N, dtype=np.float64)
    sum_xy_full[rw-1:] = sum_xy
    # slope
    trend_slope = np.zeros(N, dtype=np.float64)
    valid_mask = np.zeros(N, dtype=bool)
    valid_mask[rw-1:] = True
    numerator = rw * sum_xy_full - sx * sum_y
    trend_slope[valid_mask] = numerator[valid_mask] / denom_slope
    # 归一化到价格
    mean_price = sum_y / rw
    mean_price[mean_price == 0] = 1e-8
    trend_slope[valid_mask] /= mean_price[valid_mask]
    # 前 rw-1 个用部分窗口
    for i in range(1, min(rw, N)):
        y = mid_price[:i+1]
        xi = np.arange(len(y), dtype=np.float64)
        sxi = xi.sum()
        sxi2 = (xi**2).sum()
        d = len(y)*sxi2 - sxi**2
        if d > 0 and y.mean() != 0:
            trend_slope[i] = (len(y)*np.dot(xi, y) - sxi*y.sum()) / d / y.mean()

    # 波动率分位数（向量化：用 searchsorted 替代逐 tick 扫描）
    vol_valid = rolling_vol[~np.isnan(rolling_vol)]
    vol_sorted = np.sort(vol_valid)
    n_vol = len(vol_valid)
    vol_percentile = np.full(N, 50.0, dtype=np.float64)
    valid_idx = ~np.isnan(rolling_vol)
    vol_percentile[valid_idx] = np.searchsorted(vol_sorted, rolling_vol[valid_idx]) / n_vol * 100.0

    # 状态分类（向量化）
    regime = np.full(N, REGIME_STABLE, dtype=np.int32)
    is_high_vol = vol_percentile >= VOL_PERCENTILE_HIGH
    is_mid_vol = vol_percentile >= VOL_PERCENTILE_MID
    has_trend = np.abs(trend_slope) > TREND_SLOPE_THRESHOLD
    turbulent_mask = is_high_vol & has_trend
    transition_mask = (is_mid_vol | has_trend) & ~turbulent_mask
    regime[turbulent_mask] = REGIME_TURBULENT
    regime[transition_mask] = REGIME_TRANSITION

    print(f"  Regime distribution: Stable={np.mean(regime==REGIME_STABLE)*100:.0f}%, "
          f"Transition={np.mean(regime==REGIME_TRANSITION)*100:.0f}%, "
          f"Turbulent={np.mean(regime==REGIME_TURBULENT)*100:.1f}%")

    return {
        "N": N,
        "ts": ts,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid_price": mid_price,
        "obi_smooth": obi_smooth,
        "base_price": base_price,
        "regime": regime,
        "trend_slope": trend_slope,
        "bid_px_arr": bid_px_arr,
        "bid_sz_arr": bid_sz_arr,
        "ask_px_arr": ask_px_arr,
        "ask_sz_arr": ask_sz_arr,
    }


# ---------------------------------------------------------------------------
# Phase 2 — 逐 tick 状态机
# ---------------------------------------------------------------------------


class StatefulSim:
    """维护挂单、持仓、现金状态，逐 tick 处理。"""

    def __init__(self, initial_base: float, initial_quote: float):
        self.position = initial_base
        self.cash = initial_quote
        self.initial_equity = 0.0

        self._bid_price: float = 0.0
        self._ask_price: float = 0.0
        self._bid_ts: float = 0.0
        self._ask_ts: float = 0.0
        self._bid_active: bool = False
        self._ask_active: bool = False

        self.trades: list[dict] = []
        self.equity_curve: list[float] = []

        # 统计
        self.ticks_stable: int = 0
        self.ticks_transition: int = 0
        self.ticks_turbulent: int = 0
        self.ticks_stopped: int = 0

    # ── 主入口 ──────────────────────────────────────────────

    def run(self, vec: dict) -> None:
        N = vec["N"]
        tick = cfg.tick_size
        qty = 0.001  # 回测固定每笔 0.001 BTC（与合成数据匹配）

        for i in range(N):
            mid = vec["mid_price"][i]
            if mid <= 0:
                self._record_equity(mid)
                continue

            best_bid_i = vec["best_bid"][i]
            best_ask_i = vec["best_ask"][i]
            ts_i = vec["ts"][i]
            obi_s = vec["obi_smooth"][i]
            base = vec["base_price"][i]
            regime = vec["regime"][i]
            trend_s = vec["trend_slope"][i]

            if np.isnan(obi_s):
                self._record_equity(mid)
                continue

            # 状态计数
            if regime == REGIME_STABLE:
                self.ticks_stable += 1
            elif regime == REGIME_TRANSITION:
                self.ticks_transition += 1
            else:
                self.ticks_turbulent += 1

            # ═══════════════════════════════════════════════════
            # L3 — To-Quote-or-Not (Wang 2023)
            # 湍流态：直接停止挂单，撤掉已有订单
            # ═══════════════════════════════════════════════════
            if regime == REGIME_TURBULENT:
                self.ticks_stopped += 1
                if self._bid_active:
                    self._bid_active = False
                if self._ask_active:
                    self._ask_active = False
                self._record_equity(mid)
                continue

            # ═══════════════════════════════════════════════════
            # L1 — 非线性 Skew (Barzykin 2025)
            # skew = factor * (|deviation| / zone) ^ power * sign
            # ═══════════════════════════════════════════════════
            adjusted_mid = base + cfg.c1 * obi_s * base
            skew = self._compute_nonlinear_skew(mid, regime)
            adjusted_mid -= skew * adjusted_mid

            # ═══════════════════════════════════════════════════
            # L2 — 不对称 Spread（仅过渡态）
            # ═══════════════════════════════════════════════════
            base_spread = max(tick / adjusted_mid, cfg.spread_bps / 10000.0)
            bid_spread = base_spread
            ask_spread = base_spread

            if regime == REGIME_TRANSITION:
                asym = SPREAD_ASYMMETRY
                tight = SPREAD_TIGHTEN
                if trend_s < 0:
                    # 下跌趋势：bid 加宽 / ask 收紧
                    bid_spread = base_spread * asym
                    ask_spread = base_spread * tight
                elif trend_s > 0:
                    # 上涨趋势：ask 加宽 / bid 收紧
                    ask_spread = base_spread * asym
                    bid_spread = base_spread * tight

            raw_bid = adjusted_mid * (1.0 - bid_spread / 2.0)
            raw_ask = adjusted_mid * (1.0 + ask_spread / 2.0)

            bid_p = math.floor(raw_bid / tick) * tick
            ask_p = math.ceil(raw_ask / tick) * tick

            # 盘口保护
            if best_bid_i > 0:
                bid_p = min(bid_p, best_bid_i)
            if best_ask_i > 0:
                ask_p = max(ask_p, best_ask_i)

            # ── 成交检测（含手续费） ──
            # post_only 订单成交通常按 maker 费率
            if self._bid_active:
                prev_ask = vec["best_ask"][i - 1] if i > 0 else best_ask_i
                min_ask = min(best_ask_i, prev_ask)
                if min_ask <= self._bid_price:
                    fill_cost = qty * self._bid_price
                    fee = fill_cost * MAKER_FEE
                    self.position += qty
                    self.cash -= fill_cost + fee
                    self._bid_active = False
                    self.trades.append({
                        "side": "buy", "px": self._bid_price, "qty": qty, "ts": ts_i,
                        "fee": fee,
                    })

            if self._ask_active:
                prev_bid = vec["best_bid"][i - 1] if i > 0 else best_bid_i
                max_bid = max(best_bid_i, prev_bid)
                if max_bid >= self._ask_price:
                    fill_revenue = qty * self._ask_price
                    fee = fill_revenue * MAKER_FEE
                    self.position -= qty
                    self.cash += fill_revenue - fee
                    self._ask_active = False
                    self.trades.append({
                        "side": "sell", "px": self._ask_price, "qty": qty, "ts": ts_i,
                        "fee": fee,
                    })

            # ── TTL 撤单 + 重挂 ──
            need_bid = (
                not self._bid_active
                or ts_i - self._bid_ts > cfg.ttl
                or abs(bid_p - self._bid_price) > cfg.reprice_threshold * tick
            )
            need_ask = (
                not self._ask_active
                or ts_i - self._ask_ts > cfg.ttl
                or abs(ask_p - self._ask_price) > cfg.reprice_threshold * tick
            )

            if need_bid:
                self._bid_active = True
                self._bid_price = bid_p
                self._bid_ts = ts_i

            if need_ask:
                self._ask_active = True
                self._ask_price = ask_p
                self._ask_ts = ts_i

            self._record_equity(mid)

    # ── L1: 非线性 Skew ────────────────────────────────────

    def _compute_nonlinear_skew(self, mid: float, regime: int) -> float:
        """平方级库存偏移：偏离越远，惩罚非线性放大。

        skew > 0 → adjusted_mid 下降 → 压低报价 → 抑制买入/鼓励卖出（减多仓）
        skew < 0 → adjusted_mid 上升 → 抬高报价 → 抑制卖出/鼓励买入（减空仓）
        """
        if mid <= 0:
            return 0.0
        denom_inv = self.position + self.cash / mid
        if denom_inv <= 0:
            return 0.0
        inv_ratio = self.position / denom_inv
        target = 0.5  # 目标中性持仓比例

        deviation = inv_ratio - target  # 正 = 多头偏离
        if abs(deviation) < 0.02:
            return 0.0

        # 非线性：平方放大
        base_factor = cfg.skew_factor
        if regime == REGIME_TRANSITION:
            base_factor *= SKEW_BOOST

        # scale: deviation at which skew = base_factor
        scale = 0.2
        mag = min((abs(deviation) / scale) ** SKEW_POWER, 100.0)  # 封顶防爆
        # skew 方向：多头偏离 → 正 skew → adjusted_mid 下降（抑制买入）
        skew = base_factor * mag * np.sign(deviation)

        # 绝对上限：不超 adjusted_mid 的 1%
        return float(np.clip(skew, -0.01, 0.01))

    # ── 辅助 ──────────────────────────────────────────────

    def _record_equity(self, mid: float) -> None:
        eq = self.position * mid + self.cash
        self.equity_curve.append(eq)

    # ── 绩效 ──────────────────────────────────────────────

    def metrics(self, final_mid: float) -> dict:
        eq_arr = np.array(self.equity_curve, dtype=np.float64)
        if len(eq_arr) < 2:
            return {}

        total_pnl = float(eq_arr[-1] - self.initial_equity)
        returns = np.diff(eq_arr) / (eq_arr[:-1] + 1e-12)
        ann_sharpe = (
            float(np.mean(returns) / np.std(returns) * math.sqrt(365 * 24 * 36000))
            if np.std(returns) > 0 else 0.0
        )
        peak = np.maximum.accumulate(eq_arr)
        dd = (eq_arr - peak) / peak
        max_dd = float(abs(np.min(dd))) * 100

        n_trades = len(self.trades)
        buy_qty = sum(t["qty"] for t in self.trades if t["side"] == "buy")
        sell_qty = sum(t["qty"] for t in self.trades if t["side"] == "sell")
        avg_pnl = total_pnl / max(n_trades, 1)
        total_fees = sum(t.get("fee", 0.0) for t in self.trades)

        return {
            "total_pnl": total_pnl,
            "sharpe": ann_sharpe,
            "max_drawdown_pct": max_dd,
            "total_trades": n_trades,
            "total_volume": buy_qty + sell_qty,
            "avg_trade_pnl": avg_pnl,
            "total_fees": total_fees,
            "final_equity": float(eq_arr[-1]),
            "final_position": self.position,
            "buy_trades": int(buy_qty / 0.001) if n_trades > 0 else 0,
            "sell_trades": int(sell_qty / 0.001) if n_trades > 0 else 0,
            "ticks_stable": self.ticks_stable,
            "ticks_transition": self.ticks_transition,
            "ticks_turbulent": self.ticks_turbulent,
            "ticks_stopped": self.ticks_stopped,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def run(data_path: str) -> dict:
    print(f"Loading {data_path} ...")
    data = np.load(data_path)

    t0 = time.perf_counter()
    vec = precompute_vectors(data)
    print(f"  Vectors precomputed: {vec['N']:,} ticks in {time.perf_counter()-t0:.2f}s")

    init_base = 0.0
    init_quote = 5000.0
    mid_init = vec["mid_price"][0]

    sim = StatefulSim(init_base, init_quote)
    sim.initial_equity = init_base * mid_init + init_quote

    t1 = time.perf_counter()
    sim.run(vec)
    loop_time = time.perf_counter() - t1

    metrics = sim.metrics(vec["mid_price"][-1])
    total_time = time.perf_counter() - t0

    total_ticks = metrics["ticks_stable"] + metrics["ticks_transition"] + metrics["ticks_turbulent"]

    print()
    print("=" * 60)
    print("  HFT Market Maker — Regime-Aware Backtest")
    print("=" * 60)
    print(f"  Ticks:              {vec['N']:>12,}")
    print(f"  Precompute:         {total_time - loop_time:>10.2f}s")
    print(f"  Stateful loop:      {loop_time:>10.2f}s  ({vec['N']/loop_time:,.0f} ticks/s)")
    print(f"  ─────────────────────────────────────────────")
    print(f"  Regime — Stable:    {metrics['ticks_stable']:>10,}  ({metrics['ticks_stable']/total_ticks*100:5.1f}%)")
    print(f"  Regime — Transition:{metrics['ticks_transition']:>10,}  ({metrics['ticks_transition']/total_ticks*100:5.1f}%)")
    print(f"  Regime — Turbulent: {metrics['ticks_turbulent']:>10,}  ({metrics['ticks_turbulent']/total_ticks*100:5.1f}%)")
    print(f"  Ticks stopped (L3): {metrics['ticks_stopped']:>10,}")
    print(f"  ─────────────────────────────────────────────")
    print(f"  Total PnL:          {metrics['total_pnl']:>+12.4f}")
    print(f"  Sharpe (ann):       {metrics['sharpe']:>12.2f}")
    print(f"  Max Drawdown:       {metrics['max_drawdown_pct']:>11.2f}%")
    print(f"  Total Trades:       {metrics['total_trades']:>12d}")
    print(f"  Buy / Sell:         {metrics['buy_trades']:>8d} / {metrics['sell_trades']:<8d}")
    print(f"  Total Volume:       {metrics['total_volume']:>12.4f}")
    print(f"  Avg Trade PnL:      {metrics['avg_trade_pnl']:>12.6f}")
    print(f"  Total Fees:         {metrics['total_fees']:>12.4f}  (maker {MAKER_FEE*100:.2f}%)")
    print(f"  Final Equity:       {metrics['final_equity']:>12.2f}")
    print(f"  Final Position:     {metrics['final_position']:>12.4f}")
    print(f"  Mid price:          {vec['mid_price'][0]:.1f} → {vec['mid_price'][-1]:.1f}")
    print("=" * 60)
    print()

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="hft_maker/data/BTC-USDT_synth_5H.npz")
    args = parser.parse_args()
    run(args.data)
