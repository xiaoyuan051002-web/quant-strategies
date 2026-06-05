"""
core/avellaneda_stoikov.py — Avellaneda-Stoikov 最优做市模型

基于 Avellaneda & Stoikov (2008) "High-frequency trading in a limit order book"
实现 reservation price + optimal spread 的闭式解。

核心公式：
  reservation = mid - q * gamma * sigma^2 * tau
  spread = gamma * sigma^2 * tau + (2/kappa) * ln(1 + kappa/gamma)

参数：
  gamma  — 风险厌恶系数 (越高→越激进去库存)
  sigma  — 波动率
  kappa  — 订单到达强度 (Poisson lambda)
  tau    — 时间范围 (无限远取近似)
"""

from __future__ import annotations

import math
from collections import deque


class AvellanedaStoikov:
    """A-S 最优报价模型。"""

    def __init__(
        self,
        gamma: float = 0.15,       # 风险厌恶 (越大越怕库存)
        kappa: float = 0.5,        # 订单到达率 (每秒)
        tau: float = 60.0,         # 时间范围 (秒)
        contract_size: float = 0.001,  # 合约面值
        min_spread_bps: float = 0.5,   # 最小价差
        max_spread_bps: float = 20.0,  # 最大价差
    ):
        self.gamma = gamma
        self.kappa = kappa
        self.tau = tau
        self.contract_size = contract_size
        self.min_spread_bps = min_spread_bps
        self.max_spread_bps = max_spread_bps

        # 自适应参数
        self._fill_times: deque[float] = deque(maxlen=20)
        self._last_fill_ts: float = 0.0
        self._volatility: float = 0.0001  # 初始 1 bps vol

    # ── 报价计算 ──────────────────────────────────────────

    def compute_quotes(
        self,
        mid_price: float,
        position: float,        # 合约张数
        volatility: float | None = None,
    ) -> tuple[float, float, float]:
        """
        返回 (bid, ask, reservation_price)。

        position > 0 = 多头 → reservation 偏低 → bid/ask 偏低 → 倾向卖出
        position < 0 = 空头 → reservation 偏高 → bid/ask 偏高 → 倾向买入
        """
        if volatility is not None:
            self._volatility = max(volatility, 1e-8)

        sigma = self._volatility
        # position in BTC (contracts * contract_size)
        pos_btc = position * self.contract_size

        # ── Reservation price ──
        # r = s - q * gamma * sigma^2 * tau
        reservation = mid_price - pos_btc * self.gamma * sigma**2 * self.tau

        # ── Optimal spread ──
        # 更新时间范围估计
        tau_eff = self._estimate_tau()
        gamma_sigma2 = self.gamma * sigma**2 * tau_eff

        # spread (绝对值)
        if self.kappa > 0 and self.gamma > 0:
            k_over_g = self.kappa / self.gamma
            spread_abs = gamma_sigma2 + (2.0 / self.kappa) * math.log(1.0 + k_over_g)
        else:
            spread_abs = gamma_sigma2 + 0.001 * mid_price

        # 限制价差范围
        spread_bps = spread_abs / mid_price * 10000
        spread_bps = max(self.min_spread_bps, min(self.max_spread_bps, spread_bps))

        half_spread = mid_price * spread_bps / 10000.0 / 2.0

        bid = reservation - half_spread
        ask = reservation + half_spread

        return (bid, ask, reservation)

    def on_fill(self) -> None:
        """记录成交，更新订单到达率估计。"""
        import time
        now = time.monotonic()
        if self._last_fill_ts > 0:
            interval = now - self._last_fill_ts
            if interval > 0 and interval < 3600:
                self._fill_times.append(interval)
        self._last_fill_ts = now

        # 更新 kappa 估计 = 1 / 平均成交间隔
        if len(self._fill_times) >= 3:
            avg_interval = sum(self._fill_times) / len(self._fill_times)
            if avg_interval > 0:
                self.kappa = 0.7 * self.kappa + 0.3 * (1.0 / avg_interval)

    def _estimate_tau(self) -> float:
        """根据最近成交频率动态调整 tau。"""
        if len(self._fill_times) >= 3:
            avg_interval = sum(self._fill_times) / len(self._fill_times)
            # 成交越快 → tau 越小 → 库存压力越小（持仓时间短）
            return min(self.tau, avg_interval * 10.0)
        return self.tau
