"""
Layer 3 — PricingAgent：根据因子信号 + 风控指令生成双边报价。

同时监听 factor_queue 与 risk_queue；产出的 Quote 写入 quote_queue。
"""

import asyncio
import logging
import math
from collections import deque

import numpy as np

from config import cfg
from core.avellaneda_stoikov import AvellanedaStoikov
from core.bus import Bus, put_nowait_safe
from core.metrics import MetricsStore
from core.models import FactorSignal, Quote, RiskStatus

logger = logging.getLogger(__name__)


class PricingAgent:
    """定价层 — 双通道监听，缓存最新风控状态，按需输出报价。

    计算管线
    ────────
    1. base         = microprice（若可用） else mid_price
    2. adjusted_mid = base + c1 × obi_smooth × base
    3. adjusted_mid = adjusted_mid − skew × adjusted_mid
    4. spread       = max(tick_size, adjusted_mid × spread_bps / 10000)
    5. bid / ask    = floor / ceil 到 tick_size 整数倍

    门控条件（任一不满足则跳过本轮）
    ─────────────────────────────────
    - obi_smooth 为 None（窗口数据不足）
    - risk.status != "normal"（风控禁止交易）
    """

    def __init__(self, bus: Bus) -> None:
        self.bus = bus
        self._metrics = MetricsStore.instance()

        # 缓存最新风控状态；未收到时为 None
        self._risk: RiskStatus | None = None

        # ── Avellaneda-Stoikov 最优报价模型 ──
        self._as_model = AvellanedaStoikov(
            gamma=0.15,        # 风险厌恶（可调）
            kappa=0.5,         # 订单到达率初始估计
            tau=60.0,          # 时间范围
            contract_size=0.001,
            min_spread_bps=0.5,
            max_spread_bps=20.0,
        )

        # ── 动态价差状态 ──
        self._mid_history: deque[float] = deque(maxlen=50)  # 用于波动率计算
        self._obi_history: deque[float] = deque(maxlen=20)   # 短期 OBI 动量
        self._last_obi: float = 0.0

    # ------------------------------------------------------------------
    # 入口
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """启动两个并发协程：定价主循环 + 风控监听。"""
        logger.info(
            "PricingAgent starting — spread_bps=%.1f  tick_size=%.4f  c1=%.6f",
            cfg.spread_bps,
            cfg.tick_size,
            cfg.c1,
        )

        _max_retries = 3
        for _attempt in range(1, _max_retries + 1):
            try:
                await asyncio.gather(
                    self._read_factors(),
                    self._read_risk(),
                )
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception(
                    "PricingAgent crashed (attempt %d/%d)", _attempt, _max_retries
                )
                if _attempt < _max_retries:
                    await asyncio.sleep(1)
                else:
                    logger.error(
                        "PricingAgent failed after %d attempts — giving up",
                        _max_retries,
                    )

    # ------------------------------------------------------------------
    # 风控监听（独立协程，更新缓存）
    # ------------------------------------------------------------------

    async def _read_risk(self) -> None:
        """持续读取 risk_queue，更新本地缓存。"""
        while True:
            risk: RiskStatus = await self.bus.recv_risk()
            self._risk = risk
            logger.debug(
                "Risk updated — status=%s  skew=%.6f  drawdown=%.4f%%",
                risk.status,
                risk.skew_signal,
                risk.current_drawdown * 100,
            )

    # ------------------------------------------------------------------
    # 定价主循环
    # ------------------------------------------------------------------

    async def _read_factors(self) -> None:
        """持续读取 factor_queue，计算报价并推入 quote_queue。"""
        while True:
            factor: FactorSignal = await self.bus.recv_factor()
            quote = self._compute_quote(factor)
            if quote is not None:
                await put_nowait_safe(self.bus.quote_queue, quote)
                # 写入 UI 指标
                self._metrics.update_quote(quote.bid_price, quote.ask_price, quote.fair_price)
                self._metrics.update_mid_price(factor.mid_price)
                self._metrics.update_factor(
                    factor.obi_smooth if factor.obi_smooth is not None else 0.0
                )

    # ------------------------------------------------------------------
    # 报价计算
    # ------------------------------------------------------------------

    def _compute_quote(self, factor: FactorSignal) -> Quote | None:
        """根据因子信号 + 缓存风控状态生成双边报价；不满足门控条件返回 None。"""
        risk = self._risk  # 可能为 None

        # ── 门控 1：obi_smooth 必须可用 ──
        if factor.obi_smooth is None:
            logger.debug("obi_smooth is None — insufficient window data, skip")
            return None

        # ── 门控 2：风控状态必须为 normal ──
        status = risk.status if risk else "normal"
        if status != "normal":
            logger.info("Risk status=%s — gate closed, skip quote", status)
            return None

        # ── Step 1: base ──
        base = factor.microprice if factor.microprice else factor.mid_price

        # ── Step 2: adjusted_mid = base + c1 × obi_smooth × base ──
        adjusted_mid = base + cfg.c1 * factor.obi_smooth * base

        # ── Step 3: skew ──
        skew = risk.skew_signal if risk else 0.0
        adjusted_mid = adjusted_mid - skew * adjusted_mid

        # ── Step 4: 动态价差 ──
        # 4a. 基础价差
        base_spread = max(cfg.tick_size / adjusted_mid, cfg.spread_bps / 10000.0)

        # 4b. 波动率调整：高波加宽，低波收窄
        self._mid_history.append(factor.mid_price)
        vol_spread_mult = 1.0
        if len(self._mid_history) >= 10:
            prices = np.array(self._mid_history, dtype=np.float64)
            returns = np.abs(np.diff(prices) / prices[:-1])
            realized_vol = float(np.mean(returns)) if len(returns) > 0 else 0.0
            # 波动率越高，价差越大（vol*500 映射：0.01% vol → 1.05x, 0.1% vol → 1.5x）
            vol_spread_mult = 1.0 + realized_vol * 500.0

        # 4c. 库存不对称：偏离中性时，不利方向加宽
        inv_ratio = risk.inventory_ratio if risk else 0.5
        bid_mult = 0.5 + inv_ratio       # 库存高→bid窄（倾向卖），库存低→bid宽
        ask_mult = 1.5 - inv_ratio       # 库存低→ask窄（倾向买），库存高→ask宽
        bid_mult = max(0.3, min(2.0, bid_mult))
        ask_mult = max(0.3, min(2.0, ask_mult))

        # 4d. OBI 动量：短期 OBI 加速时间向调整
        self._obi_history.append(factor.obi_raw)
        obi_momentum = 0.0
        if len(self._obi_history) >= 5:
            obi_momentum = float(np.mean(list(self._obi_history)[-5:]) - np.mean(list(self._obi_history)))
        # OBI 上升（买压）→ ask 稍宽（不想卖），bid 稍窄（欢迎买）
        if obi_momentum > 0.02:
            bid_mult *= 0.9
            ask_mult *= 1.1
        elif obi_momentum < -0.02:
            bid_mult *= 1.1
            ask_mult *= 0.9

        # 最终价差
        spread_ratio = base_spread * vol_spread_mult
        bid_spread = spread_ratio * bid_mult
        ask_spread = spread_ratio * ask_mult

        raw_bid = adjusted_mid * (1.0 - bid_spread / 2.0)
        raw_ask = adjusted_mid * (1.0 + ask_spread / 2.0)

        # ── Step 5: tick-size alignment ──
        tick = cfg.tick_size
        bid_price = math.floor(raw_bid / tick) * tick
        ask_price = math.ceil(raw_ask / tick) * tick

        # 消除浮点噪声
        decimals = max(0, -math.floor(math.log10(tick))) if tick > 0 else 8
        bid_price = round(bid_price, decimals)
        ask_price = round(ask_price, decimals)
        fair_price = round(adjusted_mid, decimals)

        return Quote(
            symbol=cfg.symbol,
            bid_price=bid_price,
            ask_price=ask_price,
            bid_qty=cfg.order_size,
            ask_qty=cfg.order_size,
            fair_price=fair_price,
            timestamp=factor.ts,
        )
