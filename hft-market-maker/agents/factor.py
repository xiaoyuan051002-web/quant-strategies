"""
Layer 2 — FactorAgent：从订单簿计算因子信号（OBI、微价格、中间价）。

消费 orderbook_queue → 产出 FactorSignal → 写入 factor_queue。
"""

import asyncio
import logging
from collections import deque

import numpy as np

from config import cfg
from core.bus import Bus, put_nowait_safe
from core.models import FactorSignal, OrderBook

logger = logging.getLogger(__name__)


class FactorAgent:
    """因子层 — 持续读取 OrderBook，实时计算 OBI / 微价格 / 中间价。

    计算逻辑
    ────────
    OBI_raw     = (bid_vol - ask_vol) / (bid_vol + ask_vol)   取前 obi_depth 档
    OBI_smooth  = numpy.mean(滚动 obi_raw deque)               窗口不足半满 → None
    microprice  = (ask_vol₁ × best_bid + bid_vol₁ × best_ask) / (bid_vol₁ + ask_vol₁)
    mid_price   = (best_bid + best_ask) / 2
    """

    def __init__(self, bus: Bus) -> None:
        self.bus = bus
        self.obi_depth: int = cfg.obi_depth
        self.window_size: int = cfg.window_size

        # OBI 滚动窗口，用于平滑计算
        self._obi_deque: deque[float] = deque(maxlen=self.window_size)

    # ------------------------------------------------------------------
    # 入口
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """主循环：阻塞等待 OrderBook → 计算因子 → 推入总线。"""
        logger.info(
            "FactorAgent starting — obi_depth=%d  window_size=%d",
            self.obi_depth,
            self.window_size,
        )

        _max_retries = 3
        for _attempt in range(1, _max_retries + 1):
            try:
                while True:
                    ob = await self.bus.recv_orderbook()
                    signal = self._compute(ob)
                    if signal is not None:
                        await put_nowait_safe(self.bus.factor_queue, signal)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception(
                    "FactorAgent crashed (attempt %d/%d)", _attempt, _max_retries
                )
                if _attempt < _max_retries:
                    await asyncio.sleep(1)
                else:
                    logger.error(
                        "FactorAgent failed after %d attempts — giving up",
                        _max_retries,
                    )

    # ------------------------------------------------------------------
    # 因子计算
    # ------------------------------------------------------------------

    def _compute(self, ob: OrderBook) -> FactorSignal | None:
        """从单笔 OrderBook 快照计算 FactorSignal。"""
        # ---- OBI raw ----
        bid_vol = sum(qty for _, qty in ob.bid_levels[: self.obi_depth])
        ask_vol = sum(qty for _, qty in ob.ask_levels[: self.obi_depth])

        denom = bid_vol + ask_vol
        if denom == 0.0:
            logger.warning("OBI denominator is zero — skipping (ts=%.3f)", ob.ts)
            return None

        obi_raw = (bid_vol - ask_vol) / denom

        # ---- OBI smooth ----
        self._obi_deque.append(obi_raw)
        half = self.window_size // 2
        obi_smooth: float | None = None
        if len(self._obi_deque) >= half:
            obi_smooth = float(np.mean(self._obi_deque))

        # ---- microprice (仅第一档) ----
        bid_vol1 = ob.bid_levels[0][1] if ob.bid_levels else 0.0
        ask_vol1 = ob.ask_levels[0][1] if ob.ask_levels else 0.0
        denom_mp = bid_vol1 + ask_vol1

        if denom_mp == 0.0:
            microprice = (ob.best_bid + ob.best_ask) / 2.0
        else:
            microprice = (
                ask_vol1 * ob.best_bid + bid_vol1 * ob.best_ask
            ) / denom_mp

        # ---- mid price ----
        mid_price = (ob.best_bid + ob.best_ask) / 2.0

        return FactorSignal(
            ts=ob.ts,
            obi_raw=obi_raw,
            microprice=microprice,
            mid_price=mid_price,
            obi_smooth=obi_smooth,
        )
