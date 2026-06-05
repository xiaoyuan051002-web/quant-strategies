"""
Layer 4 — ExecutionAgent：定时器驱动的 OKX 订单生命周期管理。

按 refresh_interval 周期轮询 quote_queue 最新值，经过盘口保护、
撤单判断后向 OKX 下/撤单（post_only）；所有操作记录为 OrderEvent。
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from typing import Any

from okx.Account import AccountAPI
from okx.Trade import TradeAPI

from config import cfg
from core.bus import Bus
from core.metrics import MetricsStore
from core.models import OrderEvent, Quote
from core.position_manager import PositionManager, ExitSignal

logger = logging.getLogger(__name__)

# OKX 错误码（字符串）
ERR_ORDER_NOT_FOUND = "51000"       # 订单不存在
ERR_ORDER_ALREADY_CANCELLED = "51400"
ERR_INSUFFICIENT_BALANCE = "51008"  # 余额不足（卖 BTC 时无持仓）

# 手续费
MAKER_FEE = 0.0002   # 挂单成交 0.02%
TAKER_FEE = 0.0005   # 市价吃单 0.05%


# ---------------------------------------------------------------------------
# ExecutionAgent
# ---------------------------------------------------------------------------

class ExecutionAgent:
    """订单执行层 — OKX 版本，post_only 限价单 + 定时轮询。

    设计要点
    ────────
    - 定时器驱动，每 cfg.refresh_interval 秒一轮
    - 清空 quote_queue，只取最后一条报价
    - 盘口保护：bid ≤ latest_best_bid，ask ≥ latest_best_ask
    - 撤单条件（任一满足即重挂）：无挂单 / 超 ttl / 价格偏离 > reprice_threshold ticks
    - 下单固定：ordType=post_only, tdMode=cash
    - 错误码 51000 / 51400 静默跳过
    """

    def __init__(self, bus: Bus, data_agent: Any = None) -> None:
        self.bus = bus
        self.data_agent = data_agent

        # 多级挂单  {"bid_0": {ordId, price, ts, qty}, "bid_1": ..., "ask_0": ...}
        self._orders: dict[str, dict[str, str | float]] = {}
        self._num_levels = getattr(cfg, "quote_levels", 5)
        for lv in range(self._num_levels):
            self._orders[f"bid_{lv}"] = {"ordId": "", "price": 0.0, "ts": 0.0, "qty": 0.0}
            self._orders[f"ask_{lv}"] = {"ordId": "", "price": 0.0, "ts": 0.0, "qty": 0.0}

        self._trade_api: TradeAPI | None = None
        self._account_api: AccountAPI | None = None
        self._metrics = MetricsStore.instance()

        # 多层退出引擎
        self._pm = PositionManager(
            tp_usdt=getattr(cfg, "take_profit_per_order", 0.05),
            trail_pct=0.0003,
            max_hold_sec=30.0,
            obi_reversal=0.04,
            contract_size=1.0,       # 现货：持仓单位即 BTC
            max_position=0.01,       # 最多 0.01 BTC
        )
        self._tp_triggered: bool = False
        self._obi_smooth: float = 0.0  # 供信号反转退出使用

    # ------------------------------------------------------------------
    # 入口
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """创建 TradeAPI → 进入定时主循环。"""
        api_key = os.environ.get("OKX_API_KEY", "")
        api_secret = os.environ.get("OKX_API_SECRET", "")
        passphrase = os.environ.get("OKX_PASSPHRASE", "")

        if not api_key or not api_secret or not passphrase:
            logger.error(
                "OKX_API_KEY / OKX_API_SECRET / OKX_PASSPHRASE not set"
            )
            return

        flag = "1" if cfg.use_demo else "0"
        self._trade_api = TradeAPI(api_key, api_secret, passphrase, flag=flag)
        self._account_api = AccountAPI(api_key, api_secret, passphrase, flag=flag)

        logger.info(
            "ExecutionAgent starting — symbol=%s  demo=%s  mode=spot  "
            "refresh=%.1fs  ttl=%.1fs  size=%.4f",
            cfg.symbol, cfg.use_demo,
            cfg.refresh_interval, cfg.ttl, cfg.order_size,
        )

        # 启动成交监听 + 止盈监控 + 仓位轮询协程
        asyncio.create_task(self._listen_fills())
        asyncio.create_task(self._monitor_take_profit())
        asyncio.create_task(self._poll_positions())

        _max_retries = 3
        for _attempt in range(1, _max_retries + 1):
            try:
                while True:
                    await asyncio.sleep(cfg.refresh_interval)
                    await self._tick()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception(
                    "ExecutionAgent crashed (attempt %d/%d)", _attempt, _max_retries
                )
                if _attempt < _max_retries:
                    await asyncio.sleep(1)
                else:
                    logger.error(
                        "ExecutionAgent failed after %d attempts — giving up",
                        _max_retries,
                    )

    # ------------------------------------------------------------------
    # 单轮逻辑
    # ------------------------------------------------------------------

    async def _tick(self) -> None:
        """一轮定时任务：取报价 → 盘口保护 → 逐边撤单/挂单。"""
        quote = self._drain_latest_quote()
        if quote is None:
            logger.debug("No quote available — skip this tick")
            return

        best_bid = self._get_best_bid()
        best_ask = self._get_best_ask()

        bid_price = min(quote.bid_price, best_bid) if best_bid > 0 else quote.bid_price
        ask_price = max(quote.ask_price, best_ask) if best_ask > 0 else quote.ask_price

        if best_bid > 0 and quote.bid_price > best_bid:
            logger.debug("Bid capped: %.4f → %.4f", quote.bid_price, bid_price)
        if best_ask > 0 and quote.ask_price < best_ask:
            logger.debug("Ask floored: %.4f → %.4f", quote.ask_price, ask_price)

        now = time.monotonic()

        # ── 多级挂单 ──
        step_bps = getattr(cfg, "level_spread_step", 1.0)
        size_mult = getattr(cfg, "level_size_mult", 1.5)
        mid = (best_bid + best_ask) / 2 if best_bid > 0 and best_ask > 0 else quote.fair_price

        for lv in range(self._num_levels):
            # 每档价差递增，数量递增
            extra_spread = mid * step_bps / 10000.0 * lv
            lv_qty = cfg.order_size * (size_mult ** lv)

            # 限仓检查
            max_pos = self._pm.max_position
            bid_key = f"bid_{lv}"
            ask_key = f"ask_{lv}"

            bid_p = math.floor((bid_price - extra_spread) / cfg.tick_size) * cfg.tick_size
            ask_p = math.ceil((ask_price + extra_spread) / cfg.tick_size) * cfg.tick_size

            if bid_p > 0 and self._pm.position < max_pos:
                await self._manage_side(bid_key, bid_p, lv_qty, now)
            if ask_p > 0 and self._pm.position > -max_pos:
                await self._manage_side(ask_key, ask_p, lv_qty, now)

    # ------------------------------------------------------------------
    # 单边订单管理
    # ------------------------------------------------------------------

    async def _manage_side(
        self, side_key: str, price: float, qty: float, now: float
    ) -> None:
        # 仓位上限保护（仅顶层调用检查）
        if not self._needs_replace(side_key, price, now):
            return

        await self._cancel_order(side_key)
        await self._place_order(side_key, price, qty)

    def _needs_replace(self, side_key: str, new_price: float, now: float) -> bool:
        order = self._orders.get(side_key)
        if order is None:
            return False

        if not order["ordId"]:
            return True

        if now - float(order["ts"]) > cfg.ttl:
            logger.debug("%s TTL expired (age=%.1fs)", side_key, now - float(order["ts"]))
            return True

        deviation = abs(new_price - float(order["price"]))
        if deviation > cfg.reprice_threshold * cfg.tick_size:
            return True

        return False

    # ------------------------------------------------------------------
    # OKX 下单 / 撤单
    # ------------------------------------------------------------------

    async def _place_order(self, side_key: str, price: float, qty: float) -> None:
        """向 OKX 发送 post_only 限价单（现货）。"""
        side = "bid" if side_key.startswith("bid") else "ask"
        okx_side = "buy" if side == "bid" else "sell"

        if cfg.dry_run:
            logger.info(
                "[DRY_RUN] Would place %s order: %s %.4f @ %.4f",
                okx_side.upper(),
                cfg.symbol,
                qty,
                price,
            )
            ord_id = f"dry_{side_key}_{int(time.monotonic() * 1000)}"
            now = time.monotonic()
            self._orders[side_key] = {"ordId": ord_id, "price": price, "ts": now, "qty": qty}
            return

        assert self._trade_api is not None

        try:
            result = self._trade_api.place_order(
                instId=cfg.symbol,
                tdMode="cross",     # 现货也用 cross
                side=okx_side,
                ordType="post_only",
                sz=str(qty),
                px=str(price),
            )
        except Exception as e:
            code = str(getattr(e, "code", "")) or str(getattr(e, "status_code", ""))
            if code in (ERR_ORDER_NOT_FOUND, ERR_ORDER_ALREADY_CANCELLED):
                logger.warning(
                    "place_order returned %s for %s @ %.4f — skipping", code, side, price
                )
                return
            raise

        if result.get("code") != "0":
            # 检查是否为余额不足（卖 BTC 但账户 0 持仓），静默跳过
            data = result.get("data", [])
            s_code = data[0].get("sCode", "") if data else ""
            if s_code == ERR_INSUFFICIENT_BALANCE:
                logger.debug("Skip %s order — insufficient balance", side_key)
                return
            logger.error("place_order failed: %s", result)
            return

        ord_id = str(result["data"][0]["ordId"])
        now = time.monotonic()

        self._orders[side_key] = {"ordId": ord_id, "price": price, "ts": now, "qty": qty}

        event = OrderEvent(
            event_type="NEW",
            symbol=cfg.symbol,
            side=okx_side.upper(),
            price=price,
            qty=qty,
            order_id=ord_id,
            timestamp=now,
        )
        logger.info("ORDER %s", event)

        # 更新最优报价到 UI
        best_bid = max(
            (o["price"] for k, o in self._orders.items() if k.startswith("bid_") and o.get("price", 0) > 0),
            default=0.0,
        )
        best_ask = min(
            (o["price"] for k, o in self._orders.items() if k.startswith("ask_") and o.get("price", 0) > 0),
            default=0.0,
        )
        self._metrics.update_quote(best_bid, best_ask, price)

    async def _cancel_order(self, side_key: str) -> None:
        """撤销该边/档现有挂单。"""
        order = self._orders.get(side_key, {})
        ord_id = str(order.get("ordId", ""))
        if not ord_id:
            return

        side = "bid" if side_key.startswith("bid") else "ask"

        if cfg.dry_run:
            self._orders[side_key] = {"ordId": "", "price": 0.0, "ts": 0.0, "qty": 0.0}
            return

        assert self._trade_api is not None

        try:
            result = self._trade_api.cancel_order(
                instId=cfg.symbol,
                ordId=ord_id,
            )
        except Exception as e:
            code = str(getattr(e, "code", "")) or str(getattr(e, "status_code", ""))
            if code in (ERR_ORDER_NOT_FOUND, ERR_ORDER_ALREADY_CANCELLED):
                if code == ERR_ORDER_ALREADY_CANCELLED:
                    fill_px = float(order.get("price", 0))
                    fill_qty = float(order.get("qty", cfg.order_size))
                    if fill_px > 0:
                        logger.info("📈 INFERRED FILL %s @ %.1f (51400)", side.upper(), fill_px)
                        self._pm.on_fill(
                            "buy" if side == "bid" else "sell", fill_px, fill_qty, time.monotonic(),
                        )
            else:
                raise
        else:
            if result.get("code") != "0":
                pass  # 静默

        self._orders[side_key] = {"ordId": "", "price": 0.0, "ts": 0.0, "qty": 0.0}

    # ------------------------------------------------------------------
    # 优雅退出
    # ------------------------------------------------------------------

    # ── 成交监听 ────────────────────────────────────────

    async def _listen_fills(self) -> None:
        """监听 fill_queue，更新 PositionManager。"""
        while True:
            try:
                fill = await asyncio.wait_for(self.bus.fill_queue.get(), timeout=30)
            except asyncio.TimeoutError:
                continue

            side = fill["side"]
            px = fill["px"]
            sz = fill["sz"]

            result = self._pm.on_fill(side, px, sz, fill.get("ts"))
            direction = "LONG" if self._pm.position > 0 else ("SHORT" if self._pm.position < 0 else "FLAT")
            logger.info(
                "📈 FILL %s %s@%.1f | pos=%.0f avg=%.1f pnl=%.3f | %s",
                side.upper(), sz, px,
                self._pm.position, self._pm.entry_price,
                self._pm.total_realized, direction,
            )

            self._metrics.add_trade(side.upper(), px, sz, self._pm.total_realized)

    # ── 多层退出监控 ────────────────────────────────────

    async def _monitor_take_profit(self) -> None:
        """每秒检查 PositionManager 退出信号。"""
        while True:
            await asyncio.sleep(1.0)

            if not self._pm.is_active or self._tp_triggered:
                continue

            mid = self._get_mid_price()
            if mid <= 0:
                continue

            # 读取最新 OBI 供信号反转检测
            obi = self._metrics.obi_smooth

            exit_sig = self._pm.check_exit(mid, obi)

            if exit_sig.should_exit:
                # ── 手续费核算 ──
                pos_btc = abs(self._pm.position)
                close_sz = int(pos_btc * exit_sig.exit_pct)
                if close_sz < 1:
                    close_sz = 1
                close_value = close_sz * mid
                taker_fee = close_value * TAKER_FEE
                gross_pnl = self._pm._unrealized_pnl(mid)
                net_pnl = gross_pnl - taker_fee

                if net_pnl <= 0 and exit_sig.reason not in ("obi_bearish_reversal", "obi_bullish_reversal"):
                    logger.debug(
                        "⏭ Skip exit: net=%.4f (gross=%.4f - fee=%.4f) — negative after fees",
                        net_pnl, gross_pnl, taker_fee,
                    )
                    continue  # 不退出，继续监控

                logger.info(
                    "🚪 EXIT: %s (%.0f%%) | pos=%.4f BTC entry=%.1f mid=%.1f | gross=%.4f fee=%.4f net=%.4f",
                    exit_sig.reason, exit_sig.exit_pct * 100,
                    pos_btc, self._pm.entry_price, mid, gross_pnl, taker_fee, net_pnl,
                )

                # 撤所有挂单
                await self.cancel_all()
                await asyncio.sleep(0.3)

                close_side = "sell" if self._pm.position > 0 else "buy"

                logger.info("🔫 Exit: %s %s BTC @ market", close_side.upper(), close_sz)

                try:
                    result = self._trade_api.place_order(
                        instId=cfg.symbol,
                        tdMode="cross",
                        side=close_side,
                        ordType="market",
                        sz=str(float(close_sz)),
                    )
                    if result.get("code") == "0":
                        logger.info("✅ Exit order placed")
                    else:
                        logger.error("❌ Exit failed: %s", result)
                except Exception as e:
                    logger.error("❌ Exit exception: %s", e)

                # 如果全平了，标记触发
                if exit_sig.exit_pct >= 1.0:
                    self._tp_triggered = True
                    self._pm._reset()
                    logger.info("🏁 Position fully closed. TP triggered.")

    # ── 仓位轮询（兜底：API 直查，不依赖 WebSocket fill） ──

    async def _poll_positions(self) -> None:
        """每 3 秒轮询 OKX 余额（现货），检测 BTC 持仓变化并同步到 PositionManager。"""
        last_btc: float = 0.0
        while True:
            await asyncio.sleep(3.0)
            if self._account_api is None or cfg.dry_run:
                continue

            try:
                result = self._account_api.get_account_balance()
                data = result.get("data", [])
                current_btc = 0.0
                if data:
                    for detail in data[0].get("details", []):
                        if detail.get("ccy") == "BTC":
                            current_btc = float(detail.get("availBal", 0))
                            break

                delta = current_btc - last_btc
                if abs(delta) > 1e-8 and last_btc > 0:
                    side = "buy" if delta > 0 else "sell"
                    mid = self._get_mid_price()
                    logger.info(
                        "🔄 BTC balance: %.6f → %.6f (Δ%+.6f, mid=%.1f)",
                        last_btc, current_btc, delta, mid,
                    )
                    # 更新 PositionManager
                    self._pm.on_fill(side, mid, abs(delta), time.monotonic())
                    self._metrics.add_trade(
                        "BUY" if side == "buy" else "SELL", mid, abs(delta), self._pm.total_realized,
                    )

                if current_btc < 1e-8 and last_btc > 1e-8:
                    self._pm._reset()
                    logger.info("🔄 BTC cleared → PositionManager reset")

                last_btc = current_btc

            except Exception as e:
                logger.debug("Balance poll error: %s", e)

    async def cancel_all(self) -> None:
        """撤销所有级别挂单。"""
        if self._trade_api is None:
            return
        for lv in range(self._num_levels):
            for side in ("bid", "ask"):
                try:
                    await self._cancel_order(f"{side}_{lv}")
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------

    def _drain_latest_quote(self) -> Quote | None:
        latest: Quote | None = None
        try:
            while True:
                latest = self.bus.quote_queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
        return latest

    def _get_best_bid(self) -> float:
        if self.data_agent is not None:
            return float(self.data_agent.latest_best_bid)
        return 0.0

    def _get_best_ask(self) -> float:
        if self.data_agent is not None:
            return float(self.data_agent.latest_best_ask)
        return 0.0

    def _get_mid_price(self) -> float:
        bid = self._get_best_bid()
        ask = self._get_best_ask()
        if bid > 0 and ask > 0:
            return (bid + ask) / 2.0
        return 0.0
