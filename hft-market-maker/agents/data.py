"""
Layer 1 — DataAgent：OKX WebSocket 接收订单簿 + Ticker 数据。

订阅 books (L2 200档) + tickers 两个 public channel；
维护本地订单簿，每次更新构造 OrderBook 推入总线。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from typing import Any

import websockets
from websockets.asyncio.client import ClientConnection

from config import cfg
from core.bus import Bus, put_nowait_safe
from core.models import OrderBook

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

OKX_WS_PUBLIC = "wss://ws.okx.com:8443/ws/v5/public"
MAX_BOOK_LEVELS = 20           # 取前 20 档
BACKOFF_CAP = 30.0             # 重连退避上限 (秒)
DATA_TIMEOUT = 5.0             # 无数据告警阈值 (秒)
EPSILON = 1e-10                # 价格比较容差


# ---------------------------------------------------------------------------
# DataAgent
# ---------------------------------------------------------------------------

class DataAgent:
    """对接 OKX Public WebSocket，推送 OrderBook 快照到 orderbook_queue。

    订阅流
    ──────
    - books     L2 订单簿（200 档 snapshot + incremental updates）
    - tickers   最优价实时推送（辅助心跳）

    特性
    ────
    - 本地维护完整订单簿，合并 snapshot + update
    - 取前 20 档构造 OrderBook → bus + 缓冲区
    - deque(maxlen=500) 快照缓冲区
    - 断开自动重连，指数退避 1→2→4→8→16→30s 上限
    - 连续 5 秒无数据则告警
    """

    def __init__(self, bus: Bus, symbol: str | None = None) -> None:
        self.bus = bus
        self.symbol = symbol or cfg.symbol

        # 本地订单簿
        self._bids: list[tuple[float, float]] = []
        self._asks: list[tuple[float, float]] = []

        # 快照缓冲区
        self.snapshot_buffer: deque[OrderBook] = deque(maxlen=500)

        # 心跳
        self._last_data_ts: float = time.monotonic()
        self._running: bool = False

    # ------------------------------------------------------------------
    # 盘口快照（供执行层 / 风控层读取）
    # ------------------------------------------------------------------

    @property
    def latest_best_bid(self) -> float:
        if self._bids:
            return self._bids[0][0]
        return 0.0

    @property
    def latest_best_ask(self) -> float:
        if self._asks:
            return self._asks[0][0]
        return 0.0

    # ------------------------------------------------------------------
    # 入口
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """连接 OKX WebSocket → 订阅 → 进入消息循环 + 看门狗。"""
        self._running = True
        self._last_data_ts = time.monotonic()

        logger.info(
            "DataAgent starting — OKX public ws=%s symbol=%s",
            OKX_WS_PUBLIC,
            self.symbol,
        )

        _max_retries = 3
        for _attempt in range(1, _max_retries + 1):
            try:
                await asyncio.gather(
                    self._ws_loop(),
                    self._watchdog(),
                )
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception(
                    "DataAgent crashed (attempt %d/%d)", _attempt, _max_retries
                )
                if _attempt < _max_retries:
                    self._running = True
                    await asyncio.sleep(1)
                else:
                    logger.error(
                        "DataAgent failed after %d attempts — giving up",
                        _max_retries,
                    )

    async def stop(self) -> None:
        """优雅关闭。"""
        self._running = False

    # ------------------------------------------------------------------
    # WebSocket 主循环（含重连）
    # ------------------------------------------------------------------

    async def _ws_loop(self) -> None:
        """连接 + 订阅 + 读取消息；断开自动重连。"""
        backoff = 1.0

        while self._running:
            try:
                async with websockets.connect(OKX_WS_PUBLIC) as ws:
                    logger.info("Connected to OKX WebSocket")
                    await self._subscribe(ws)
                    backoff = 1.0
                    await self._read_loop(ws)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception(
                    "WebSocket disconnected — reconnecting in %.1fs", backoff
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, BACKOFF_CAP)

    async def _subscribe(self, ws: ClientConnection) -> None:
        """发送订阅请求：books + tickers。"""
        sub = {
            "op": "subscribe",
            "args": [
                {"channel": "books", "instId": self.symbol},
                {"channel": "tickers", "instId": self.symbol},
                {"channel": "orders", "instId": self.symbol, "instType": "SPOT"},
            ],
        }
        await ws.send(json.dumps(sub))
        logger.info(
            "Subscribed — books:%s  tickers:%s", self.symbol, self.symbol
        )

    async def _read_loop(self, ws: ClientConnection) -> None:
        """持续读取消息，按 channel 分发处理。"""
        async for raw in ws:
            try:
                msg: dict[str, Any] = json.loads(raw)
            except json.JSONDecodeError:
                logger.warning("Invalid JSON from WebSocket: %s", raw[:200])
                continue

            # 忽略订阅确认 / 心跳等非数据消息
            if "arg" not in msg or "data" not in msg:
                continue

            channel = msg["arg"].get("channel", "")
            if channel == "books":
                self._handle_books(msg)
            elif channel == "tickers":
                self._last_data_ts = time.monotonic()
            elif channel == "orders":
                self._handle_orders(msg)

    # ------------------------------------------------------------------
    # books 消息处理
    # ------------------------------------------------------------------

    def _handle_orders(self, msg: dict[str, Any]) -> None:
        """处理订单状态推送（成交/撤单等）。"""
        data = msg.get("data", [])
        if not data:
            return
        for order in data:
            state = order.get("state", "")
            if state == "filled":
                side = order.get("side", "")  # buy/sell
                px = float(order.get("fillPx", 0))
                sz = float(order.get("fillSz", 0))
                ord_id = order.get("ordId", "")
                logger.info("📈 FILL %s %s %s@%s id=%s", side.upper(), sz, px, ord_id[:8])
                # 推入总线供 ExecutionAgent 处理
                asyncio.ensure_future(
                    put_nowait_safe(self.bus.fill_queue, {
                        "side": side, "px": px, "sz": sz, "ordId": ord_id,
                        "ts": time.time(),
                    })
                )

    def _handle_books(self, msg: dict[str, Any]) -> None:
        """合并 snapshot / update → 构造 OrderBook → 推入总线。"""
        data = msg.get("data", [])
        if not data:
            return

        action = msg.get("action", "snapshot")
        payload = data[0]

        if action == "snapshot":
            # 全量覆盖
            self._bids = self._parse_levels(payload.get("bids", []))
            self._asks = self._parse_levels(payload.get("asks", []))
        else:
            # 增量合并
            self._merge_levels(self._bids, payload.get("bids", []), is_bids=True)
            self._merge_levels(self._asks, payload.get("asks", []), is_bids=False)

        # 构造 OrderBook（取前 MAX_BOOK_LEVELS 档）
        ob = OrderBook(
            ts=_okx_ts_to_float(payload.get("ts", "0")),
            symbol=self.symbol,
            best_bid=self._bids[0][0] if self._bids else 0.0,
            best_ask=self._asks[0][0] if self._asks else 0.0,
            bid_levels=self._bids[:MAX_BOOK_LEVELS],
            ask_levels=self._asks[:MAX_BOOK_LEVELS],
        )

        self.snapshot_buffer.append(ob)

        # 非阻塞推入总线
        asyncio.ensure_future(
            put_nowait_safe(self.bus.orderbook_queue, ob)
        )

        self._last_data_ts = time.monotonic()

    # ------------------------------------------------------------------
    # 订单簿合并
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_levels(raw: list[list[str]]) -> list[tuple[float, float]]:
        """OKX 格式: [[price, qty, ...], ...] → [(price, qty), ...]。"""
        result: list[tuple[float, float]] = []
        for entry in raw:
            price = float(entry[0])
            qty = float(entry[1])
            if qty > 0:
                result.append((price, qty))
        return result

    def _merge_levels(
        self,
        local: list[tuple[float, float]],
        updates: list[list[str]],
        is_bids: bool,
    ) -> None:
        """将增量更新合并到本地订单簿一侧。"""
        if not updates:
            return

        # 构建更新字典 {price: qty}
        upd: dict[float, float] = {}
        for entry in updates:
            price = float(entry[0])
            qty = float(entry[1])
            upd[price] = qty

        # 移除 qty=0 的价位 + 更新已有价位
        new_local: list[tuple[float, float]] = []
        for p, q in local:
            if p in upd:
                if upd[p] > 0:
                    new_local.append((p, upd[p]))
                # qty=0 → 删除（不 append）
                del upd[p]
            else:
                new_local.append((p, q))

        # 插入新价位
        for p, q in upd.items():
            if q > 0:
                new_local.append((p, q))

        # 排序：bids 降序 / asks 升序
        new_local.sort(key=lambda x: x[0], reverse=is_bids)

        if is_bids:
            self._bids = new_local
        else:
            self._asks = new_local

    # ------------------------------------------------------------------
    # 看门狗
    # ------------------------------------------------------------------

    async def _watchdog(self) -> None:
        """每秒检查一次数据新鲜度。"""
        while self._running:
            elapsed = time.monotonic() - self._last_data_ts
            if elapsed > DATA_TIMEOUT:
                logger.warning(
                    "⚠ No data for %.1fs — possible WebSocket stall (symbol=%s)",
                    elapsed,
                    self.symbol,
                )
            await asyncio.sleep(1.0)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _okx_ts_to_float(ts_str: str) -> float:
    """OKX 时间戳 (毫秒字符串或 int) → 秒浮点。"""
    try:
        return float(ts_str) / 1000.0
    except (ValueError, TypeError):
        return time.time()
