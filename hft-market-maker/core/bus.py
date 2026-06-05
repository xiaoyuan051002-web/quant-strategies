"""
HFT Market Maker — 共享数据总线（asyncio.Queue）

异步数据总线，串联 5 个 Agent 的 4 条单向通道。
每条 Queue maxsize=10，满时丢弃最旧消息防止背压堆积。
"""

import asyncio
import logging
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# 辅助方法
# ---------------------------------------------------------------------------

async def put_nowait_safe(queue: asyncio.Queue[Any], item: Any) -> None:
    """尝试将 item 放入队列；若队列已满则丢弃最旧的一条再放入。

    此方法不会阻塞，保证写入成功（代价是可能丢失旧数据）。
    """
    if queue.full():
        try:
            dropped = queue.get_nowait()
            logger.warning(
                "Queue<%s> full (maxsize=%d) — dropped oldest item: %r",
                getattr(queue, "_name", "?"),
                queue.maxsize,
                dropped,
            )
        except asyncio.QueueEmpty:
            # 竞态窗口：full() → True 但 get_nowait() 时已被取走，直接 put
            pass

    queue.put_nowait(item)


# ---------------------------------------------------------------------------
# 全局单例数据总线
# ---------------------------------------------------------------------------

class Bus:
    """Agent 间异步消息中枢 — 全局单例，所有 Agent 导入同一实例。

    通道拓扑
    ────────
    orderbook_queue   DataAgent ──→ FactorAgent
    factor_queue      FactorAgent ──→ PricingAgent
    quote_queue       PricingAgent ──→ ExecutionAgent
    risk_queue        RiskAgent ──→ ExecutionAgent + PricingAgent
    """

    # 单例实例
    _instance: "Bus | None" = None

    def __init__(self) -> None:
        # 每条通道 maxsize=100，防止 OKX 高频推送背压堆积
        self.orderbook_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=100)
        self.orderbook_queue._name = "orderbook"          # type: ignore[attr-defined]

        self.factor_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=100)
        self.factor_queue._name = "factor"                 # type: ignore[attr-defined]

        self.quote_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=100)
        self.quote_queue._name = "quote"                   # type: ignore[attr-defined]

        self.risk_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=100)
        self.risk_queue._name = "risk"                     # type: ignore[attr-defined]

        self.fill_queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=200)
        self.fill_queue._name = "fill"                      # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    # 单例工厂
    # ------------------------------------------------------------------

    @classmethod
    def instance(cls) -> "Bus":
        """返回全局唯一的 Bus 实例。"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    # 发送方法 — 均使用 put_nowait_safe，永不阻塞
    # ------------------------------------------------------------------

    async def send_orderbook(self, data: Any) -> None:
        """DataAgent → FactorAgent：推送订单簿快照。"""
        await put_nowait_safe(self.orderbook_queue, data)

    async def send_factor(self, data: Any) -> None:
        """FactorAgent → PricingAgent：推送因子信号。"""
        await put_nowait_safe(self.factor_queue, data)

    async def send_quote(self, data: Any) -> None:
        """PricingAgent → ExecutionAgent：推送报价。"""
        await put_nowait_safe(self.quote_queue, data)

    async def send_risk(self, data: Any) -> None:
        """RiskAgent → ExecutionAgent + PricingAgent：推送风控指令。"""
        await put_nowait_safe(self.risk_queue, data)

    # ------------------------------------------------------------------
    # 接收方法 — 阻塞等待下一条消息
    # ------------------------------------------------------------------

    async def recv_orderbook(self) -> Any:
        """FactorAgent 读取订单簿快照。"""
        return await self.orderbook_queue.get()

    async def recv_factor(self) -> Any:
        """PricingAgent 读取因子信号。"""
        return await self.factor_queue.get()

    async def recv_quote(self) -> Any:
        """ExecutionAgent 读取报价。"""
        return await self.quote_queue.get()

    async def recv_risk(self) -> Any:
        """ExecutionAgent / PricingAgent 读取风控指令。"""
        return await self.risk_queue.get()


# ---------------------------------------------------------------------------
# 模块级便捷导出 — 可直接 `from core.bus import bus`
# ---------------------------------------------------------------------------

bus = Bus.instance()
