"""
HFT Market Maker — 数据结构定义
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class OrderBook:
    """订单簿快照。"""

    ts: float                           # 事件时间 (秒)
    symbol: str
    best_bid: float
    best_ask: float
    bid_levels: list[tuple[float, float]]  # [(price, qty), ...]
    ask_levels: list[tuple[float, float]]


@dataclass(frozen=True)
class FactorSignal:
    """因子层输出的交易信号。"""

    ts: float                       # 事件时间 (秒)
    obi_raw: float                  # 订单簿不平衡 (原始)
    microprice: float               # 微价格
    mid_price: float                # 中间价
    obi_smooth: float | None = None # OBI 滑动均值（不足半窗口时为 None）


@dataclass(frozen=True)
class Quote:
    """定价层输出的双边报价。"""

    symbol: str
    bid_price: float
    ask_price: float
    bid_qty: float
    ask_qty: float
    fair_price: float
    timestamp: float = 0.0


@dataclass(frozen=True)
class OrderEvent:
    """执行层输出的订单事件。"""

    event_type: str                 # NEW / CANCEL / FILLED / REJECTED
    symbol: str
    side: str                       # BUY / SELL
    price: float
    qty: float
    order_id: str = ""
    timestamp: float = 0.0


@dataclass(frozen=True)
class RiskStatus:
    """风控层输出的风险状态。"""

    safe: bool                              # 是否允许继续交易
    status: str = "normal"                  # normal / warning / paused / emergency
    reason: str = ""                        # 若不安全，描述原因
    skew_signal: float = 0.0                # 库存偏移信号（定价层据此调整 mid）
    inventory_ratio: float = 0.5            # 库存集中度 [0,1]
    daily_pnl: float = 0.0                  # 当日累计盈亏
    current_drawdown: float = 0.0
    current_volatility: float = 0.0
    position: float = 0.0
    active_alerts: tuple[str, ...] = ()     # 当前活跃告警列表
    timestamp: float = 0.0
