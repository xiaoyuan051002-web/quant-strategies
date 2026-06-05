"""
共享 fixtures：构造假 OrderBook、mock Bus、实例化 Agent。
"""

from __future__ import annotations

import asyncio
from collections import deque
from unittest.mock import MagicMock

import pytest

from agents.factor import FactorAgent
from agents.risk import RiskAgent
from config import cfg
from core.bus import Bus
from core.models import OrderBook


# ---------------------------------------------------------------------------
# mock Bus — 所有 Queue 替换为 MagicMock，避免真实 asyncio.Queue 阻塞
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_bus() -> Bus:
    bus = Bus.__new__(Bus)
    bus.orderbook_queue = MagicMock()
    bus.factor_queue = MagicMock()
    bus.quote_queue = MagicMock()
    bus.risk_queue = MagicMock()
    return bus


# ---------------------------------------------------------------------------
# FactorAgent
# ---------------------------------------------------------------------------

@pytest.fixture
def factor_agent(mock_bus: Bus) -> FactorAgent:
    return FactorAgent(mock_bus)


# ---------------------------------------------------------------------------
# RiskAgent（不含 data_agent — 裸实例用于 _eval_inventory 测试）
# ---------------------------------------------------------------------------

@pytest.fixture
def risk_agent(mock_bus: Bus) -> RiskAgent:
    return RiskAgent(mock_bus, data_agent=None)


# ---------------------------------------------------------------------------
# 假 OrderBook 工厂
# ---------------------------------------------------------------------------

def make_orderbook(
    best_bid: float = 50000.0,
    best_ask: float = 50010.0,
    bid_levels: list[tuple[float, float]] | None = None,
    ask_levels: list[tuple[float, float]] | None = None,
    ts: float = 1_700_000_000.0,
) -> OrderBook:
    """构造一个用于测试的 OrderBook 快照。"""
    if bid_levels is None:
        bid_levels = [
            (best_bid, 1.5),
            (best_bid - 0.1, 2.0),
            (best_bid - 0.2, 3.0),
            (best_bid - 0.3, 1.0),
            (best_bid - 0.4, 0.5),
        ]
    if ask_levels is None:
        ask_levels = [
            (best_ask, 1.2),
            (best_ask + 0.1, 2.5),
            (best_ask + 0.2, 1.0),
            (best_ask + 0.3, 3.0),
            (best_ask + 0.4, 0.8),
        ]
    return OrderBook(
        ts=ts,
        symbol=cfg.symbol,
        best_bid=best_bid,
        best_ask=best_ask,
        bid_levels=bid_levels,
        ask_levels=ask_levels,
    )
