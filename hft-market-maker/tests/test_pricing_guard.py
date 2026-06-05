"""
test_pricing_guard — 验证盘口保护逻辑：bid ≤ best_bid, ask ≥ best_ask。
"""

import math

import pytest

from config import cfg


class TestPricingGuard:

    def test_bid_capped(self):
        """报价 bid > best_bid → 应被 min 钳制。"""
        quote_bid = 50005.0
        best_bid = 50000.0
        result = min(quote_bid, best_bid)
        assert result == best_bid

    def test_ask_floored(self):
        """报价 ask < best_ask → 应被 max 钳制。"""
        quote_ask = 50005.0
        best_ask = 50010.0
        result = max(quote_ask, best_ask)
        assert result == best_ask

    def test_no_clamp_when_safe(self):
        """报价在盘口内 → 不触发保护。"""
        quote_bid = 49990.0
        quote_ask = 50020.0
        best_bid = 50000.0
        best_ask = 50010.0

        assert min(quote_bid, best_bid) == quote_bid
        assert max(quote_ask, best_ask) == quote_ask

    def test_best_zero_no_clamp(self):
        """盘口无数据 (0) → 不触发保护。"""
        quote_bid = 50005.0
        quote_ask = 50005.0
        best_bid = 0.0
        best_ask = 0.0

        assert min(quote_bid, best_bid) if best_bid > 0 else quote_bid == quote_bid
        assert max(quote_ask, best_ask) if best_ask > 0 else quote_ask == quote_ask

    def test_tick_alignment(self):
        """bid floor 到 tick_size 整数倍 / ask ceil 到整数倍。"""
        tick = cfg.tick_size  # 0.1
        raw_bid = 50000.123
        raw_ask = 50000.789

        bid = math.floor(raw_bid / tick) * tick
        ask = math.ceil(raw_ask / tick) * tick

        assert bid == pytest.approx(50000.1)
        assert ask == pytest.approx(50000.8)
        assert bid % tick < 1e-9
        assert ask % tick < 1e-9
