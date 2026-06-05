"""
test_obi — 验证 OBI 计算结果恒在 [-1, 1] 区间。
"""

import pytest

from .conftest import make_orderbook
from core.models import FactorSignal


class TestOBI:
    """OBI = (bid_vol - ask_vol) / (bid_vol + ask_vol)，数学上 ∈ [-1, 1]。"""

    def test_obi_symmetric_balanced(self, factor_agent):
        """买卖量相等 → OBI ≈ 0。"""
        ob = make_orderbook(
            bid_levels=[(50000.0, 10.0), (49999.0, 5.0)],
            ask_levels=[(50010.0, 15.0)],
        )
        sig: FactorSignal | None = factor_agent._compute(ob)
        assert sig is not None
        assert abs(sig.obi_raw) < 0.01

    def test_obi_all_bids(self, factor_agent):
        """只有买单 → OBI → 1。"""
        ob = make_orderbook(
            bid_levels=[(50000.0, 10.0)],
            ask_levels=[],
        )
        sig = factor_agent._compute(ob)
        assert sig is not None
        assert sig.obi_raw == pytest.approx(1.0)

    def test_obi_all_asks(self, factor_agent):
        """只有卖单 → OBI → -1。"""
        ob = make_orderbook(
            bid_levels=[],
            ask_levels=[(50010.0, 10.0)],
        )
        sig = factor_agent._compute(ob)
        assert sig is not None
        assert sig.obi_raw == pytest.approx(-1.0)

    def test_obi_in_bounds(self, factor_agent):
        """常规订单簿 — OBI 严格在 [-1, 1] 内。"""
        ob = make_orderbook()
        sig = factor_agent._compute(ob)
        assert sig is not None
        assert -1.0 <= sig.obi_raw <= 1.0

    def test_obi_bid_heavy(self, factor_agent):
        """买方深度远大于卖方 → OBI > 0。"""
        ob = make_orderbook(
            bid_levels=[(50000.0, 100.0)],
            ask_levels=[(50010.0, 1.0)],
        )
        sig = factor_agent._compute(ob)
        assert sig is not None
        assert sig.obi_raw > 0.9
