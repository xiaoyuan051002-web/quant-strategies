"""
test_microprice — 验证 microprice 落在 [best_bid, best_ask] 区间。
"""

import pytest

from .conftest import make_orderbook


class TestMicroprice:

    def test_microprice_between_bid_ask(self, factor_agent):
        """microprice 应在 best_bid 和 best_ask 之间。"""
        ob = make_orderbook(best_bid=50000.0, best_ask=50010.0)
        sig = factor_agent._compute(ob)
        assert sig is not None
        assert ob.best_bid <= sig.microprice <= ob.best_ask, (
            f"microprice={sig.microprice} not in [{ob.best_bid}, {ob.best_ask}]"
        )

    def test_microprice_equal_volume(self, factor_agent):
        """bid_vol == ask_vol 时 microprice = mid_price。"""
        ob = make_orderbook(
            best_bid=50000.0,
            best_ask=50010.0,
            bid_levels=[(50000.0, 10.0)],
            ask_levels=[(50010.0, 10.0)],
        )
        sig = factor_agent._compute(ob)
        assert sig is not None
        expected_mid = (50000.0 + 50010.0) / 2.0
        assert sig.microprice == pytest.approx(expected_mid, rel=1e-9)

    def test_microprice_bid_heavy(self, factor_agent):
        """买一量 > 卖一量 → microprice 偏向 best_ask。"""
        ob = make_orderbook(
            best_bid=50000.0,
            best_ask=50010.0,
            bid_levels=[(50000.0, 100.0)],
            ask_levels=[(50010.0, 1.0)],
        )
        sig = factor_agent._compute(ob)
        assert sig is not None
        mid = (50000.0 + 50010.0) / 2.0
        # bid 厚 → microprice 靠近 ask
        assert sig.microprice > mid

    def test_microprice_ask_heavy(self, factor_agent):
        """卖一量 > 买一量 → microprice 偏向 best_bid。"""
        ob = make_orderbook(
            best_bid=50000.0,
            best_ask=50010.0,
            bid_levels=[(50000.0, 1.0)],
            ask_levels=[(50010.0, 100.0)],
        )
        sig = factor_agent._compute(ob)
        assert sig is not None
        mid = (50000.0 + 50010.0) / 2.0
        # ask 厚 → microprice 靠近 bid
        assert sig.microprice < mid
