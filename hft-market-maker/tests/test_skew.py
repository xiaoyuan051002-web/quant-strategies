"""
test_skew — 验证库存偏移信号方向和强度。
"""


class TestSkew:

    def test_skew_positive_when_overweight(self, risk_agent):
        """inventory_ratio = 0.8（偏多） → skew > 0，压低 adjusted_mid。"""
        status, skew = risk_agent._eval_inventory(0.8)
        assert status == "warning"
        assert skew > 0, f"Expected skew > 0 for ratio=0.8, got {skew}"

    def test_skew_negative_when_underweight(self, risk_agent):
        """inventory_ratio = 0.2（偏空） → skew < 0，抬高 adjusted_mid。"""
        status, skew = risk_agent._eval_inventory(0.2)
        assert status == "warning"
        assert skew < 0, f"Expected skew < 0 for ratio=0.2, got {skew}"

    def test_skew_zero_when_normal(self, risk_agent):
        """inventory_ratio = 0.5 → normal, skew = 0。"""
        status, skew = risk_agent._eval_inventory(0.5)
        assert status == "normal"
        assert skew == 0.0

    def test_skew_paused_when_extreme(self, risk_agent):
        """inventory_ratio = 0.85 → paused, skew = 0。"""
        status, skew = risk_agent._eval_inventory(0.85)
        assert status == "paused"
        assert skew == 0.0

    def test_skew_emergency_when_critical(self, risk_agent):
        """inventory_ratio = 0.05 → emergency, skew = 0。"""
        status, skew = risk_agent._eval_inventory(0.05)
        assert status == "emergency"
        assert skew == 0.0

    def test_skew_monotonic(self, risk_agent):
        """skew 大小随偏离增加而单调递增。"""
        _, skew_75 = risk_agent._eval_inventory(0.75)
        _, skew_80 = risk_agent._eval_inventory(0.80)
        assert skew_80 > skew_75, "skew should increase with larger deviation"
