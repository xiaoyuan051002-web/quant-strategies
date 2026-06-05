"""
风控模块 — 仓位限制 / 亏损熔断 / 价格校验 / 连接保护
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class RiskLevel(Enum):
    NORMAL = "green"
    WARNING = "yellow"
    BLOCKED = "red"


@dataclass
class RiskReport:
    """风控检查结果"""
    level: RiskLevel = RiskLevel.NORMAL
    checks: list[dict] = field(default_factory=list)
    blocked_reasons: list[str] = field(default_factory=list)

    @property
    def allowed(self) -> bool:
        return self.level != RiskLevel.BLOCKED


class RiskManager:
    """实时风控管理器 v2.0 — 合约版"""

    def __init__(self, max_position: float = 10, max_daily_loss: float = 200):
        # 合约参数
        self.max_position_ct = max_position      # 最大持仓合约张数
        self.contract_size = 0.01                # 每张合约 = 0.01 BTC
        self.max_daily_loss_usd = max_daily_loss
        self.max_drawdown_pct = 0.05
        self.max_single_order_ct = 5             # 单笔最多 5 张
        self.max_total_orders = 10
        self.price_deviation_limit = 0.03
        self.order_timeout_sec = 120
        self.min_spread_bps = 2         # 最小价差 (bps)

        # 状态
        self.daily_pnl = 0.0
        self.peak_equity = 0.0
        self.current_position = 0.0    # 合约张数（正=多，负=空）
        self.active_orders = 0
        self.today = datetime.now().date()
        self.emergency_stop = False
        self.consecutive_failures = 0
        self.max_consecutive_failures = 5
        self.backoff_until = 0.0       # 指数退避：下次允许操作的时间戳
        self.backoff_base = 2.0        # 退避基数（秒）

    # ── 开仓前检查 ────────────────────────────

    def pre_trade_check(
        self,
        proposed_side: str,      # "buy" or "sell"
        proposed_price: float,
        proposed_size: float,
        mid_price: float,
        current_equity: float,
    ) -> RiskReport:
        """
        下单前完整风控检查
        返回 RiskReport — 如果 .allowed == False 则禁止下单
        """
        report = RiskReport()

        # 1. 指数退避（替代紧急停机）
        if self.backoff_until > 0 and time.time() < self.backoff_until:
            remaining = int(self.backoff_until - time.time())
            report.level = RiskLevel.BLOCKED
            report.blocked_reasons.append(f"API冷却中 ({remaining}s)")
            report.checks.append({"name": "API退避", "passed": False})
            return report

        # 2. 日亏损熔断
        if self.daily_pnl < -self.max_daily_loss_usd:
            report.level = RiskLevel.BLOCKED
            report.blocked_reasons.append(
                f"日亏损 ${abs(self.daily_pnl):.0f} 超过上限 ${self.max_daily_loss_usd:.0f}"
            )
            report.checks.append({"name": "日亏损熔断", "passed": False})

        # 3. 回撤熔断
        if self.peak_equity > 0:
            drawdown = (self.peak_equity - current_equity) / self.peak_equity
            if drawdown > self.max_drawdown_pct:
                report.level = RiskLevel.BLOCKED
                report.blocked_reasons.append(
                    f"回撤 {drawdown*100:.1f}% 超过上限 {self.max_drawdown_pct*100:.0f}%"
                )
                report.checks.append({"name": "回撤熔断", "passed": False})

        # 4. 仓位限制（合约张数）
        new_position = self.current_position
        if proposed_side == "buy":
            new_position += proposed_size
        else:
            new_position -= proposed_size

        if abs(new_position) > self.max_position_ct:
            report.level = RiskLevel.BLOCKED
            report.blocked_reasons.append(
                f"新仓位 {abs(new_position):.0f} 张 超过上限 {self.max_position_ct} 张"
            )
            report.checks.append({"name": "仓位限制", "passed": False})

        # 5. 价格偏离检查（防胖手指）
        deviation = abs(proposed_price - mid_price) / mid_price
        if deviation > self.price_deviation_limit:
            report.level = RiskLevel.BLOCKED
            report.blocked_reasons.append(
                f"报价偏离 {deviation*100:.1f}% 超过上限 {self.price_deviation_limit*100:.0f}%"
            )
            report.checks.append({"name": "价格偏离", "passed": False})

        # 6. 单笔订单规模（合约张数）
        if proposed_size > self.max_single_order_ct:
            report.level = RiskLevel.WARNING
            report.blocked_reasons.append(
                f"订单规模 {proposed_size:.0f} 张 超过建议上限 {self.max_single_order_ct} 张"
            )
            report.checks.append({"name": "订单规模", "passed": False})

        # 7. 并发挂单数
        if self.active_orders >= self.max_total_orders:
            report.level = RiskLevel.BLOCKED
            report.blocked_reasons.append(f"并发挂单 {self.active_orders} 已达上限")
            report.checks.append({"name": "并发挂单", "passed": False})

        # 8. 价差检查
        if self.min_spread_bps > 0:
            # 此项在实际下单时才检查（需要实时 spread 数据）
            pass

        # 汇总通过的检查
        if report.level == RiskLevel.NORMAL:
            report.checks.append({"name": "所有检查", "passed": True})

        return report

    # ── 成交后更新 ────────────────────────────

    def on_fill(self, side: str, size: float, price: float, fee: float):
        """成交后更新仓位和 PnL"""
        if side == "buy":
            self.current_position += size
            self.daily_pnl -= fee  # 简化：PnL 变动由外部计算
        else:
            self.current_position -= size
            self.daily_pnl -= fee

        self.active_orders = max(0, self.active_orders - 1)

    def on_cancel(self):
        """撤单后更新"""
        self.active_orders = max(0, self.active_orders - 1)

    def on_place(self):
        """挂单后更新"""
        self.active_orders += 1

    # ── 每日重置 ──────────────────────────────

    def daily_reset(self, current_equity: float):
        """每日重置（UTC 0点调用）"""
        today = datetime.now().date()
        if today != self.today:
            self.today = today
            self.daily_pnl = 0.0
            self.peak_equity = current_equity
            print(f"\n[DATE] 新交易日: {today}")

    # ── 连接保护 ──────────────────────────────

    def on_api_failure(self):
        """API 调用失败 → 指数退避"""
        self.consecutive_failures += 1
        wait = min(self.backoff_base ** self.consecutive_failures, 300)
        self.backoff_until = time.time() + wait
        print(f"\n[BACKOFF] API失败 x{self.consecutive_failures} → 冷却 {wait:.0f}s")

    def on_api_success(self):
        """API 成功 → 重置退避"""
        if self.consecutive_failures > 0:
            print(f"\n[RECOVER] API恢复 (之前失败 {self.consecutive_failures} 次)")
        self.consecutive_failures = 0
        self.backoff_until = 0.0
        self.emergency_stop = False

    # ── 状态摘要 ──────────────────────────────

    def status(self) -> str:
        level = "[OK]" if not self.emergency_stop else "[ERR]"
        return (
            f"{level} 仓位:{self.current_position:+.0f}张 "
            f"日PnL:${self.daily_pnl:+.1f} "
            f"挂单:{self.active_orders} "
            f"失败:{self.consecutive_failures}"
        )
