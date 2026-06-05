"""
core/position_manager.py — 多层退出引擎

Layer 1: 信号反转退出 — OBI 反向超过阈值，立即平仓（防 adverse selection）
Layer 2: 移动止盈 — 追踪最优价格，回撤 X% 触发退出
Layer 3: 时间退出 — 持仓超过最大秒数，市价平仓
Layer 4: 固定止盈 — 浮盈达到绝对金额，部分或全部平仓

所有阈值基于波动率动态调整。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class ExitSignal:
    """退出信号。"""
    should_exit: bool
    exit_pct: float        # 平仓比例 0.0-1.0
    reason: str            # 触发原因
    urgency: str = "normal"  # normal / urgent


class PositionManager:
    """管理单个合约方向的持仓退出策略。"""

    def __init__(
        self,
        tp_usdt: float = 0.05,         # 止盈金额 (USDT) — 收紧快速止盈
        trail_pct: float = 0.0003,    # 移动止盈回撤比例 (3 bps)
        max_hold_sec: float = 30.0,   # 最长持仓时间 (秒) — 30秒清仓
        obi_reversal: float = 0.04,   # OBI 反转阈值 — 更敏感
        contract_size: float = 0.001, # 每张合约 BTC 数量
        max_position: int = 10,       # 最大持仓合约数
    ):
        self.tp_usdt = tp_usdt
        self.trail_pct = trail_pct
        self.max_hold_sec = max_hold_sec
        self.obi_reversal = obi_reversal
        self.contract_size = contract_size
        self.max_position = max_position

        # 持仓状态
        self.position: float = 0.0       # 合约张数 (+多/-空)
        self.entry_price: float = 0.0    # 加权均价
        self.entry_time: float = 0.0     # 入场时间
        self.peak_price: float = 0.0     # 入场后最优价（多=最高，空=最低）
        self.total_realized: float = 0.0 # 累计已实现盈亏
        self.trade_count: int = 0        # 已平仓笔数

        # 波动率追踪
        self._price_history: list[float] = []
        self._volatility: float = 0.001  # 初始波动率假设 10 bps

    # ── 成交回调 ──────────────────────────────────────────

    def on_fill(self, side: str, px: float, sz: float, ts: float | None = None) -> Optional[ExitSignal]:
        """处理成交，更新持仓。如果是平仓成交，返回已实现的盈亏信号。"""
        if ts is None:
            ts = time.time()

        self._update_price(px)

        if side == "buy":
            if self.position < 0:
                # 平空仓
                close_sz = min(sz, abs(self.position))
                realized = close_sz * (self.entry_price - px) * self.contract_size
                self.total_realized += realized
                self.position += sz
                if self.position >= 0:
                    self._reset()
                self.trade_count += 1
                return ExitSignal(should_exit=False, exit_pct=0, reason="short_cover",
                                  urgency="normal")
            else:
                # 加多仓
                total_cost = self.position * self.entry_price + sz * px
                self.position += sz
                self.entry_price = total_cost / self.position if self.position > 0 else 0.0
                if self.position > 0 and self.entry_time == 0:
                    self.entry_time = ts
                    self.peak_price = px

        elif side == "sell":
            if self.position > 0:
                # 平多仓
                close_sz = min(sz, self.position)
                realized = close_sz * (px - self.entry_price) * self.contract_size
                self.total_realized += realized
                self.position -= sz
                if self.position <= 0:
                    self._reset()
                self.trade_count += 1
                return ExitSignal(should_exit=False, exit_pct=0, reason="long_cover",
                                  urgency="normal")
            else:
                # 加空仓
                if self.position == 0:
                    self.entry_price = px
                    self.entry_time = ts
                    self.peak_price = px
                else:
                    total = abs(self.position) * self.entry_price + sz * px
                    self.position -= sz
                    self.entry_price = total / abs(self.position) if self.position != 0 else 0.0

        return None

    # ── 每 tick 退出检查 ──────────────────────────────────

    def check_exit(
        self,
        mid_price: float,
        obi_smooth: float = 0.0,
        current_time: float | None = None,
    ) -> ExitSignal:
        """检查是否应退出当前持仓。按优先级逐层判断。"""
        if self.position == 0:
            return ExitSignal(False, 0, "no_position")

        if current_time is None:
            current_time = time.time()

        self._update_price(mid_price)

        # 更新峰值
        if self.position > 0:
            self.peak_price = max(self.peak_price, mid_price)
        else:
            self.peak_price = min(self.peak_price, mid_price) if self.peak_price > 0 else mid_price

        unrealized = self._unrealized_pnl(mid_price)

        # ═══════════════ Layer 1: 信号反转 ═══════════════
        # 如果 OBI 强烈反转，说明入场理由已消失 → 立即退出
        if self.position > 0 and obi_smooth < -self.obi_reversal:
            return ExitSignal(True, 1.0, "obi_bearish_reversal", "urgent")
        if self.position < 0 and obi_smooth > self.obi_reversal:
            return ExitSignal(True, 1.0, "obi_bullish_reversal", "urgent")

        # ═══════════════ Layer 2: 移动止盈 ═══════════════
        trail = self.trail_pct * (1.0 + self._volatility * 50)  # 高波时放宽
        if self.position > 0 and self.peak_price > 0:
            drawdown = (self.peak_price - mid_price) / self.peak_price
            if unrealized > 0 and drawdown > trail:
                return ExitSignal(True, 1.0, f"trailing_stop_{drawdown*100:.2f}pct")

        if self.position < 0 and self.peak_price > 0:
            rally = (mid_price - self.peak_price) / self.peak_price
            if unrealized > 0 and rally > trail:
                return ExitSignal(True, 1.0, f"trailing_stop_{rally*100:.2f}pct")

        # ═══════════════ Layer 3: 时间退出 ═══════════════
        hold_sec = current_time - self.entry_time
        if hold_sec > self.max_hold_sec:
            return ExitSignal(True, 1.0, f"time_exit_{hold_sec:.0f}s")

        # ═══════════════ Layer 4: 固定止盈 ═══════════════
        if unrealized >= self.tp_usdt * 2:
            # 超额利润 → 全平
            return ExitSignal(True, 1.0, f"tp_full_{unrealized:.3f}usdt")
        elif unrealized >= self.tp_usdt:
            # 达到目标 → 平 50%
            return ExitSignal(True, 0.5, f"tp_half_{unrealized:.3f}usdt")

        return ExitSignal(False, 0, "")

    # ── 内部方法 ──────────────────────────────────────────

    def _unrealized_pnl(self, mid: float) -> float:
        if self.position == 0 or self.entry_price == 0:
            return 0.0
        if self.position > 0:
            return self.position * (mid - self.entry_price) * self.contract_size
        else:
            return abs(self.position) * (self.entry_price - mid) * self.contract_size

    def _update_price(self, px: float) -> None:
        self._price_history.append(px)
        if len(self._price_history) > 100:
            self._price_history = self._price_history[-100:]
        if len(self._price_history) >= 5:
            returns = [
                abs(self._price_history[i] / self._price_history[i-1] - 1)
                for i in range(1, len(self._price_history))
            ]
            self._volatility = sum(returns) / len(returns) if returns else 0.001

    def _reset(self) -> None:
        self.position = 0.0
        self.entry_price = 0.0
        self.entry_time = 0.0
        self.peak_price = 0.0

    @property
    def is_active(self) -> bool:
        return self.position != 0
