"""
Layer 5 — RiskAgent：库存监控 + 波动率熔断 + 日内盈亏熔断（OKX 版本）。

每 5 秒轮询 OKX AccountAPI，综合三个模块产出 RiskStatus 推入 risk_queue。
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import deque
from typing import Any

import numpy as np
from okx.Account import AccountAPI

from config import cfg
from core.bus import Bus, put_nowait_safe
from core.metrics import MetricsStore
from core.models import RiskStatus

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 从 symbol 解析 base / quote（OKX 格式: BTC-USDT → base=BTC, quote=USDT）
# ---------------------------------------------------------------------------

_SYMBOL = cfg.symbol
_parts = _SYMBOL.split("-")
_BASE_ASSET = _parts[0] if len(_parts) >= 2 else "BTC"
_QUOTE_ASSET = _parts[1] if len(_parts) >= 2 else "USDT"

# ---------------------------------------------------------------------------
# 风控阈值
# ---------------------------------------------------------------------------

# 单向风控：只限制 BTC 持仓过重（ratio > 0.7），不限过轻（USDT 多是安全的）
INV_NORMAL_MAX = 0.70   # ≤70% BTC = 正常
INV_WARNING_MAX = 0.80  # 70-80% = 警告
INV_PAUSED_MAX = 0.90   # 80-90% = 暂停
# > 90% = 紧急

VOLATILITY_WINDOW = 60.0          # 波动率窗口 (秒)


# ---------------------------------------------------------------------------
# RiskAgent
# ---------------------------------------------------------------------------

class RiskAgent:
    """风控层 — 定时轮询 OKX 账户，三模块熔断。

    模块1 — 库存监控
    ────────────────
    inventory_ratio = base_bal / (base_bal + quote_bal / mid_price)
      [0.3, 0.7]    → normal,  skew=0
      [0.2,0.3) U (0.7,0.8] → warning, 计算 skew_signal
      [0.1,0.2) U (0.8,0.9] → paused
      <0.1 或 >0.9           → emergency

    模块2 — 波动率熔断
    ──────────────────
    最近 60s mid_price 序列 → σ/μ > volatility_threshold → paused

    模块3 — 日内盈亏熔断
    ────────────────────
    daily_pnl < -max_drawdown × 初始净值 → emergency
    """

    def __init__(self, bus: Bus, data_agent: Any = None) -> None:
        self.bus = bus
        self.data_agent = data_agent

        # OKX AccountAPI（start 中初始化）
        self._account_api: AccountAPI | None = None
        self._metrics = MetricsStore.instance()

        # 模块1
        self._base_asset = _BASE_ASSET
        self._quote_asset = _QUOTE_ASSET

        # 模块2 — (monotonic_ts, mid_price)
        self._price_window: deque[tuple[float, float]] = deque()

        # 模块3
        self._initial_equity: float = 0.0
        self._daily_pnl: float = 0.0

    # ------------------------------------------------------------------
    # 公共只读属性
    # ------------------------------------------------------------------

    @property
    def daily_pnl(self) -> float:
        return self._daily_pnl

    @property
    def initial_equity(self) -> float:
        return self._initial_equity

    # ------------------------------------------------------------------
    # 入口
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """创建 AccountAPI → 初始化净值基线 → 进入 5s 轮询循环。"""
        if cfg.dry_run:
            logger.info("RiskAgent starting in DRY_RUN mode — using fake balances")
            mid = self._get_mid_price() or 50000.0
            self._initial_equity = 0.1 * mid + 5000.0  # 假设 0.1 BTC + 5000 USDT
        else:
            api_key = os.environ.get("OKX_API_KEY", "")
            api_secret = os.environ.get("OKX_API_SECRET", "")
            passphrase = os.environ.get("OKX_PASSPHRASE", "")

            if not api_key or not api_secret or not passphrase:
                logger.error(
                    "OKX_API_KEY / OKX_API_SECRET / OKX_PASSPHRASE not set"
                )
                return

            flag = "1" if cfg.use_demo else "0"
            self._account_api = AccountAPI(api_key, api_secret, passphrase, flag=flag)

            # 初始化净值基线
            account = self._account_api.get_account_balance()
            mid = self._get_mid_price()
            self._initial_equity = self._compute_equity(account, mid)

        logger.info(
            "RiskAgent starting — base=%s quote=%s initial_equity=%.2f "
            "max_drawdown=%.3f%% vol_threshold=%.3f%%",
            self._base_asset,
            self._quote_asset,
            self._initial_equity,
            cfg.max_drawdown * 100,
            cfg.volatility_threshold * 100,
        )

        _max_retries = 3
        for _attempt in range(1, _max_retries + 1):
            try:
                while True:
                    await asyncio.sleep(5.0)
                    await self._tick()
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception(
                    "RiskAgent crashed (attempt %d/%d)", _attempt, _max_retries
                )
                if _attempt < _max_retries:
                    await asyncio.sleep(1)
                else:
                    logger.error(
                        "RiskAgent failed after %d attempts — giving up",
                        _max_retries,
                    )

    # ------------------------------------------------------------------
    # 单轮逻辑
    # ------------------------------------------------------------------

    async def _tick(self) -> None:
        mid_price = self._get_mid_price()
        if mid_price <= 0:
            logger.warning("No mid_price available — skip risk tick")
            return

        if cfg.dry_run:
            account = self._fake_account()
        else:
            assert self._account_api is not None
            account = self._account_api.get_account_balance()

        # ── 模块 1：库存 ──
        base_bal, quote_bal = self._extract_balances(account)
        inv_ratio = self._inventory_ratio(base_bal, quote_bal, mid_price)
        inv_status, skew = self._eval_inventory(inv_ratio)

        # ── 模块 2：波动率 ──
        self._price_window.append((time.monotonic(), mid_price))
        self._prune_price_window()
        vol = self._compute_volatility()
        vol_status = "paused" if vol > cfg.volatility_threshold else "normal"

        # ── 模块 3：日内盈亏 ──
        data = account.get("data", [])
        equity = float(data[0].get("totalEq", 0)) if data else (base_bal * mid_price + quote_bal)
        if equity <= 0:
            equity = base_bal * mid_price + quote_bal
        self._daily_pnl = equity - self._initial_equity

        pnl_status = (
            "emergency"
            if self._daily_pnl < -cfg.max_drawdown * self._initial_equity
            else "normal"
        )

        # ── 汇总 ──
        status = self._severity(inv_status, vol_status, pnl_status)
        alerts: list[str] = []
        reason_parts: list[str] = []

        if inv_status != "normal":
            alerts.append(f"inventory:{inv_status}")
            reason_parts.append(f"库存 ratio={inv_ratio:.3f} [{inv_status}]")
        if vol_status != "normal":
            alerts.append(f"volatility:{vol_status}")
            reason_parts.append(
                f"波动率 σ/μ={vol:.5f} > {cfg.volatility_threshold}"
            )
        if pnl_status != "normal":
            alerts.append(f"pnl:{pnl_status}")
            reason_parts.append(
                f"日内亏损 {self._daily_pnl:.2f} < "
                f"-{cfg.max_drawdown * self._initial_equity:.2f}"
            )

        risk = RiskStatus(
            safe=(status == "normal"),
            status=status,
            reason="; ".join(reason_parts) if reason_parts else "",
            skew_signal=skew,
            inventory_ratio=round(inv_ratio, 6),
            daily_pnl=round(self._daily_pnl, 8),
            current_volatility=round(vol, 8),
            position=round(base_bal, 8),
            current_drawdown=(
                abs(self._daily_pnl) / self._initial_equity
                if self._initial_equity > 0
                else 0.0
            ),
            active_alerts=tuple(alerts),
            timestamp=time.time(),
        )

        logger.debug("RISK %s", risk)
        await put_nowait_safe(self.bus.risk_queue, risk)

        # 写入 MetricsStore 供 UI 消费
        self._metrics.update_risk(
            status=status,
            reason=" / ".join(reason_parts) if reason_parts else "",
            inv_ratio=round(inv_ratio, 6),
            vol=round(vol, 8),
        )
        self._metrics.update_equity(time.time(), equity)
        # 确保初始净值被设置
        if self._metrics.initial_equity == 0.0 and self._initial_equity > 0:
            self._metrics.set_initial_equity(self._initial_equity)
        # 更新实时持仓
        if hasattr(self._metrics, '_latest'):
            self._metrics._latest.position = base_bal

    # ------------------------------------------------------------------
    # 模块 1：库存
    # ------------------------------------------------------------------

    def _inventory_ratio(
        self, base_bal: float, quote_bal: float, mid_price: float
    ) -> float:
        denom = base_bal + quote_bal / mid_price
        if denom <= 0:
            return 0.5
        return base_bal / denom

    def _eval_inventory(self, ratio: float) -> tuple[str, float]:
        """单向风控：BTC 持仓占比越高越危险，USDT 多不处罚。"""
        # 低于正常阈值 = 正常（USDT 多是安全的）
        if ratio <= INV_NORMAL_MAX:
            return ("normal", 0.0)

        if ratio > INV_PAUSED_MAX:
            logger.warning("INVENTORY EMERGENCY ratio=%.4f", ratio)
            return ("emergency", 0.0)

        if ratio > INV_WARNING_MAX:
            logger.warning("INVENTORY PAUSED ratio=%.4f", ratio)
            return ("paused", 0.0)

        # 70-80%：警告 + skew 偏移
        skew = cfg.skew_factor * (ratio - INV_NORMAL_MAX) / (INV_WARNING_MAX - INV_NORMAL_MAX)
        logger.info("INVENTORY WARNING ratio=%.4f  skew=%.6f", ratio, skew)
        return ("warning", skew)

    # ------------------------------------------------------------------
    # 模块 2：波动率
    # ------------------------------------------------------------------

    def _prune_price_window(self) -> None:
        cutoff = time.monotonic() - VOLATILITY_WINDOW
        while self._price_window and self._price_window[0][0] < cutoff:
            self._price_window.popleft()

    def _compute_volatility(self) -> float:
        if len(self._price_window) < 3:
            return 0.0
        prices = np.array([p for _, p in self._price_window], dtype=np.float64)
        mean = float(np.mean(prices))
        if mean <= 0:
            return 0.0
        return float(np.std(prices)) / mean

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------

    def _extract_balances(self, account: dict) -> tuple[float, float]:
        """从 OKX get_account 响应中提取 base / quote 可用余额。

        OKX 格式:
          {"code":"0", "data":[{"details":[
            {"ccy":"BTC","availBal":"0.1","frozenBal":"0",...},
            ...
          ]}]}
        """
        base_bal = 0.0
        quote_bal = 0.0
        data = account.get("data", [])
        if not data:
            return base_bal, quote_bal

        for d in data[0].get("details", []):
            ccy = d.get("ccy", "")
            avail = float(d.get("availBal", 0))
            frozen = float(d.get("frozenBal", 0))
            total = avail + frozen
            if ccy == self._base_asset:
                base_bal = total
            elif ccy == self._quote_asset:
                quote_bal = total
        return base_bal, quote_bal

    def _compute_equity(self, account: dict, mid_price: float) -> float:
        """计算账户总净值。优先用 OKX 返回的 totalEq，备用自行计算。"""
        data = account.get("data", [])
        if data:
            total_eq = float(data[0].get("totalEq", 0))
            if total_eq > 0:
                return total_eq
        base_bal, quote_bal = self._extract_balances(account)
        return base_bal * mid_price + quote_bal

    def _get_mid_price(self) -> float:
        if self.data_agent is None:
            return 0.0
        bid = self.data_agent.latest_best_bid
        ask = self.data_agent.latest_best_ask
        if bid <= 0 or ask <= 0:
            return 0.0
        return (bid + ask) / 2.0

    def _fake_account(self) -> dict:
        """dry_run 模式使用的假账户余额。"""
        return {
            "code": "0",
            "data": [{
                "details": [
                    {"ccy": self._base_asset, "availBal": "0.1", "frozenBal": "0.0"},
                    {"ccy": self._quote_asset, "availBal": "5000.0", "frozenBal": "0.0"},
                ]
            }],
        }

    @staticmethod
    def _severity(*statuses: str) -> str:
        order = {"normal": 0, "warning": 1, "paused": 2, "emergency": 3}
        return max(statuses, key=lambda s: order.get(s, 0))
