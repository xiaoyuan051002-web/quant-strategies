"""
RL 做市环境 — HFTFramework 风格
基于 Falces Marin et al. (2022): RL 输出 γ_multiplier 调整 A-S 参数

核心变化 (v2.0):
  - 动作空间: 5 离散报价偏移 → 11 档 γ_multiplier (0.5~2.0)
  - 状态空间: 7 维 → 10 维 (HFTFramework 特征)
  - 奖励: Sortino-style (下行惩罚 2x)
  - RL 不直接输出报价，通过调整风险厌恶间接控制
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config
from backtest.strategy_as import ASStrategy, MarketState, PortfolioState, Quote


class MarketMakingEnv:
    """
    HFTFramework 做市 RL 环境 v2.0

    状态 (10维):
        0: inventory_ratio        — 持仓/最大持仓 [-1, 1]
        1: cash_ratio             — 现金/初始现金 [0, 2]
        2: price_change_1m        — 1分钟价格变化率
        3: price_change_5m        — 5分钟价格变化率
        4: volatility_5m          — 5分钟波动率（年化）
        5: volatility_percentile  — 波动率在近期中的分位数 [0, 1]  ← HFTFramework
        6: spread_bps             — 当前价差（bps）
        7: orderbook_imbalance    — 订单簿不平衡度 [-1, 1]        ← HFTFramework
        8: funding_rate           — 资金费率                      ← HFTFramework
        9: time_ratio             — 剩余时间比例 [0, 1]

    动作 (11档 γ_multiplier):
        0: 0.50   — 极激进（价差窄，容忍库存）
        1: 0.65
        2: 0.80
        3: 0.95
        4: 1.10
        5: 1.25   — 中性偏保守
        6: 1.40
        7: 1.55
        8: 1.70
        9: 1.85
       10: 2.00   — 极保守（价差宽，快速清库存）

    奖励 (Sortino-style):
        if ΔPnL >= 0:  reward = ΔPnL
        else:           reward = ΔPnL * 2.0  (下行 2x 惩罚)
        + inventory_penalty * γ_penalty
    """

    # ── γ_multiplier 离散映射 ──
    GAMMA_ACTIONS = np.array([
        0.50, 0.65, 0.80, 0.95, 1.10,
        1.25, 1.40, 1.55, 1.70, 1.85, 2.00,
    ], dtype=np.float32)

    N_ACTIONS = len(GAMMA_ACTIONS)  # 11
    STATE_DIM = 10

    def __init__(
        self,
        df: pd.DataFrame,
        initial_cash: float = 10_000,
        max_position_ct: float = None,
        inventory_penalty_gamma: float = 0.5,
        sortino_factor: float = 2.0,  # 下行惩罚倍数
    ):
        self.df = df.reset_index(drop=True)
        self.n_steps = len(df) - 1
        self.initial_cash = initial_cash

        # 持仓限制
        if max_position_ct is None:
            max_position_ct = Config.MAX_POSITION_CT
        self.max_position_ct = max_position_ct

        self.inventory_penalty_gamma = inventory_penalty_gamma
        self.sortino_factor = sortino_factor

        # ── 预计算特征 (HFTFramework 风格) ──
        self._precompute_features()
        self._vectorize_features()  # 优化 #4: 转为 numpy 数组加速

        # A-S 策略引擎
        self.as_strategy = ASStrategy()

        # 状态
        self.current_step = 0
        self.cash = initial_cash
        self.position = 0.0  # 合约张数
        self.prev_equity = initial_cash
        self.episode_returns: list[float] = []
        self.episode_drawdowns: list[float] = []

        # 最近 N 步收益（用于 Sortino 计算）
        self._recent_returns: list[float] = []

    def _precompute_features(self):
        """预计算 HFTFramework 风格特征"""
        df = self.df

        # 基础
        df["returns"] = df["close"].pct_change()
        df["vol_5m"] = (
            df["returns"].rolling(5).std() * np.sqrt(365 * 24 * 60)
        )
        df["price_chg_1m"] = df["close"].pct_change(1)
        df["price_chg_5m"] = df["close"].pct_change(5)
        df["spread_est"] = (df["high"] - df["low"]) / df["close"] * 10000

        # ── HFTFramework 新增特征 ──

        # 波动率分位数 (相对于过去 60 根K线)
        df["vol_percentile"] = (
            df["vol_5m"].rolling(60).rank(pct=True)
        )

        # 订单簿不平衡度代理 (用 K 线形态近似)
        # 实体在上半部分 → 卖压 (负); 实体在下半部分 → 买压 (正)
        body_mid = (df["open"] + df["close"]) / 2
        range_total = df["high"] - df["low"] + 1e-12
        candle_position = (body_mid - df["low"]) / range_total  # 0~1
        df["obi_est"] = (candle_position - 0.5) * 2  # -1~1

        # 价格动量 (短期/长期比)
        df["momentum_5_20"] = (
            df["close"].pct_change(5) / (df["close"].pct_change(20).abs() + 1e-8)
        )

        # 成交活跃度 (用高低范围归一化)
        df["activity"] = (
            df["spread_est"].rolling(20).rank(pct=True)
        )

    # ── Gym 标准接口 ──────────────────────────

    @property
    def observation_space(self):
        return (self.STATE_DIM,)

    @property
    def action_space(self):
        return self.N_ACTIONS

    def reset(self, max_episode_steps: int = 400) -> np.ndarray:
        """重置环境"""
        self.max_episode_steps = max_episode_steps
        self.episode_step_count = 0
        self.current_step = np.random.randint(0, max(1, self.n_steps - 2880))
        self.cash = self.initial_cash
        self.position = 0.0
        self.prev_equity = self.initial_cash
        self.episode_returns = []
        self.episode_drawdowns = []
        self._recent_returns = []
        return self._get_state()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """
        HFTFramework step: action → γ_multiplier → A-S 报价 → 模拟成交

        返回: (next_state, reward, done, info)
        """
        self.current_step += 1
        self.episode_step_count += 1

        if self.current_step >= self.n_steps:
            return self._get_state(), 0.0, True, {"reason": "end_of_data"}

        if self.episode_step_count >= self.max_episode_steps:
            return self._get_state(), 0.0, True, {"reason": "max_steps"}

        row = self.df.iloc[self.current_step]
        next_row = self.df.iloc[self.current_step + 1]

        # ── 1. 获取 γ_multiplier ────────────────
        gamma_mult = float(self.GAMMA_ACTIONS[action])

        # ── 2. 构建市场状态 ────────────────────
        mid_price = (row["high"] + row["low"] + row["close"]) / 3
        volatility = self._safe_get("vol_5m", 0.60)
        spread_bps = self._safe_get("spread_est", 2.0)
        obi = self._safe_get("obi_est", 0.0)

        market = MarketState(
            mid_price=mid_price,
            volatility=volatility,
            spread_bps=spread_bps,
            funding_rate=0.0,  # 回测无实时费率
            orderbook_imbalance=obi,
        )

        portfolio = PortfolioState(
            cash=self.cash,
            position=self.position,
            initial_cash=self.initial_cash,
        )

        # ── 3. A-S 报价（使用 RL 调整后的 γ）───
        quote = self.as_strategy.compute_quotes(
            market, portfolio,
            gamma_multiplier=gamma_mult,
        )

        # ── 4. 模拟成交 ────────────────────────
        order_size_ct = quote.bid_size  # 合约张数
        bid_filled = False
        ask_filled = False

        # 买方挂单成交
        if next_row["low"] <= quote.bid:
            bid_filled = True

        # 卖方挂单成交
        if next_row["high"] >= quote.ask:
            ask_filled = True

        # ── 5. 更新持仓 ────────────────────────
        contract_value = mid_price * Config.CONTRACT_SIZE  # 每张合约面值

        if bid_filled and self.cash >= quote.bid * Config.CONTRACT_SIZE * order_size_ct:
            cost = quote.bid * Config.CONTRACT_SIZE * order_size_ct
            self.cash -= cost
            self.position += order_size_ct

        if ask_filled and self.position >= order_size_ct:
            revenue = quote.ask * Config.CONTRACT_SIZE * order_size_ct
            self.cash += revenue
            self.position -= order_size_ct

        # ── 6. 计算 Sortino-style 奖励 ─────────
        new_equity = self.cash + self.position * Config.CONTRACT_SIZE * next_row["close"]
        delta_pnl = new_equity - self.prev_equity

        # Sortino: 下行惩罚 2x
        if delta_pnl >= 0:
            reward = delta_pnl
        else:
            reward = delta_pnl * self.sortino_factor

        # 库存惩罚
        inv_ratio = self.position / self.max_position_ct if self.max_position_ct > 0 else 0
        inventory_penalty = self.inventory_penalty_gamma * (inv_ratio ** 2) * abs(delta_pnl)
        reward -= inventory_penalty

        self.prev_equity = new_equity
        self.episode_returns.append(reward)
        self._recent_returns.append(delta_pnl)
        if len(self._recent_returns) > 100:
            self._recent_returns.pop(0)

        # ── 7. 终止条件 ────────────────────────
        done = (
            self.current_step >= self.n_steps - 1
            or new_equity < self.initial_cash * 0.6   # 亏损 40% 终止
            or abs(self.position) > self.max_position_ct * 1.5
        )

        info = {
            "equity": new_equity,
            "position": self.position,
            "mid_price": mid_price,
            "bid": quote.bid,
            "ask": quote.ask,
            "gamma_multiplier": gamma_mult,
            "bid_filled": bid_filled,
            "ask_filled": ask_filled,
            "cumulative_return": sum(self.episode_returns),
            "delta_pnl": delta_pnl,
        }

        return self._get_state(), reward, done, info

    # ── 内部方法 ──────────────────────────────

    def _safe_get(self, col: str, default: float) -> float:
        """安全获取预计算特征"""
        val = self.df[col].iloc[self.current_step]
        if np.isnan(val) or np.isinf(val):
            return default
        return float(val)

    def _vectorize_features(self):
        """优化 #4: 预计算特征转为 numpy 数组，加速 step()"""
        cols = ["price_chg_1m", "price_chg_5m", "vol_5m", "vol_percentile",
                "spread_est", "obi_est", "momentum_5_20"]
        self._feat = {}
        for c in cols:
            arr = self.df[c].fillna(0).values.astype(np.float32)
            self._feat[c] = np.clip(arr, -1e6, 1e6)
        self._feat_len = len(self._feat[cols[0]])

    def _get_state_fast(self) -> np.ndarray:
        """快速状态构建（使用预计算数组）"""
        idx = min(self.current_step, self._feat_len - 1)

        inv_ratio = self.position / self.max_position_ct if self.max_position_ct > 0 else 0
        cash_ratio = self.cash / self.initial_cash

        chg_1m = self._feat["price_chg_1m"][idx]
        chg_5m = self._feat["price_chg_5m"][idx]
        vol = self._feat["vol_5m"][idx]
        if vol <= 0 or np.isnan(vol):
            vol = 0.60
        vol_pct = self._feat["vol_percentile"][idx]
        if np.isnan(vol_pct):
            vol_pct = 0.5
        spread = self._feat["spread_est"][idx]
        if np.isnan(spread) or spread <= 0:
            spread = 2.0
        obi = self._feat["obi_est"][idx]
        if np.isnan(obi):
            obi = 0.0
        momentum = self._feat["momentum_5_20"][idx]
        if np.isnan(momentum):
            momentum = 0.0
        time_ratio = 1.0 - self.current_step / max(self.n_steps, 1)

        return np.array([
            np.clip(inv_ratio, -1, 1),
            np.clip(cash_ratio, 0, 2),
            np.clip(chg_1m, -0.1, 0.1),
            np.clip(chg_5m, -0.2, 0.2),
            np.clip(vol, 0, 5),
            np.clip(vol_pct, 0, 1),
            np.clip(spread, 0, 100),
            np.clip(obi, -1, 1),
            np.clip(momentum, -5, 5),
            np.clip(time_ratio, 0, 1),
        ], dtype=np.float32)

    def _get_state(self) -> np.ndarray:
        """构建状态向量（使用快速数组版本）"""
        return self._get_state_fast()
        if self.current_step >= len(self.df):
            return np.zeros(self.STATE_DIM, dtype=np.float32)

        inv_ratio = self.position / self.max_position_ct if self.max_position_ct > 0 else 0
        cash_ratio = self.cash / self.initial_cash

        chg_1m = self._safe_get("price_chg_1m", 0.0)
        chg_5m = self._safe_get("price_chg_5m", 0.0)
        vol = self._safe_get("vol_5m", 0.60)
        vol_pct = self._safe_get("vol_percentile", 0.5)
        spread = self._safe_get("spread_est", 2.0)
        obi = self._safe_get("obi_est", 0.0)
        momentum = self._safe_get("momentum_5_20", 0.0)
        time_ratio = 1.0 - self.current_step / max(self.n_steps, 1)

        state = np.array([
            np.clip(inv_ratio, -1, 1),             # 0: 库存比
            np.clip(cash_ratio, 0, 2),             # 1: 现金比
            np.clip(chg_1m, -0.1, 0.1),            # 2: 1m 价格变化
            np.clip(chg_5m, -0.2, 0.2),            # 3: 5m 价格变化
            np.clip(vol, 0, 5),                     # 4: 波动率
            np.clip(vol_pct, 0, 1),                 # 5: 波动率分位数 ← HFTFramework
            np.clip(spread, 0, 100),                # 6: 价差
            np.clip(obi, -1, 1),                    # 7: OBI           ← HFTFramework
            np.clip(momentum, -5, 5),              # 8: 动量比        ← HFTFramework
            np.clip(time_ratio, 0, 1),             # 9: 剩余时间
        ], dtype=np.float32)

        return state

    @staticmethod
    def action_to_gamma(action: int) -> float:
        """将动作索引转为 γ_multiplier 值"""
        return float(MarketMakingEnv.GAMMA_ACTIONS[action])

    @staticmethod
    def gamma_to_action(gamma_mult: float) -> int:
        """将 γ_multiplier 值转为最近的动作索引"""
        return int(np.argmin(np.abs(MarketMakingEnv.GAMMA_ACTIONS - gamma_mult)))


# ═══════════════════════════════════════════════════════════
#  快速验证
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    from data.collector import DataCollector

    print("=" * 55)
    print("  HFTFramework RL 环境验证")
    print("=" * 55)

    # 加载数据
    collector = DataCollector()
    df = collector.download_history(days=7)
    print(f"  数据: {len(df):,} 根K线\n")

    # 创建环境
    env = MarketMakingEnv(df, initial_cash=10_000, max_position_ct=10)
    print(f"  状态维度: {env.observation_space}")
    print(f"  动作维度: {env.action_space}")
    print(f"  γ 映射:   {list(env.GAMMA_ACTIONS)}")

    # 测试 step
    state = env.reset(max_episode_steps=100)
    print(f"\n  初始状态: {state}")

    total_reward = 0
    for i in range(10):
        action = np.random.randint(0, env.N_ACTIONS)
        state, reward, done, info = env.step(action)
        total_reward += reward
        gm = info["gamma_multiplier"]
        print(f"  Step {i+1}: action={action} (γ×{gm:.2f}) | "
              f"bid=${info['bid']:,.0f} ask=${info['ask']:,.0f} | "
              f"pos={info['position']:.0f} | ΔPnL={info['delta_pnl']:+.2f} | "
              f"fill: bid={info['bid_filled']} ask={info['ask_filled']}")

    print(f"\n  总奖励: {total_reward:+.2f}")
    print(f"  [OK] HFTFramework 环境正常")
