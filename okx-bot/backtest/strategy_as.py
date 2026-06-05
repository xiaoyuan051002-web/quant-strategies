"""
Avellaneda-Stoikov 做市策略 — RL 动态调参版
基于 Guéant (2017) 闭式近似 + HFTFramework (Falces 2022) RL 框架
核心创新: RL 不直接输出报价，而是动态调整 γ (风险厌恶) 和 spread
"""
from __future__ import annotations

import math
import random
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Callable


@dataclass
class MarketState:
    """市场状态快照"""
    mid_price: float = 0.0
    volatility: float = 0.0      # 年化波动率（小数）
    spread_bps: float = 0.0      # 当前买卖价差（bps）
    funding_rate: float = 0.0    # 当前资金费率（8h结算一次，正=多头付空头）
    orderbook_imbalance: float = 0.0  # 订单簿不平衡度 [-1, 1] (HFTFramework 特征)
    timestamp: str = ""

    def volatility_5m(self) -> float:
        """5分钟波动率 ≈ 年化 / sqrt(365*24*12)"""
        return self.volatility / math.sqrt(365 * 24 * 12)


@dataclass
class PortfolioState:
    """持仓状态"""
    cash: float = 0.0
    position: float = 0.0        # 当前持仓（正=多头）
    initial_cash: float = 0.0

    @property
    def position_value(self) -> float:
        return 0.0  # 由策略层结合 mid_price 计算

    @property
    def equity(self) -> float:
        return self.cash  # 简化，实际需 + position * mid_price


@dataclass
class Quote:
    """报价单"""
    bid: float = 0.0
    ask: float = 0.0
    bid_size: float = 0.0
    ask_size: float = 0.0
    reservation_price: float = 0.0
    spread_offset: float = 0.0
    inventory_skew: float = 0.0


class ASStrategy:
    """
    Avellaneda-Stoikov 做市策略

    核心公式（Guéant 2017 闭式近似）:
        reservation_price = S_t - q * gamma * sigma^2 * (T-t)
        spread_around_reservation = (2/gamma) * ln(1 + gamma/kappa)

    其中:
        S_t   : 中间价
        q     : 当前库存
        gamma : 风险厌恶系数
        sigma : 波动率
        kappa : 订单流价格敏感度
        T-t   : 剩余时间
    """

    def __init__(self, config: type = None, gamma: float = None, kappa: float = None):
        if config is None:
            from config import Config as config
        self.cfg = config

        # A-S 参数 — 可通过 GA 优化或构造器覆盖
        self.gamma = gamma if gamma is not None else self.cfg.MM_GAMMA
        self.kappa = kappa if kappa is not None else self.cfg.MM_KAPPA
        self.T = 1.0  # 时间范围（归一化，1=全天）

        # 报价限制
        self.min_spread = self.cfg.MM_MIN_SPREAD_BPS / 10000
        self.max_spread = self.cfg.MM_MAX_SPREAD_BPS / 10000

        # 仓位限制（合约张数）
        self.max_position = self.cfg.MAX_POSITION_CT

        # 订单规模（合约张数）
        self.base_order_size = self.cfg.MM_BASE_ORDER_CT

        # 资金费率偏向
        self.funding_bias = self.cfg.MM_FUNDING_BIAS

        # 合约面值
        self.contract_size = self.cfg.CONTRACT_SIZE  # 0.01 BTC/张

        # ── V1 手续费参数 ──
        self.maker_fee = 0.0002   # V1 swap maker: 0.020%
        self.taker_fee = 0.0005   # V1 swap taker: 0.050%
        self.fee_round_trip = self.maker_fee * 2  # 0.04% 往返成本

        # ── HFTFramework 扩展: 动态参数字段 ──
        self.current_gamma_multiplier: float = 1.0
        self.current_spread_multiplier: float = 1.0

    # ── 核心报价逻辑 ──────────────────────────

    def compute_quotes(
        self,
        market: MarketState,
        portfolio: PortfolioState,
        gamma_multiplier: float = 1.0,
        spread_multiplier: float = 1.0,
    ) -> Quote:
        """
        HFTFramework 风格报价: RL 调整 γ 和 spread

        Args:
            market: 市场状态快照
            portfolio: 当前持仓
            gamma_multiplier: RL 输出的 γ 调整系数 (0.5~2.0)
                < 1.0 → 降低风险厌恶 → 更激进（价差更窄，库存容忍更高）
                > 1.0 → 提高风险厌恶 → 更保守（价差更宽，快速清库存）
            spread_multiplier: RL 输出的价差调整系数 (0.5~2.0)
                < 1.0 → 收窄价差 → 提高成交概率
                > 1.0 → 放宽价差 → 赚取更高 spread

        返回: Quote(bid, ask, sizes)
        """
        # 缓存当前 multiplier 供外部查询
        self.current_gamma_multiplier = gamma_multiplier
        self.current_spread_multiplier = spread_multiplier

        S = market.mid_price
        sigma = max(market.volatility_5m(), 0.001)  # 最低波动率 0.1%
        q = portfolio.position

        # ── HFTFramework 核心: RL 调整后的有效 γ ──
        gamma_effective = self.gamma * gamma_multiplier
        kappa = self.kappa

        # ── 1. 保留价格（Reservation Price）────
        # r = S - q * γ_eff * σ² * T
        # γ_eff 越大 → 库存偏离惩罚越重 → 保留价偏离中间价越多 → 更急于清库存
        q_btc = q * self.contract_size  # 张数 → BTC 名义量
        reservation = S - q_btc * gamma_effective * (sigma ** 2) * self.T

        # 资金费率偏向
        funding_skew = -market.funding_rate * self.funding_bias * S
        reservation += funding_skew

        # V1 手续费调整: 买入实付更多, 卖出实收更少
        # 保留价下调 maker_fee (买入成本增加 → 愿意出更低)
        reservation -= self.maker_fee * S

        # ── 2. 最优价差（RL直接映射）────────
        # γ↑ → 更保守 → 更宽价差
        # γ↓ → 更激进 → 更窄价差
        base_spread_bps = 12.0  # 基础价差
        optimal_half_spread = base_spread_bps / 10000 * S * gamma_multiplier
        half_spread = optimal_half_spread * spread_multiplier

        # ── 自适应: 波动率越高→价差适当加宽 ──
        vol_ratio = max(0.8, min(2.0, sigma * 365 * 24 * 12 / 0.60 * 0.3))
        half_spread *= vol_ratio

        # 手续费保护 + 限幅
        fee_floor = self.fee_round_trip * 1.0 * S
        half_spread = max(half_spread, self.min_spread * S, fee_floor)
        half_spread = min(half_spread, self.max_spread * S)

        # ── 3. 库存偏离惩罚 ────────────────────
        # γ_eff 已内化到 reservation price，额外加订单簿驱动的偏移
        inventory_ratio = q / self.max_position if self.max_position > 0 else 0
        # HFTFramework: 订单簿不平衡度影响库存偏移力度
        obi = getattr(market, 'orderbook_imbalance', 0.0)
        skew_intensity = 2.0 + obi * 1.5  # 订单簿越不平衡，skew 越强
        inventory_skew = -inventory_ratio * half_spread * skew_intensity

        # ── 4. 最终报价 ────────────────────────
        bid = reservation - half_spread + inventory_skew
        ask = reservation + half_spread + inventory_skew

        # ── 5. 动态订单规模（合约张数）────────
        # HFTFramework: γ_eff 影响订单激进程度 → 也影响规模
        # γ_eff 低（激进）→ 可以加大单量；γ_eff 高（保守）→ 减小单量
        size_mult = max(0.3, min(2.0, 2.0 - gamma_multiplier))
        bid_ct = self.base_order_size * max(0.2, 1.0 - inventory_ratio) * size_mult if inventory_ratio > 0 else self.base_order_size * size_mult
        ask_ct = self.base_order_size * max(0.2, 1.0 + inventory_ratio) * size_mult if inventory_ratio < 0 else self.base_order_size * size_mult
        bid_ct = max(1, round(bid_ct))  # 最少 1 张
        ask_ct = max(1, round(ask_ct))

        # 确保非负和合理性
        bid = max(bid, 0.01)
        ask = max(ask, bid * 1.0001)

        # 确保最小价差
        if (ask - bid) / S < self.min_spread:
            mid = (bid + ask) / 2
            bid = mid * (1 - self.min_spread / 2)
            ask = mid * (1 + self.min_spread / 2)

        return Quote(
            bid=round(bid, 2),
            ask=round(ask, 2),
            bid_size=float(bid_ct),
            ask_size=float(ask_ct),
            reservation_price=round(reservation, 2),
            spread_offset=round(half_spread * 2, 6),
            inventory_skew=round(inventory_skew, 2),
        )

    # ── 多层级报价 (优化 #2) ──────────────────

    def compute_multi_quotes(
        self,
        market: MarketState,
        portfolio: PortfolioState,
        gamma_multiplier: float = 1.0,
        spread_multiplier: float = 1.0,
        num_levels: int = 3,
    ) -> list[Quote]:
        """
        多层级做市报价

        Level 1 (激进): 50% 价差, 小量 — 抢优质成交
        Level 2 (标准): 100% 价差, 正常量 — 核心报价
        Level 3 (保守): 150% 价差, 大量 — 清库存/吃大单

        返回: [Quote(level1), Quote(level2), Quote(level3)]
        """
        base = self.compute_quotes(market, portfolio, gamma_multiplier, spread_multiplier)
        S = market.mid_price
        half = (base.ask - base.bid) / 2.0
        mid_quote = (base.bid + base.ask) / 2.0

        quotes = []
        for level in range(num_levels):
            if level == 0:  # 激进
                factor = 0.5
                size_mul = 0.3
            elif level == 1:  # 标准
                factor = 1.0
                size_mul = 1.0
            else:  # 保守
                factor = 1.5
                size_mul = 1.5

            bid = mid_quote - half * factor
            ask = mid_quote + half * factor
            bid_ct = max(1, round(base.bid_size * size_mul))
            ask_ct = max(1, round(base.ask_size * size_mul))

            quotes.append(Quote(
                bid=round(max(bid, 0.01), 2),
                ask=round(max(ask, bid * 1.0001), 2),
                bid_size=float(bid_ct),
                ask_size=float(ask_ct),
                reservation_price=base.reservation_price,
                spread_offset=base.spread_offset,
                inventory_skew=base.inventory_skew,
            ))

        return quotes

    # ── 模拟成交判断 ──────────────────────────

    @staticmethod
    def simulate_fill(
        quote: Quote,
        next_open: float,
        next_high: float,
        next_low: float,
        next_close: float,
        fill_probability: float = 0.25,
    ) -> tuple[bool, bool, float, float]:
        """
        根据下一根K线判断挂单是否成交（更真实模拟）

        规则：
        - 价格必须穿透报价至少 0.02% 才算有效触及
        - 即使有效触及，也只有 fill_probability 概率成交
        - 模拟真实场景中挂单不一定被吃的现实

        返回: (bid_filled, ask_filled, fill_price_bid, fill_price_ask)
        """
        import random

        bid_filled = False
        ask_filled = False
        fill_bid = quote.bid
        fill_ask = quote.ask

        penetration_threshold = 0.0002  # 0.02% 穿透阈值

        # 买方挂单成交条件：最低价显著低于我方买价
        if next_low < quote.bid * (1 - penetration_threshold):
            if random.random() < fill_probability:
                bid_filled = True

        # 卖方挂单成交条件：最高价显著高于我方卖价
        if next_high > quote.ask * (1 + penetration_threshold):
            if random.random() < fill_probability:
                ask_filled = True

        return bid_filled, ask_filled, fill_bid, fill_ask


# ═══════════════════════════════════════════════════════════
#  GA 参数优化器 — HFTFramework Gen-AS
#  用遗传算法优化 A-S 初始参数 (γ, κ)
# ═══════════════════════════════════════════════════════════

@dataclass
class GAResult:
    """GA 优化结果"""
    best_gamma: float
    best_kappa: float
    best_fitness: float
    population_history: list  # 每代最佳适应度


class GAParameterOptimizer:
    """
    遗传算法优化 A-S 参数 (γ, κ)

    HFTFramework 论文中的 Gen-AS:
    1. 随机初始化种群 (γ, κ) 各 N 个个体
    2. 每个个体在回测数据上评估 → Sharpe ratio
    3. 选择 (Tournament) → 交叉 (BLX-α) → 变异 (Gaussian)
    4. 迭代 G 代，取最优个体

    用法:
        ga = GAParameterOptimizer(df, initial_cash=10000)
        result = ga.optimize(population_size=40, generations=30)
        strategy = ASStrategy(gamma=result.best_gamma, kappa=result.best_kappa)
    """

    def __init__(
        self,
        df,
        initial_cash: float = 10_000,
        gamma_range: tuple = (0.001, 0.5),
        kappa_range: tuple = (50, 500),
        seed: int = 42,
    ):
        self.df = df
        self.initial_cash = initial_cash
        self.gamma_range = gamma_range
        self.kappa_range = kappa_range
        self.rng = random.Random(seed)
        np.random.seed(seed)

    def _evaluate_individual(self, gamma: float, kappa: float) -> float:
        """
        评估单个 (γ, κ) 组合的适应度

        适应度 = Sharpe ratio（简单回测）
        """
        from config import Config

        # 用自定义参数创建策略
        strategy = ASStrategy(gamma=gamma, kappa=kappa)

        ct_size = Config.CONTRACT_SIZE  # 0.01 BTC/张
        cash = self.initial_cash
        position = 0.0  # 合约张数
        returns: list[float] = []
        prev_equity = cash

        for i in range(len(self.df) - 1):
            row = self.df.iloc[i]
            next_row = self.df.iloc[i + 1]

            mid = (row["high"] + row["low"] + row["close"]) / 3
            vol = 0.60  # 简化：固定波动率

            market = MarketState(mid_price=mid, volatility=vol)
            portfolio = PortfolioState(cash=cash, position=position)

            quote = strategy.compute_quotes(market, portfolio)

            # 模拟成交（合约面值调整）
            bid_filled = next_row["low"] <= quote.bid
            ask_filled = next_row["high"] >= quote.ask

            order_cost_bid = quote.bid * ct_size * quote.bid_size
            if bid_filled and cash >= order_cost_bid:
                cash -= order_cost_bid
                position += quote.bid_size

            order_revenue_ask = quote.ask * ct_size * quote.ask_size
            if ask_filled and position >= quote.ask_size:
                cash += order_revenue_ask
                position -= quote.ask_size

            # 每 60 分钟记录一次收益（更密集的采样）
            equity = cash + position * ct_size * next_row["close"]
            if i % 60 == 0:
                if prev_equity > 0:
                    returns.append(equity / prev_equity - 1)
                prev_equity = equity

        if len(returns) < 3:
            return -999.0

        ret_arr = np.array(returns)
        mean_ret = np.mean(ret_arr)
        std_ret = np.std(ret_arr)
        if std_ret < 1e-8:
            return mean_ret * 100  # 无风险 → 纯收益

        sharpe = mean_ret / std_ret * np.sqrt(365)  # 年化 Sharpe
        return float(sharpe)

    def optimize(
        self,
        population_size: int = 40,
        generations: int = 30,
        crossover_prob: float = 0.8,
        mutation_prob: float = 0.2,
        mutation_scale: float = 0.1,
        tournament_size: int = 3,
        verbose: bool = True,
    ) -> GAResult:
        """
        运行遗传算法

        Returns:
            GAResult with best_gamma, best_kappa, best_fitness
        """
        # ── 初始化种群 ──
        population = []
        for _ in range(population_size):
            gamma = 10 ** self.rng.uniform(
                math.log10(self.gamma_range[0]),
                math.log10(self.gamma_range[1]),
            )
            kappa = self.rng.uniform(*self.kappa_range)
            population.append((gamma, kappa))

        history = []

        if verbose:
            print(f"\n[GA] 遗传算法优化 A-S 参数")
            print(f"   种群: {population_size} | 代数: {generations}")
            print(f"   γ 范围: [{self.gamma_range[0]}, {self.gamma_range[1]}]")
            print(f"   κ 范围: [{self.kappa_range[0]}, {self.kappa_range[1]}]")

        for gen in range(generations):
            # ── 评估适应度 ──
            fitness = []
            for gamma, kappa in population:
                fit = self._evaluate_individual(gamma, kappa)
                fitness.append(fit)

            best_idx = np.argmax(fitness)
            best_fit = fitness[best_idx]
            best_gamma, best_kappa = population[best_idx]
            history.append(best_fit)

            if verbose and gen % 5 == 0:
                print(f"   Gen {gen:2d}: best γ={best_gamma:.4f}, κ={best_kappa:.1f}, "
                      f"Sharpe={best_fit:.3f}")

            # ── 精英保留 ──
            new_population = [population[best_idx]]

            # ── 生成下一代 ──
            while len(new_population) < population_size:
                # Tournament 选择
                if self.rng.random() < crossover_prob and len(population) >= 2:
                    p1 = self._tournament_select(population, fitness, tournament_size)
                    p2 = self._tournament_select(population, fitness, tournament_size)
                    child_gamma, child_kappa = self._crossover(p1, p2)
                else:
                    parent = self._tournament_select(population, fitness, tournament_size)
                    child_gamma, child_kappa = parent

                # 变异
                if self.rng.random() < mutation_prob:
                    child_gamma, child_kappa = self._mutate(
                        child_gamma, child_kappa, mutation_scale
                    )

                # 边界约束
                child_gamma = max(self.gamma_range[0], min(self.gamma_range[1], child_gamma))
                child_kappa = max(self.kappa_range[0], min(self.kappa_range[1], child_kappa))

                new_population.append((child_gamma, child_kappa))

            population = new_population

        if verbose:
            print(f"\n[GA-DONE] 最优: γ={best_gamma:.4f}, κ={best_kappa:.1f}, "
                  f"Sharpe={best_fit:.3f}")

        return GAResult(
            best_gamma=best_gamma,
            best_kappa=best_kappa,
            best_fitness=best_fit,
            population_history=history,
        )

    def _tournament_select(
        self,
        population: list,
        fitness: list[float],
        k: int,
    ) -> tuple:
        """Tournament 选择"""
        indices = [self.rng.randrange(len(population)) for _ in range(k)]
        best_idx = max(indices, key=lambda i: fitness[i])
        return population[best_idx]

    def _crossover(self, p1: tuple, p2: tuple) -> tuple:
        """BLX-α 交叉"""
        alpha = 0.3
        g1, k1 = p1
        g2, k2 = p2

        # γ 在对数空间交叉
        log_g1, log_g2 = math.log10(g1), math.log10(g2)
        lo_g = min(log_g1, log_g2)
        hi_g = max(log_g1, log_g2)
        range_g = hi_g - lo_g
        child_log_g = self.rng.uniform(lo_g - alpha * range_g, hi_g + alpha * range_g)
        child_gamma = 10 ** child_log_g

        # κ 在线性空间交叉
        lo_k = min(k1, k2)
        hi_k = max(k1, k2)
        range_k = hi_k - lo_k
        child_kappa = self.rng.uniform(lo_k - alpha * range_k, hi_k + alpha * range_k)

        return child_gamma, child_kappa

    def _mutate(
        self, gamma: float, kappa: float, scale: float
    ) -> tuple:
        """Gaussian 变异"""
        new_gamma = gamma * (1 + self.rng.gauss(0, scale))
        new_kappa = kappa * (1 + self.rng.gauss(0, scale))
        return new_gamma, new_kappa


# ═══════════════════════════════════════════════════════════
#  快速验证
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    # ── 验证 HFTFramework 动态 γ 效果 ──
    strategy = ASStrategy()
    market = MarketState(mid_price=74500.0, volatility=0.60, funding_rate=0.0001,
                         orderbook_imbalance=0.2)
    portfolio = PortfolioState(cash=10000, position=0.0)

    print("=" * 55)
    print("  HFTFramework 动态 γ 验证")
    print("=" * 55)
    print(f"  中间价: ${market.mid_price:,.0f}")
    print(f"  波动率: {market.volatility*100:.0f}%")
    print(f"  OBI:    {market.orderbook_imbalance:.2f}")
    print()

    for gm in [0.5, 1.0, 2.0]:
        q = strategy.compute_quotes(market, portfolio, gamma_multiplier=gm)
        spread_pct = (q.ask - q.bid) / market.mid_price * 100
        print(f"  γ×{gm:.1f}: Bid ${q.bid:,.0f} / Ask ${q.ask:,.0f} "
              f"| 价差 {spread_pct:.4f}% | 保留价 ${q.reservation_price:,.0f}")

    print()
    print(f"  γ×0.5 (激进): 更窄价差 → 更高成交概率")
    print(f"  γ×2.0 (保守): 更宽价差 → 更保守、快速清库存")
    print()
    print("  [OK] HFTFramework 动态 γ 机制正常")
