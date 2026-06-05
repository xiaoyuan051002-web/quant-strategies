"""
HFT Market Maker — 所有参数集中管理
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class HFTConfig:
    """交易系统全部配置参数（OKX 版本）。"""

    # --- 交易标的 ---
    symbol: str = "BTC-USDT"         # OKX 现货格式
    tick_size: float = 0.1           # BTC-USDT 最小价格变动

    # --- 下单参数 ---
    order_size: float = 0.001        # 每笔 BTC 数量（一级）

    # --- 多级挂单 ---
    quote_levels: int = 5            # 单边挂单档数
    level_spread_step: float = 1.0   # 每档额外价差 (bps)
    level_size_mult: float = 1.5     # 每档数量倍增

    # --- Order Book ---
    obi_depth: int = 5              # Order Book Imbalance 计算深度

    # --- 因子计算 ---
    window_size: int = 100          # 滑动窗口大小
    c1: float = 0.0003              # IStar 模型衰减系数

    # --- 定价参数 ---
    spread_bps: float = 2.0         # 基础买卖价差 (bps) — 回测 5000笔/周         # 基础买卖价差 (bps)         # 基础买卖价差 (bps)
    skew_factor: float = 0.0002     # 库存偏移系数

    # --- 执行参数 ---
    refresh_interval: float = 1.0   # 报价刷新间隔 (秒)
    ttl: float = 10.0               # 订单生存时间 (秒) — 减少无效撤单
    reprice_threshold: float = 2.0  # 重新报价阈值 (tick) — 容忍更大偏差

    # --- 风控参数 ---
    max_drawdown: float = 0.005
    volatility_threshold: float = 0.003
    cool_down_period: float = 60.0  # 冷却期 (秒)

    # --- 止盈 ---
    take_profit_per_order: float = 0.2  # 持仓浮盈达到此金额即市价平仓止盈 (USDT)

    # --- OKX 专用 ---
    passphrase: str = ""            # API 密码短语（在环境变量中设置）

    # --- 模拟盘 + 杠杆 ---
    use_demo: bool = True           # True=模拟盘 (flag="1")；False=实盘 (flag="0")
    leverage: int = 10              # 杠杆倍数
    margin_mode: str = "cross"      # 保证金模式：cross=全仓 / isolated=逐仓

    # --- 三层防御参数（实盘/模拟盘启用） ---
    # L1: 非线性 Skew — 趋势市中 skew 放大
    enable_nonlinear_skew: bool = True
    skew_power: float = 2.0         # 非线性指数 (2=平方)
    skew_boost: float = 1.5         # 过渡态额外倍率
    # L2: 不对称 Spread — 过渡态逆势侧加宽
    enable_asymmetric_spread: bool = True
    spread_asymmetry: float = 1.5   # 逆势侧 spread 倍率
    spread_tighten: float = 0.7     # 顺势侧 spread 收紧
    # L3: To-Quote-or-Not — 湍流态停挂
    enable_trend_breaker: bool = True
    breaker_vol_percentile: float = 90.0  # 湍流波动率分位数阈值
    breaker_trend_threshold: float = 2e-6  # 趋势斜率阈值

    # --- 运行模式 ---
    dry_run: bool = True            # True=只打印意图不真实下单；False=实盘


# 全局单例
cfg = HFTConfig()
