# 🤖 OKX_bot — 分钟级做市量化系统

## 目录

- [#项目概览](#项目概览)
- [#核心架构](#核心架构)
- [#策略体系](#策略体系)
- [#RL 强化学习引擎](#RL 强化学习引擎)
- [#实盘执行引擎](#实盘执行引擎)
- [#配置参数](#配置参数)
- [#运行指南](#运行指南)
- [#数据管理](#数据管理)
- [#研报资源](#研报资源)
- [#依赖清单](#依赖清单)

---

## 项目概览

基于 **OKX V5 API** 的分钟级做市量化交易系统，核心策略为 **A-S 做市 + RL 动态调参**。

| 属性 | 值 |
|------|-----|
| **位置** | `D:\OKX_bot\` |
| **交易所** | OKX (模拟盘) |
| **交易对** | BTC-USDT-SWAP (永续合约) |
| **模式** | 做市 (Market Making) |
| **杠杆** | 10x |
| **面值** | 0.01 BTC/张 |
| **利率** | Maker 0.020% / Taker 0.050% |
| **数据粒度** | 1分钟 K 线 |

## 核心架构

```
OKX_bot/
├── main.py              # CLI 统一入口
├── config.py            # 全局配置单例
├── backtest/
│   ├── engine.py        # 回测引擎
│   └── strategy_as.py   # A-S 做市策略 (584行)
├── models/
│   ├── rl_env.py        # RL 训练环境 (423行)
│   ├── rl_train.py      # DDQN 训练器
│   ├── best_model.pth   # 最佳模型
│   └── final_model.pth  # 最终模型
├── live/
│   ├── executor.py      # 实盘执行引擎 (662行)
│   ├── risk_manager.py  # 风险管理器
│   ├── db.py            # SQLite 持久化
│   ├── auto_iterator.py # 自动遍历迭代器
│   └── metrics.py       # 实时指标
├── data/
│   ├── collector.py     # 数据采集器
│   └── ohlcv_1m_*.parquet  # 1分钟K线 (90天+)
├── dashboard/
│   └── app.py           # Web Dashboard
└── 研报/                 # 70+ 份研报
```

## 策略体系

### 核心：A-S 做市策略

**文件**: `D:/OKX_bot/backtest/strategy_as.py`

```python
class ASStrategy:
    """
    Avellaneda-Stoikov 做市 — RL 动态调参版
    基于 Guéant (2017) 闭式近似 + HFTFramework (Falces 2022) RL 框架
    """
```

**核心创新**: RL 不直接输出报价，而是动态调整 `γ` (风险厌恶) 和 spread。

**状态空间** (10维 HFTFramework 特征):
```
0: inventory_ratio         持仓/最大持仓 [-1, 1]
1: cash_ratio              现金/初始现金 [0, 2]
2: price_change_1m         1分钟价格变化率
3: price_change_5m         5分钟价格变化率
4: volatility_5m           5分钟波动率（年化）
5: volatility_percentile   波动率分位数 [0, 1]
6: spread_bps              当前价差 (bps)
7: orderbook_imbalance     订单簿不平衡度 [-1, 1]
8: funding_rate            资金费率
9: time_ratio              剩余时间比例 [0, 1]
```

### 关键优化

| 优化 | 说明 |
|------|------|
| **RL 动态 γ** | 根据市场状态调整风险厌恶 → 间接控制报价 |
| **Sortino 奖励** | 下行惩罚 2x — 优先控制回撤 |
| **资金费率偏向** | `funding_bias: 0.2` — 持有正费率方向的头寸 |
| **GA 优化参数** | `gamma: 0.0529` — 遗传算法优化结果 |

## RL 强化学习引擎

**文件**: `D:/OKX_bot/models/rl_env.py` / `D:/OKX_bot/models/rl_train.py`

### 环境设计

```
MarketMakingEnv v2.0
├── 动作空间: 11 档 γ_multiplier (0.5 ~ 2.0)
├── 状态空间: 10 维 HFTFramework 特征
├── 奖励函数: Sortino-style (下行惩罚 2x)
└── 终止条件: 时间耗尽 / 现金耗尽 / 持仓超限
```

### 训练流程

```python
# 训练 300 轮
python main.py train --episodes 300 --cash 50000

# 使用 DDQN (Double DQN)
class DDQNTrainer:
    - 双 Q 网络 (online + target)
    - ε-greedy 探索 (衰减至 episodes)
    - 经验回放 (Replay Buffer)
    - 定期 target 网络同步
```

### 训练模型

| 模型 | 文件 |
|------|------|
| 最佳模型 | `models/best_model.pth` |
| 最终模型 | `models/final_model.pth` |

## 实盘执行引擎

**文件**: `D:/OKX_bot/live/executor.py`

### 主循环

```
每个 tick (分钟级):
1. 获取最新 K 线数据
2. 构建 MarketState + PortfolioState
3. RL 模型推理 → γ_multiplier
4. A-S 模型生成报价 (bid, ask)
5. 风险检查 (RiskManager)
6. 撤旧单 → 挂新单 (post_only)
7. 记录 metrics → SQLite
```

### 风险管理

| 机制 | 默认值 | 说明 |
|------|--------|------|
| 最大持仓 | 5 张 | 名义 $5,000 (10x) |
| 日亏损上限 | $100 | 触发后当日停止 |
| 保证金模式 | 全仓 (cross) | 10x 杠杆 |
| 止损 | 动态 | 基于 ATR |

### 后台守护

```bash
python watchdog.py   # 进程守护：崩溃自动重启
python run_24h.py    # 24h 持续运行
```

## 配置参数

**文件**: `D:/OKX_bot/config.py`

```python
class Config:
    # API
    API_KEY / SECRET_KEY / PASSPHRASE  # .env 加载

    # 交易
    TRADING_PAIR = "BTC/USDT"
    INITIAL_CAPITAL = 10000
    MAX_POSITION_CT = 5          # 最大 5 张
    MAX_DAILY_LOSS_USD = 100    # 日亏损上限 $100
    LEVERAGE = 10                # 10x 杠杆

    # 做市参数
    MM_MIN_SPREAD_BPS = 6       # 最小 6bps
    MM_MAX_SPREAD_BPS = 400     # 最大 400bps
    MM_GAMMA = 0.0529           # GA 优化
    MM_KAPPA = 500.0            # 高 κ → ~40bps 基础价差
    MM_FUNDING_BIAS = 0.2       # 资金费率偏向
```

---

## 运行指南

### CLI 命令总览

```bash
cd D:\OKX_bot
venv\Scripts\activate        # 激活虚拟环境

python main.py download      # 下载历史数据 (30天)
python main.py backtest      # A-S 策略回测
python main.py train         # 训练 RL 模型
python main.py backtest-rl   # RL 模型回测
python main.py live          # 启动实盘做市 ⚡
python main.py test          # API 连接测试
python main.py info          # 系统信息
```

### 多策略并行

```bash
# 同时运行多个策略实例
python run_all.py             # 启动所有
python run_live_spot.py       # 现货做市
python run_live_swap.py       # 合约做市
python auto_pipeline.py       # 自动流水线
```

---

## 数据管理

**目录**: `data/`

90+ 天 1 分钟 BTC-USDT K 线数据 (Parquet 格式)

```
data/
├── ohlcv_1m_BTC_USDT_20260301.parquet
├── ohlcv_1m_BTC_USDT_20260302.parquet
├── ...
└── ohlcv_1m_BTC_USDT_20260601.parquet   (90+ 文件)
```

**采集器**: `D:/OKX_bot/data/collector.py`
```python
class DataCollector:
    - 从 OKX 拉取历史 1m K 线
    - 按天存储为 Parquet (列式压缩)
    - 支持增量更新
```

---

## 研报资源

**目录**: `研报/`

| 分类 | 数量 | 来源 |
|------|------|------|
| 高频研报 1 | 53 篇 | 2013-2020，各券商金工 |
| 高频研报 2 | 42 篇 | 2021-2022，各券商金工 |
| 中金多因子 | 10 篇 | 中金量化多因子系列 |

**重点推荐**:
- 海通证券 (19篇) — 高频因子系列
- 长江证券 (14篇) — 基础因子研究系列
- 广发证券 (9篇) — 高频数据因子系列
- 中金公司 (10篇) — 多因子手册

---

## 依赖清单

```
ccxt              — 多交易所统一 API
numpy / pandas    — 数据处理
pyarrow           — Parquet 文件
duckdb            — 嵌入式分析数据库
torch             — RL 模型训练
orjson            — 快速 JSON
loguru            — 结构化日志
websockets        — WebSocket 实时数据
python-dotenv     — .env 环境变量
```

---

## 📐 数学模型与公式

### 1. A-S 做市模型 (RL 增强版)

基础 A-S 模型的 RL 增强形式：

**RL 调整后的有效风险厌恶**:
$$\gamma_{eff} = \gamma \cdot m_{\gamma} \quad m_{\gamma} \in [0.5, 2.0]$$

其中 $m_{\gamma}$ 为 DDQN 网络输出的 $\gamma$ 乘数。

**保留价格 (含资金费率偏向)**:
$$r = S - q_{btc} \cdot \gamma_{eff} \cdot \sigma^2 \cdot T + f_{bias}$$

$$f_{bias} = -f \cdot \phi \cdot S$$

其中:
- $f$ = 资金费率 (每8h)
- $\phi = 0.2$ = 资金费率偏向系数
- $T = 1.0s$ = 时间范围

**最优价差 (RL 调整)**:
$$\delta_{half} = \frac{bps_{base}}{10000} \cdot S \cdot m_{\gamma} \cdot m_{spread} \cdot v_{ratio}$$

$$v_{ratio} = \max\left(0.8, \min\left(2.0, \frac{\sigma \cdot \sqrt{365 \cdot 24 \cdot 12}}{0.60} \cdot 0.3\right)\right)$$

**库存偏移 (HFTFramework 增强)**:
$$skew = -\frac{q}{q_{max}} \cdot \delta_{half} \cdot (2.0 + OBI \cdot 1.5)$$

**最终报价**:
$$\begin{aligned} bid &= r - \delta_{half} + skew - fee_{maker} \cdot S \\ ask &= r + \delta_{half} + skew - fee_{maker} \cdot S \end{aligned}$$

**手续费保护**:
$$\delta_{half} \geq fee_{roundtrip} \cdot S = 0.04\% \cdot S$$

### 2. DDQN 强化学习

**状态空间** (10维 $\in \mathbb{R}^{10}$):
$$\mathbf{s}_t = \begin{bmatrix} \frac{q}{q_{max}} & \frac{cash}{cash_0} & r_{1m} & r_{5m} & \sigma_{5m} & \sigma_{pct} & bps & OBI & f & \frac{t}{T} \end{bmatrix}^T$$

**动作空间**: 11 档 $\gamma$ 乘数
$$\mathbf{a} \in \{0.5, 0.65, 0.8, 0.9, 1.0, 1.1, 1.3, 1.5, 1.7, 1.9, 2.0\}$$

**奖励函数 (Sortino-style)**:
$$R_t = \Delta PnL_t - \lambda \cdot \max(0, -\Delta PnL_t)$$

- $\lambda = 1.0$ → 下行惩罚 2x（标准 Sortino）
- $\Delta PnL_t = PnL_t - PnL_{t-1}$

**DDQN 目标**:
$$y_t = R_t + \gamma \cdot Q_{\theta^-}\left(s_{t+1}, \arg\max_a Q_\theta(s_{t+1}, a)\right)$$

**损失函数**:
$$L(\theta) = \mathbb{E}\left[\left(y_t - Q_\theta(s_t, a_t)\right)^2\right]$$

**网络结构**:
```
Input(10) → Linear(128) → ReLU → Linear(128) → ReLU → Linear(11)
```

参数: He 初始化, Adam optimizer, lr=0.001

### 3. 多层级报价

$$\delta_{level}(l) = \delta_{base} \cdot (0.5 + 0.5l)$$

$$q_{level}(l) = q_{base} \cdot (0.3 + 0.35l)$$

| Level | 价差倍率 | 规模倍率 | 策略意图 |
|:---:|:---:|:---:|------|
| 1 (激进) | 0.5× | 0.3× | 抢优质成交 |
| 2 (标准) | 1.0× | 1.0× | 核心报价 |
| 3 (保守) | 1.5× | 1.5× | 清库存/吃大单 |

### 4. 风控数学模型

**日亏损熔断**:
$$trade\_allowed = DD_{daily} > -\$100 \text{ ? True : False}$$

**回撤熔断**:
$$DD_t = \frac{Peak - Equity_t}{Peak} > 5\% \rightarrow \text{停止}$$

**指数退避**:
$$wait = \min(2^{n_{fail}}, 300) \text{ seconds}$$

**仓位限制**:
$$|q_{new}| = |q_{current} + \Delta q| \leq 5 \text{ contracts}$$

### 5. 绩效指标

**Sortino Ratio** (RL 优化目标):
$$Sortino = \frac{\bar{r}}{\sqrt{\frac{1}{n}\sum_{i=1}^{n} \min(r_i, 0)^2}}$$

**PnL 分解**:
$$PnL_{total} = \underbrace{\sum (ask_i - bid_i) \cdot fill_i}_{spread\ capture} + \underbrace{\Delta position \cdot \Delta price}_{inventory} - \underbrace{\sum fees}_{cost}$$

---

## 📚 完整论文参考

| 年份 | 作者 | 标题 | 贡献 |
|------|------|------|------|
| 2008 | **Avellaneda & Stoikov** | *High-frequency trading in a limit order book* | A-S 做市基础模型 |
| 2013 | **Mnih et al.** | *Playing Atari with Deep Reinforcement Learning* | DQN 架构基础 |
| 2015 | **van Hasselt, Guez & Silver** | *Deep Reinforcement Learning with Double Q-Learning* | DDQN：解耦 action selection 和 evaluation |
| 2017 | **Guéant** | *Optimal market making* | A-S 有限时间范围扩展 |
| 2020 | **Spooner & Savani** | *Robust Market Making via Adversarial RL* | 对抗 RL 做市框架 |
| 2022 | **Falces Marin et al.** | *HFTFramework: A Reinforcement Learning Framework for Market Making* | 10维 HFT 状态空间、RL 动态调参 |
| 2022 | **Ganesh et al.** | *Reinforcement Learning for Market Making in Crypto* | 加密货币做市 RL 应用 |
| 2023 | **Sadighian** | *Deep Reinforcement Learning in Cryptocurrency Market Making* | Sortino 奖励、多层级报价 |

---

## 相关链接

- [Freqtrade CTA 交易系统](Freqtrade%20CTA%20交易系统.md)
- [HFT Market Maker - OKX](HFT%20Market%20Maker%20-%20OKX.md)
