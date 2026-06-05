# ⚡ HFT Market Maker — OKX 五层做市系统

## 目录

- [#项目概览](#项目概览)
- [#系统架构](#系统架构)
- [#五层 Agent 详解](#五层 Agent 详解)
- [#Avellaneda-Stoikov 模型](#Avellaneda-Stoikov 模型)
- [#三层防御体系](#三层防御体系)
- [#配置参数](#配置参数)
- [#运行指南](#运行指南)
- [#学术参考](#学术参考)

---

## 项目概览

基于 **Python asyncio** 协程的五层异步高频做市系统，实现 **Avellaneda-Stoikov 最优报价模型**，对接 **OKX V5 API**。

| 属性 | 值 |
|------|-----|
| **位置** | `D:\HTF-OKX\hft_maker\` |
| **架构** | 5 层异步 Agent 流水线 |
| **交易对** | BTC-USDT (现货) |
| **模型** | Avellaneda-Stoikov (2008) |
| **模式** | 模拟盘 / 实盘 可选 |
| **杠杆** | 10x 全仓 |
| **UI** | Streamlit Dashboard |

## 系统架构

```
┌──────────┐  ┌───────────┐  ┌────────────┐  ┌─────────────┐  ┌──────────┐
│DataAgent │→│FactorAgent│→│PricingAgent│→│ExecutionAgent│  │RiskAgent │
│(Layer 1) │  │ (Layer 2) │  │  (Layer 3) │  │  (Layer 4)  │  │(Layer 5) │
└────┬─────┘  └─────┬─────┘  └──────┬─────┘  └──────┬──────┘  └────┬─────┘
     │              │              │               │              │
     ▼              ▼              ▼               ▼              ▼
┌──────────────────────────────────────────────────────────────────────┐
│             DataBus (asyncio.Queue × 4)                               │
│  orderbook_queue → factor_queue → quote_queue → risk_queue            │
└──────────────────────────────────────────────────────────────────────┘
```

**数据流**: 每个 Agent 是独立协程，通过异步队列串联：
1. `DataAgent` 将 OrderBook 快照推入 `orderbook_queue`
2. `FactorAgent` 消费快照，计算因子后推入 `factor_queue`
3. `PricingAgent` 消费因子 + 风控信号，生成报价推入 `quote_queue`
4. `ExecutionAgent` 消费报价 → 下单；`RiskAgent` 独立监听 → 发风控指令

---

## 五层 Agent 详解

### Layer 1: DataAgent — 数据采集

**文件**: `agents/data.py`

- 🔗 通过 OKX WebSocket 订阅 `books` + `tickers`
- 📦 维护本地 OrderBook 快照缓冲区 (`snapshot_buffer`)
- ⏱ 超时 30s 无数据则触发告警

### Layer 2: FactorAgent — 因子计算

**文件**: `agents/factor.py`

计算关键市场微观结构因子：

| 因子 | 公式 | 用途 |
|------|------|------|
| **OBI** | `(BidVol - AskVol) / (BidVol + AskVol)` | 订单簿不平衡度 [-1,1] |
| **Microprice** | `加权中价` | 优于 mid_price 的公允价值估计 |
| **Mid Price** | `(BestBid + BestAsk) / 2` | 基准价格 |

### Layer 3: PricingAgent — 报价生成

**文件**: `agents/pricing.py`

```python
报价管线:
1. base = microprice (if available) else mid_price
2. adjusted_mid = base + c1 × obi_smooth × base
3. adjusted_mid = adjusted_mid − skew × adjusted_mid
4. spread = max(tick_size, adjusted_mid × spread_bps / 10000)
5. bid / ask = floor / ceil 到 tick_size 整数倍
```

**门控条件**：任一不满足则跳过本轮
- `obi_smooth` 为 None（窗口数据不足）
- `risk.status != "normal"`（风控禁止交易）

### Layer 4: ExecutionAgent — 订单执行

**文件**: `agents/execution.py`

- 🔄 定时轮询报价 (间隔可配)
- 🛡️ 盘口保护：偏离阈值触发撤单重挂
- 📬 `post_only` 模式：确保吃 maker 费率
- ⏰ TTL 超时自动撤单

### Layer 5: RiskAgent — 风险管理

**文件**: `agents/risk.py`

| 风控机制 | 阈值 | 触发动作 |
|----------|------|----------|
| 库存监控 | 动态 | Skew 偏移报价 |
| 波动率熔断 | `vol > 0.003` | 停止交易 + 冷却 |
| 日内回撤熔断 | `> 0.5%` | 强制平仓 |
| 止盈 | `+$0.2/单` | 市价平仓 |

---

## Avellaneda-Stoikov 模型

**文件**: `core/avellaneda_stoikov.py`

基于 **Avellaneda & Stoikov (2008)** 最优做市闭式解：

```
Reservation Price:
  r = s − q × γ × σ² × τ

Optimal Spread:
  δ = γ × σ² × τ + (2/κ) × ln(1 + κ/γ)
```

| 参数 | 含义 | 默认值 |
|------|------|--------|
| `γ` | 风险厌恶系数 | 0.15 |
| `σ` | 波动率（自适应估计） | ~1 bps |
| `κ` | 订单到达强度 (Poisson) | 0.5 |
| `τ` | 时间范围 (秒) | 60s |

**直觉**: 
- 持有多头 → reservation 偏低 → bid/ask 偏低 → 倾向卖出
- 持有空头 → reservation 偏高 → bid/ask 偏高 → 倾向买入
- 波动率越大 → spread 越大 → 保护做市商

---

## 三层防御体系

在基础 A-S 模型之上，实盘/模拟盘启用的三层保护：

### L1: 非线性 Skew（`enable_nonlinear_skew`）

趋势市中 skew 放大 — 防止逆势累积仓位
- `skew_power = 2.0`（平方非线性）
- `skew_boost = 1.5`（过渡态额外倍率）

### L2: 不对称 Spread（`enable_asymmetric_spread`）

过渡态中逆势侧加宽价差
- 逆势侧 spread 倍率 `×1.5`
- 顺势侧 spread 收紧 `×0.7`

### L3: To-Quote-or-Not（`enable_trend_breaker`）

湍流态（高波动+强趋势）停止挂单
- 波动率分位数 > 90%
- 趋势斜率 > 2e-6

---

## 配置参数

**文件**: `config.py`

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `symbol` | `BTC-USDT` | OKX 现货格式 |
| `tick_size` | `0.1` | 最小价格变动 |
| `order_size` | `0.001` | 每笔下单 BTC 数量 |
| `obi_depth` | `5` | OBI 计算深度 |
| `window_size` | `100` | 滑动窗口大小 |
| `c1` | `0.0003` | IStar 模型系数 |
| `spread_bps` | `2.0` | 基础买卖价差 (bps) |
| `skew_factor` | `0.0002` | 库存偏移系数 |
| `refresh_interval` | `1.0s` | 报价刷新间隔 |
| `ttl` | `10.0s` | 订单生存时间 |
| `max_drawdown` | `0.5%` | 日内最大回撤 |
| `dry_run` | `True` | 只打印意图不真下单 |

---

## 运行指南

### 启动

```bash
cd D:\HTF-OKX\hft_maker

# 安装依赖
pip install -r requirements.txt

# 设置环境变量
set OKX_API_KEY=your-key
set OKX_API_SECRET=your-secret
set OKX_PASSPHRASE=your-passphrase

# 模拟盘 dry-run（不真实下单）
python main.py

# 模拟盘实单
python main.py --live

# 实盘
python main.py --live --no-demo

# UI 仪表盘（另开终端）
streamlit run ui/dashboard.py
```

### 运行测试

```bash
python -m pytest tests/ -v
```

### 优雅退出

`Ctrl+C` → 撤所有挂单 → 打印 PnL 汇总 → 优雅退出

---

---

## 📐 数学模型与公式

### 1. Avellaneda-Stoikov 核心模型 (2008)

做市商面临库存风险，目标为最大化终端财富的指数效用：

$$V(s, x, q, t) = \max_{\delta^a, \delta^b} \mathbb{E}\left[ -\exp\left(-\gamma(X_T + q_T S_T)\right) \mid S_t = s, X_t = x, q_t = q \right]$$

**闭式解** (无限时间范围近似):

**保留价格 (Reservation Price)**:
$$r = s - q \cdot \gamma \cdot \sigma^2 \cdot \tau$$

**最优价差 (Optimal Spread)**:
$$\delta = \gamma \cdot \sigma^2 \cdot \tau + \frac{2}{\kappa} \cdot \ln\left(1 + \frac{\kappa}{\gamma}\right)$$

| 参数 | 含义 | 本项目值 |
|------|------|:---:|
| $\gamma$ | 风险厌恶系数 | 0.15 |
| $\sigma$ | 波动率 (自适应) | ~0.0001 |
| $\kappa$ | 订单到达强度 (Poisson $\lambda$) | 0.5 (自适应) |
| $\tau$ | 时间范围 | 60s |
| $q$ | 库存 (BTC) | 动态 |

**经济直觉**:
- $q > 0$ (多头) → $r < s$ → bid/ask 偏低 → 倾向卖出
- $q < 0$ (空头) → $r > s$ → bid/ask 偏高 → 倾向买入
- $\sigma \uparrow$ → $\delta \uparrow$ → 价差加宽 → 保护做市商
- $\kappa \uparrow$ → $\delta \downarrow$ → 价差收窄 → 竞争激烈

### 2. 自适应 Kappa 估计

订单到达率通过成交间隔动态更新：

$$\kappa_t = 0.7 \cdot \kappa_{t-1} + 0.3 \cdot \frac{1}{\bar{\Delta}_{fill}}$$

其中 $\bar{\Delta}_{fill}$ 为最近 20 笔成交的平均间隔。

### 3. OBI (Order Book Imbalance)

$$OBI_t = \frac{\sum_{i=1}^{d} V_i^b - \sum_{i=1}^{d} V_i^a}{\sum_{i=1}^{d} V_i^b + \sum_{i=1}^{d} V_i^a} \in [-1, 1]$$

- $d = 5$ = OBI 深度 (前 5 档)
- $V_i^b$ = 第 i 档买量，$V_i^a$ = 第 i 档卖量
- $OBI > 0$ = 买方压力 → 看涨信号
- $OBI < 0$ = 卖方压力 → 看跌信号

**平滑**: 滚动窗口平均: $\overline{OBI}_t = \frac{1}{w}\sum_{i=0}^{w-1} OBI_{t-i}$

### 4. Microprice (加权中价)

$$P_{micro} = \frac{V_1^a \cdot P_b + V_1^b \cdot P_a}{V_1^a + V_1^b}$$

第一档加权中价，比简单 mid price 更精确的公允价值。

### 5. 报价管线 (PricingAgent)

$$\begin{aligned} P_{base} &= P_{micro} \text{ (if available) else } P_{mid} \\ P_{adj} &= P_{base} + c_1 \cdot \overline{OBI} \cdot P_{base} \\ P_{res} &= P_{adj} - skew \cdot P_{adj} \\ spread &= \max(tick, \frac{P_{res} \cdot bps}{10000}) \\ bid &= \lfloor P_{res} - \frac{spread}{2} \rfloor_{tick} \\ ask &= \lceil P_{res} + \frac{spread}{2} \rceil_{tick} \end{aligned}$$

其中 $c_1 = 0.0003$ (IStar 衰减系数)。

### 6. 三层防御体系（数学形式）

**L1 非线性 Skew**:
$$skew = sign(q) \cdot \eta \cdot |q|^{p} \cdot \alpha_{trend}$$

- $p = 2.0$ (平方非线性)
- $\alpha_{trend} = 1.5$ (趋势态增强)
- 趋势判定: $|\overline{OBI}| > 0.3$

**L2 不对称 Spread**:
$$spread_{side} = \begin{cases} spread_{base} \cdot 0.7 & \text{顺势侧} \\ spread_{base} \cdot 1.5 & \text{逆势侧} \end{cases}$$

**L3 湍流停挂**:
$$trade\_allowed = \begin{cases} False & vol\_percentile > 90\% \land trend\_slope > 2\times 10^{-6} \\ True & otherwise \end{cases}$$

### 7. 风控熔断

$$\text{熔断} = \begin{cases} \text{冷却} & DD_{intraday} > 0.5\% \\ \text{冷却} & \sigma_t > 0.003 \\ \text{止盈} & PnL_{position} > \$0.2 \end{cases}$$

---

## 📚 完整论文参考

| 年份 | 作者 | 标题 | 贡献 |
|------|------|------|------|
| 2008 | **Avellaneda & Stoikov** | *High-frequency trading in a limit order book* | A-S 最优报价闭式解，reservation price + optimal spread |
| 2010 | **Avellaneda, Reed & Stoikov** | *Forecasting Prices from Level I Quotes in the Presence of Hidden Liquidity* | microprice 公式 |
| 2015 | **Cartea, Jaimungal & Penalva** | *Algorithmic and High-Frequency Trading* | OBI、市场微观结构、做市数学模型 |
| 2017 | **Guéant** | *Optimal market making* | 有限时间范围 A-S 模型扩展、库存约束 |
| 2019 | **Barzykin, Bergault & Guéant** | *Dealing with inventory risk* | 多级报价、非线性库存惩罚 |
| 2020 | **Bergault, Drissi & Guéant** | *Multi-asset market making* | 跨资产做市、相关性对冲 |

---

## 相关链接

- [Freqtrade CTA 交易系统](Freqtrade%20CTA%20交易系统.md)
- [OKX_bot 分钟级做市系统](OKX_bot%20分钟级做市系统.md)
