# HFT Market Maker — OKX Edition

基于 Python asyncio 的五层异步做市系统，对接 **OKX V5 API**。

## 架构

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────────┐    ┌───────────┐
│  DataAgent  │───▶│ FactorAgent  │───▶│ PricingAgent │───▶│ExecutionAgent │    │ RiskAgent │
│  (Layer 1)  │    │  (Layer 2)   │    │  (Layer 3)   │    │  (Layer 4)   │    │ (Layer 5) │
└─────────────┘    └──────────────┘    └──────────────┘    └───────────────┘    └───────────┘
      │                   │                   │                   │                  │
      ▼                   ▼                   ▼                   ▼                  ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│                              DataBus (asyncio.Queue × 4)                                  │
│  orderbook_queue ──▶ factor_queue ──▶ quote_queue ──▶ risk_queue                          │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

| Layer | Agent | 职责 |
|-------|-------|------|
| 1 | DataAgent | OKX WebSocket 订阅 books + tickers，维护本地订单簿 |
| 2 | FactorAgent | 计算 OBI、microprice、mid_price |
| 3 | PricingAgent | 生成双边报价（bid/ask），受风控 skew 约束 |
| 4 | ExecutionAgent | 定时轮询报价 → 盘口保护 → 撤单重挂（post_only） |
| 5 | RiskAgent | 库存监控 + 波动率熔断 + 日内盈亏熔断 |

## 环境变量

| 变量 | 说明 |
|------|------|
| `OKX_API_KEY` | OKX API Key |
| `OKX_API_SECRET` | OKX API Secret |
| `OKX_PASSPHRASE` | OKX API Passphrase |

## 启动

```bash
# 安装依赖
pip install -r requirements.txt

# 设置环境变量
export OKX_API_KEY="your-api-key"
export OKX_API_SECRET="your-api-secret"
export OKX_PASSPHRASE="your-passphrase"

# 启动（默认 dry_run=True，只打印不下单）
python main.py

# 实盘（需修改 config.py 中 dry_run=False）
python main.py
```

## 运行测试

```bash
python -m pytest tests/ -v
```

## 配置参数 (`config.py`)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `symbol` | `BTC-USDT` | 交易对（OKX 格式） |
| `tick_size` | `0.1` | 最小价格变动单位 |
| `order_size` | `0.001` | 每笔下单数量 (BTC) |
| `obi_depth` | `5` | OBI 计算深度（取前 N 档） |
| `window_size` | `100` | 滑动窗口大小 |
| `c1` | `0.0003` | IStar 模型衰减系数 |
| `spread_bps` | `1.0` | 基础买卖价差 (bps) |
| `skew_factor` | `0.0002` | 库存偏移系数 |
| `refresh_interval` | `1.0` | 执行层轮询间隔 (秒) |
| `ttl` | `3.0` | 订单生存时间 (秒) |
| `reprice_threshold` | `0.5` | 重新报价价格偏离阈值 (tick) |
| `max_drawdown` | `0.005` | 日内最大回撤 (0.5%) |
| `volatility_threshold` | `0.003` | 波动率熔断阈值 |
| `cool_down_period` | `60.0` | 风控冷却期 (秒) |
| `dry_run` | `True` | True=只打印意图不真实下单 |

## 项目结构

```
hft_maker/
├── main.py              # 启动入口 / 协程编排
├── config.py            # 参数集中管理
├── requirements.txt
├── README.md
├── agents/
│   ├── data_agent.py    # Layer 1 — OKX WebSocket
│   ├── factor_agent.py  # Layer 2 — 因子计算
│   ├── pricing_agent.py # Layer 3 — 报价生成
│   ├── execution_agent.py # Layer 4 — 订单管理
│   └── risk_agent.py    # Layer 5 — 风控熔断
├── core/
│   ├── bus.py           # 异步数据总线 (asyncio.Queue)
│   └── models.py        # 数据结构 (dataclass)
└── tests/
    ├── conftest.py       # 共享 fixtures
    ├── test_obi.py       # OBI 计算
    ├── test_microprice.py # 微价格
    ├── test_pricing_guard.py # 盘口保护
    └── test_skew.py      # 库存偏移
```

## 日志

- 控制台 + `logs/hft_maker.log` 双输出
- 格式: `2025-01-15 14:30:00 [agent_name] LEVEL message`
- 每 30 秒心跳：各 Agent 存活状态 + buffer 长度 + 当日 PnL

## 退出

`Ctrl+C` → 撤销所有挂单 → 打印 PnL 汇总 → 优雅退出
