# 📊 量化交易系统总览

> 电脑内 3 套量化交易系统的完整索引

## 系统一览

| 项目 | 策略文档 | 源码 | 策略类型 | 交易所 |
|------|----------|------|----------|--------|
| Freqtrade CTA | [01-CTA](01-Freqtrade-CTA-Trend-Following.md) | `freqtrade-cta/` | CTA 趋势跟踪 | Binance |
| HFT Market Maker | [02-HFT](02-HFT-Market-Maker-OKX.md) | `hft-market-maker/` | A-S 高频做市 | OKX 现货 |
| OKX_bot | [03-RL](03-OKX-bot-Market-Making-RL.md) | `okx-bot/` | A-S 做市 + RL | OKX 合约 |

## 策略对比

| 维度 | Freqtrade CTA | HFT Market Maker | OKX_bot |
|------|:---:|:---:|:---:|
| **频率** | 日线 | 毫秒/秒级 | 分钟级 |
| **方向** | 多空双向 | 双边报价 | 双边报价 |
| **模型** | 多指标 Ensemble | Avellaneda-Stoikov | A-S + RL |
| **杠杆** | 10x | 10x | 10x |
| **风控** | ATR止损 + ADX过滤 | 三层防御体系 | Sortino + 日亏损熔断 |
| **模式** | 回测/仿真/实盘 | 模拟/实盘 | 模拟盘 |

## 源码结构

```
quant-strategies/
├── freqtrade-cta/          # CTA 趋势跟踪策略
│   ├── strategy/           # cta_strategy.py, cta_enhanced.py
│   ├── core/               # indicators.py, risk_manager.py
│   ├── TGbot/              # Telegram 远程控制
│   └── config.yaml
├── hft-market-maker/       # A-S 高频做市系统
│   ├── agents/             # 五层异步 Agent
│   ├── core/               # avellaneda_stoikov.py, bus.py
│   ├── backtest/           # 回测引擎
│   └── ui/                 # Streamlit Dashboard
└── okx-bot/                # RL 做市系统
    ├── models/             # rl_env.py, rl_train.py (DDQN)
    ├── backtest/           # strategy_as.py
    ├── live/               # executor.py, risk_manager.py
    └── config.py
```

## 注意事项

- `.env` 文件已排除，需自行创建并填入 API Key
- 模型权重文件 (`.pth`) 已排除
- 历史数据文件 (`.parquet`) 已排除
- 各项目需自行 `pip install -r requirements.txt` 并创建虚拟环境
