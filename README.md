# 📊 量化交易系统总览

> 电脑内 3 套量化交易系统的完整索引

## 系统一览

| 项目 | 位置 | 策略类型 | 交易所 | 特点 |
|------|------|----------|--------|------|
| [Freqtrade CTA 交易系统](Freqtrade%20CTA%20交易系统.md) | `D:\freqbot\` | CTA 趋势跟踪 | Binance | 学术优化、多空+杠杆 |
| [HFT Market Maker - OKX](HFT%20Market%20Maker%20-%20OKX.md) | `D:\HTF-OKX\hft_maker\` | A-S 高频做市 | OKX 现货 | 五层异步架构 |
| [OKX_bot 分钟级做市系统](OKX_bot%20分钟级做市系统.md) | `D:\OKX_bot\` | A-S 做市 + RL | OKX 合约 | DDQN 强化学习 |

## 策略对比

| 维度 | Freqtrade CTA | HFT Market Maker | OKX_bot |
|------|:---:|:---:|:---:|
| **频率** | 日线 | 毫秒/秒级 | 分钟级 |
| **方向** | 多空双向 | 双边报价 | 双边报价 |
| **模型** | 多指标 Ensemble | Avellaneda-Stoikov | A-S + RL |
| **杠杆** | 10x | 10x | 10x |
| **风控** | ATR止损 + ADX过滤 | 三层防御体系 | Sortino + 日亏损熔断 |
| **模式** | 回测/仿真/实盘 | 模拟/实盘 | 模拟盘 |

## 共享资源

| 资源 | 位置 |
|------|------|
| Freqtrade 框架 | `D:\Freqtrade\` |
| 研报库 (95篇) | `D:\OKX_bot\研报\` |
| Binance 客户端 | `D:\Binance\Binance.exe` |
| MT5 平台 | `D:\MT5\terminal64.exe` |

## 数据文件

| 数据 | 位置 | 粒度 |
|------|------|------|
| BTC/USDT 日线 | `D:\freqbot\user_data\data\BTC_USDT_1d.parquet` | 1d |
| BTC/USDT 1h (2026) | `D:\freqbot\user_data\data\BTC_USDT_1h_2026.parquet` | 1h |
| BTC-USDT OKX 1m (90天+) | `D:\OKX_bot\data\ohlcv_1m_*.parquet` | 1m |
| BTC-USDT 合成数据 | `D:\HTF-OKX\hft_maker\data\BTC-USDT_synth_*.npz` | 1H/5H/1W |

## 虚拟环境

| 项目 | venv 路径 |
|------|-----------|
| Freqtrade Bot | `D:\freqbot\.venv\` |
| Freqtrade TG Bot | `D:\freqbot\TGbot\venv\` |
| OKX_bot | `D:\OKX_bot\venv\` |

---

## 快速启动

```bash
# Freqtrade CTA 回测
D:\freqbot\.venv\Scripts\activate && python main.py -m backtest

# HFT Market Maker (模拟盘)
python D:\HTF-OKX\hft_maker\main.py

# OKX_bot 实盘做市
D:\OKX_bot\venv\Scripts\activate && python main.py live

# TG Bot 远程控制
D:\freqbot\TGbot\venv\Scripts\activate && python bot.py
```
