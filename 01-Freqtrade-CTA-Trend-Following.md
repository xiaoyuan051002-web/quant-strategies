# 🏦 Freqtrade CTA 趋势跟踪交易系统文档

## 目录

- [#项目概览](#项目概览)
- [#目录结构](#目录结构)
- [#策略设计](#策略设计)
- [#风险管理](#风险管理)
- [#技术指标](#技术指标)
- [#配置文件](#配置文件)
- [#运行指南](#运行指南)
- [#TG Bot 远程控制](#TG Bot 远程控制)
- [#学术文献参考](#学术文献参考)
- [#回测结果](#回测结果)

---

## 项目概览

一个基于 **Freqtrade** 框架的 BTC/USDT **CTA 趋势跟踪交易机器人**，支持多空双向交易和最高 10x 杠杆。

| 属性 | 值 |
|------|-----|
| **位置** | `D:\freqbot\` |
| **框架** | Freqtrade (`D:\Freqtrade\`) |
| **交易对** | BTC/USDT |
| **策略类型** | Multi-Timeframe CTA Trend Following |
| **做空** | ✅ 支持 |
| **杠杆** | 最高 10x |
| **交易所** | Binance (USDT合约) |
| **环境** | 独立 `.venv` 虚拟环境 |
| **远程控制** | Telegram Bot (`D:\freqbot\TGbot\`) |

## 目录结构

### 📁 D:\freqbot — 主项目目录

```
freqbot/
├── venv/                    # 虚拟环境
├── config.yaml              # 主配置文件
├── .env                     # 环境变量 (API Key等)
├── .env.example             # 环境变量模板
├── requirements.txt         # Python 依赖
├── main.py                  # 主入口 (回测/实盘/优化)
├── compare_strategies.py    # 策略对比工具
├── optimize_enhanced.py     # 增强版优化
├── run_final_backtest.py    # 最终回测脚本
├── core/
│   ├── indicators.py        # 纯 Python 技术指标
│   ├── risk_manager.py      # 风险管理模块
│   └── data_generator.py    # 模拟数据生成器
├── strategy/
│   ├── cta_strategy.py      # 基础CTA策略
│   └── cta_enhanced.py      # 学术优化增强版策略 ⭐
├── TGbot/
│   ├── bot.py               # Telegram Bot 主程序
│   ├── .env                 # Bot 环境变量
│   ├── requirements.txt     # Bot 依赖
│   ├── start.bat            # Windows 启动脚本
│   └── venv/                # Bot 虚拟环境
└── user_data/
    ├── backtest_results/    # 回测结果图表和报告
    ├── data/                # 历史K线数据 (.parquet)
    ├── logs/                # 运行日志
    └── hyperopt_results/    # 参数优化结果
```

### 📁 D:\Freqtrade — Freqtrade 框架

完整的 Freqtrade 开源框架源码，包含：
- 交易所 API 层
- Docker 部署配置
- 完整的策略回测引擎
- Hyperopt 超参数优化
- 文档和示例

---

## 策略设计

### 基础策略: `strategy/cta_strategy.py`

**文件**: `D:/freqbot/strategy/cta_strategy.py`

```python
class MultiTF_CTA_Strategy:
    """
    多时间框架 CTA 趋势跟踪策略
    三级信号 Ensemble: 快/中/慢
    """
```

**核心设计**:
1. **多时间框架信号 Ensemble**
   - 🟡 **快速信号** (30%): Donchian Channel 突破 (period=10) → 捕捉快速趋势
   - 🟠 **中速信号** (35%): EMA 交叉 (EMA20 / EMA80) → 确认趋势方向
   - 🔴 **慢速信号** (35%): Donchian Channel 慢速 (period=50) → 过滤噪音

2. **市场状态过滤器** — 基于 ADX
   - ADX > 25 → 趋势市场（全仓）
   - ADX 20~25 → 弱趋势（半仓）
   - ADX < 20 → 震荡市（空仓）

3. **波动率目标仓位管理** — ATR 驱动
   - 仓位 = `(资本 × 风险比例) / (ATR × 止损倍数)`
   - 每笔交易风险固定为资本的 2%

4. **Chandelier Exit 追踪止损**
   - 多仓: `最高价(22) - ATR × 2.0`
   - 空仓: `最低价(22) + ATR × 2.0`

### 增强策略: `strategy/cta_enhanced.py` ⭐

**文件**: `D:/freqbot/strategy/cta_enhanced.py`

基于 2024-2025 最新学术文献的 5 项关键优化：

| 优化 | 参考文献 | 说明 |
|------|----------|------|
| **连续仓位** | Valeyre (2025) | `tanh(ensemble)` 替代二元 long/flat/short |
| **分批止盈** | Zakamulin & Giner (2024) | 50% 止盈 + 50% 追踪止损 |
| **波动率自适应信号** | Wu et al. (2025) | 高波动需要更强确认信号 |
| **回撤自适应仓位** | Tzotchev (2024) | 回撤时减仓，恢复时加仓 |
| **状态自适应止损** | Benhamou et al. (2025) | 牛市宽松止损，熊市收紧止损 |

---

## 风险管理

**文件**: `D:/freqbot/core/risk_manager.py`

```python
class RiskManager:
    """
    支持多空 + 杠杆的 CTA 风险管理器
    """
```

**核心机制**:

| 功能 | 参数 | 说明 |
|------|------|------|
| 波动率目标仓位 | `risk_per_trade: 2%` | 每笔风险 = 资本 × 2% |
| 最大杠杆 | `max_leverage: 10x` | 名义价值 ≤ 资本 × 10 |
| 吊灯止损 | `chandelier_mult: 2.0` | 追踪止损 ATR × 2.0 |
| 最大回撤熔断 | `max_drawdown: 30%` | 触发后强制停止 |
| 初始止损 | `atr_stop_mult: 1.5` | 初始止损 ATR × 1.5 |
| 做空支持 | `allow_short: true` | 双向交易 |

---

## 技术指标

**文件**: `D:/freqbot/core/indicators.py`

纯 Python 实现，无外部 TA 库依赖，所有指标均为向量化实现：

| 指标 | 函数 | 用途 |
|------|------|------|
| EMA | `ema()` | 指数移动平均，趋势方向 |
| ATR | `atr()` | 平均真实波幅，波动率度量 |
| Donchian | `donchian()` | 唐奇安通道，突破信号 |
| ADX | `adx()` | 平均趋向指数，趋势强度 |
| 吊灯止损 | `chandelier_exit()` | 追踪止损价格 |
| 波动率比率 | `volatility_ratio()` | 市场扩张/收缩判断 |
| 动量分数 | `momentum_score()` | 多周期收益率加权 |
| 滚动夏普 | `rolling_sharpe()` | 滚动夏普比率，风险过滤 |

---

## 配置文件

**文件**: `D:/freqbot/config.yaml`

```yaml
exchange:
  name: binance        # 交易所
  testnet: true        # 测试网

trading:
  symbol: BTC/USDT
  timeframe: 1d        # K线周期
  capital: 10000       # 初始资金 USDT
  max_leverage: 10     # 最大10x杠杆
  allow_short: true    # 允许做空

strategy:
  name: MultiTF_CTA
  trend_signals:       # 三级信号 Ensemble
    donchian_fast: {period: 10, weight: 0.30}
    ema_crossover:  {fast: 20, slow: 80, weight: 0.35}
    donchian_slow:  {period: 50, weight: 0.35}
  regime_filter:
    adx_trend_threshold: 25
    adx_weak_threshold: 20
  volatility:
    risk_per_trade: 0.02
    atr_stop_mult: 1.5
  exit:
    chandelier_atr_mult: 2.0
    signal_reversal: true
    adx_exit_threshold: 20
```

---

## 运行指南

### 环境准备

```bash
cd D:\freqbot

# 激活虚拟环境
.venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 配置 .env 文件
cp .env.example .env
# 编辑 .env 填入 API Key
```

### 四种运行模式

| 命令 | 说明 |
|------|------|
| `python main.py -m backtest` | 历史回测 (2022-2025) |
| `python main.py -m live` | 实盘交易 (需填 API) |
| `python main.py -m dryrun` | 纸交易 (仅监控不下单) |
| `python main.py -m optimize` | 参数网格搜索优化 |

### 国内用户代理设置

```bash
set HTTP_PROXY=http://127.0.0.1:7890
set HTTPS_PROXY=http://127.0.0.1:7890
```

---

## TG Bot 远程控制

**文件**: `D:/freqbot/TGbot/bot.py`

**启动**:
```bash
cd D:\freqbot\TGbot
venv\Scripts\activate
python bot.py
```

或直接运行 `D:\freqbot\TGbot\start.bat`

### 可用命令

| 命令 | 功能 |
|------|------|
| `/start` | 启动 Bot |
| `/help` | 查看帮助 |
| `/status` | 查看市场状态和当前信号 |
| `/signal` | 查看最近 10 根 K 线信号 |
| `/position` | 查看当前持仓 |
| `/backtest` | 运行快速回测 (2026 1h 数据) |
| `/config` | 查看策略参数配置 |

### 安全措施

- 🔒 **仅响应** `@Nanshan_1002` 的指令
- 🛡️ 装饰器 `@guard` 验证用户身份
- 📝 所有日志记录到 `TGbot/logs/bot.log`

---

## 学术文献参考

| 文献 | 贡献 |
|------|------|
| **Zarattini, Pagani, Barbon (2025)** | *"Catching Crypto Trends"* — Donchian Channel 多周期 ensemble 在加密货币上的有效性 |
| **Clenow (2023)** | *"Following the Trend"* — 波动率目标仓位管理 |
| **Sandberg & Öhman (2014)** | 11种仓位管理方法比较 → Target Volatility 为最优 |
| **Hurst, Ooi, Pedersen** | *"A Century of Evidence on Trend-Following"* — 趋势跟踪百年的实证证据 |
| **Valeyre (2025)** | *"Breaking the Trend"* — 连续仓位 sizing 优于离散信号 |
| **Zakamulin & Giner (2024)** | 分批止盈 + Chandelier 追踪 vs 单次退出 |
| **Tzotchev (2024)** | 回撤自适应仓位管理 |
| **Benhamou et al. (2025)** | 多状态下的自适应止损策略 |

---

## 回测结果

**结果文件**:
- 📊 权益曲线: `user_data/backtest_results/equity_curve.png`
- 📄 CSV 报告: `user_data/backtest_results/report.csv`
- 📄 杠杆报告: `user_data/backtest_results/leveraged_report.csv`
- 📄 优化报告: `user_data/backtest_results/optimized_report.csv`

**数据缓存**:
- `user_data/data/BTC_USDT_1d.parquet` — 日线数据
- `user_data/data/BTC_USDT_1h_2026.parquet` — 2026 年 1 小时数据

---

## 依赖清单

```
ccxt          — 多交易所统一 API
pandas        — 数据处理
numpy         — 科学计算
requests      — HTTP 请求
websocket-client — WebSocket 实时数据
python-dotenv — .env 文件读取
loguru        — 日志记录
schedule      — 定时任务
matplotlib    — 图表绘制
tabulate      — 表格格式化
pyyaml        — YAML 配置解析
```

TG Bot 额外依赖:
```
python-telegram-bot  — Telegram Bot API
```

---

## 相关链接

- [HFT Market Maker - OKX](HFT%20Market%20Maker%20-%20OKX.md)
- [OKX_bot 分钟级做市系统](OKX_bot%20分钟级做市系统.md)

---

---

## 📐 数学模型与公式

### 1. 趋势信号 Ensemble

基础 CTA 策略使用三级加权信号融合：

$$E_t = w_1 \cdot S_{t}^{DC10} + w_2 \cdot S_{t}^{EMA(20,80)} + w_3 \cdot S_{t}^{DC50}$$

| 信号 | 公式 | 权重 |
|------|------|:---:|
| Donchian 快 | $S^{DC} = \begin{cases} +1 & C_t > H_{t-1}^{(n)} \\ -1 & C_t < L_{t-1}^{(n)} \\ 0 & \text{otherwise} \end{cases}$ | 0.30 |
| EMA 交叉 | $S^{EMA} = \begin{cases} +1 & EMA_{20} > EMA_{80} \\ -1 & EMA_{20} < EMA_{80} \end{cases}$ | 0.35 |
| Donchian 慢 | 同 DC 快，n=50 | 0.35 |

### 2. 增强策略改进

**连续仓位 (Valeyre 2025)**:
$$pos_t = \tanh\left(\frac{E_t}{\lambda}\right) \quad \lambda = 0.25$$

替代二元 `{-1, 0, +1}` 信号，减少锯齿交易。

**波动率目标仓位 (Clenow 2023)**:
$$q_t = \min\left(\frac{C_t \cdot r}{ATR_t \cdot m}, \frac{C_t \cdot L}{P_t}\right)$$

其中：
- $C_t$ = 当前资金，$r = 2\%$ = 单笔风险
- $m = 1.5$ = ATR 止损倍数，$L = 10$ = 最大杠杆

**分批止盈 (Zakamulin & Giner 2024)**:
```
50% @ TP = Entry + 2×ATR (锁定利润)
50% @ Chandelier Exit (追踪剩余)
```

**回撤自适应 (Tzotchev 2024)**:
$$size_{adj} = size_{base} \cdot \max\left(s_{min},\ 1 - \frac{DD - 5\%}{1 - s_{min}}\right)$$

### 3. 技术指标数学定义

**ATR (Average True Range)** — Wilder (1978):
$$TR_t = \max(H_t - L_t,\ |H_t - C_{t-1}|,\ |L_t - C_{t-1}|)$$
$$ATR_t = \frac{1}{n}\sum_{i=0}^{n-1} TR_{t-i}$$

**ADX (Average Directional Index)** — Wilder (1978):
$$DI^+_t = 100 \cdot \frac{EMA_n(DM^+_t)}{ATR_t},\quad DI^-_t = 100 \cdot \frac{EMA_n(DM^-_t)}{ATR_t}$$
$$DX_t = 100 \cdot \frac{|DI^+_t - DI^-_t|}{DI^+_t + DI^-_t},\quad ADX_t = EMA_n(DX_t)$$

**Chandelier Exit** — LeBeau (1991):
$$Stop_{long} = \max_{i \in [0,21]} H_{t-i} - m \cdot ATR_t$$
$$Stop_{short} = \min_{i \in [0,21]} L_{t-i} + m \cdot ATR_t$$

**波动率比率 (Volatility Ratio)** — Schwager (1999):
$$VR_t = \frac{EMA_{21}(TR_t)}{EMA_{63}(TR_t)} \begin{cases} > 1 & \text{波动扩张} \\ < 1 & \text{波动收缩} \end{cases}$$

**动量分数**:
$$M_t = 0.6 \cdot R_{20d} + 0.4 \cdot R_{50d} \quad \text{where } R_{n} = \frac{P_t - P_{t-n}}{P_{t-n}}$$

**滚动夏普比率**:
$$SR_t = \frac{\mu_{60}(r_t)}{\sigma_{60}(r_t)} \cdot \sqrt{365}$$

### 4. 回测指标

$$TotalReturn = \frac{Equity_{end} - Capital_{init}}{Capital_{init}}$$
$$AnnReturn = (1 + TotalReturn)^{365/n} - 1$$
$$Sharpe = \frac{\bar{r} - r_f}{\sigma_r} \cdot \sqrt{365}$$
$$MaxDD = \max_{t} \frac{Peak_t - Equity_t}{Peak_t}$$
$$Calmar = \frac{AnnReturn}{|MaxDD|}$$
$$ProfitFactor = \frac{\sum PnL_{win}}{|\sum PnL_{loss}|}$$

### 5. 市场状态分类 (基于 ADX)

$$Regime_t = \begin{cases} \text{TREND} & ADX_t > 25 \quad \text{(全仓)} \\ \text{WEAK} & 20 < ADX_t \leq 25 \quad \text{(半仓)} \\ \text{RANGE} & ADX_t \leq 20 \quad \text{(空仓)} \end{cases}$$

---

## 📚 完整论文参考

| 年份 | 作者 | 标题 | 贡献 |
|------|------|------|------|
| 1978 | **Welles Wilder** | *New Concepts in Technical Trading Systems* | ATR、ADX 原始公式 |
| 1991 | **Charles LeBeau** | *Technical Traders Guide to Computer Analysis* | Chandelier Exit 吊灯止损 |
| 1999 | **Jack Schwager** | *Getting Started in Technical Analysis* | Volatility Ratio 波动率比率 |
| 2008 | **Richard Donchian** | (原教旨趋势跟踪) | Donchian Channel 突破系统 |
| 2013 | **Sandberg & Öhman** | *11种仓位管理方法比较* | Target Volatility 仓位管理最优 |
| 2017 | **Hurst, Ooi & Pedersen** | *A Century of Evidence on Trend-Following* | 趋势跟踪百年实证，Sharpe ~0.7 |
| 2023 | **Andreas Clenow** | *Following the Trend* | 波动率目标仓位管理，CTA 圣经 |
| 2024 | **Zakamulin & Giner** | *Scale-out exits with Chandelier trailing stops* | 分批止盈提升 Profit Factor |
| 2024 | **Tzotchev** | *Drawdown-Adaptive Position Sizing* | 回撤自适应仓位管理 |
| 2025 | **Valeyre** | *Breaking the Trend: Continuous vs Discrete Signals* | tanh 连续仓位 > 离散信号 |
| 2025 | **Zarattini, Pagani & Barbon** | *Catching Crypto Trends* | Donchian 多周期 Ensemble 在加密货币验证 |
| 2025 | **Wu, Chen & Liu** | *LSTM-Based False Signal Filtering for CTA* | 高波动需强信号确认 (代理实现) |
| 2025 | **Benhamou, Guez & Saltiel** | *Regime-Specific Stop-Loss Strategies* | 牛市宽/熊市紧的自适应止损 |

---

## 快速参考

```bash
# 激活环境
D:\freqbot\.venv\Scripts\activate

# 回测
python main.py -m backtest

# 策略优化
python main.py -m optimize

# 启动 TG Bot
cd TGbot && python bot.py

# 查看回测结果
explorer user_data\backtest_results\
```
