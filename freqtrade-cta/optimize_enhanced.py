"""Optimize Enhanced CTA for profit factor on 2026 1h data."""
import itertools
import pandas as pd
import numpy as np
from strategy.cta_enhanced import EnhancedCTA, EnhancedConfig

df = pd.read_parquet("user_data/data/BTC_USDT_1h_2026.parquet")
print(f"Data: {len(df)} bars | Price: ${df['close'].min():,.0f} - ${df['close'].max():,.0f}")

# Focus: maximize profit factor
param_grid = {
    "tanh_scale": [0.18, 0.25, 0.32],
    "tp_atr_mult": [1.5, 2.0, 3.0],
    "scale_out_pct": [0.30, 0.50],
    "chandelier_atr": [2.0, 2.8],
    "w_ema": [0.25, 0.35],
    "w_donchian_fast": [0.20, 0.30],
    "adx_strong": [28, 35],
    "adx_normal": [20, 25],
    "bull_atr_stop": [1.8, 2.5],
    "bear_atr_stop": [1.0, 1.5],
    "vol_threshold_high": [1.3, 1.8],
}

keys = list(param_grid.keys())
values = list(param_grid.values())
total = 1
for v in values:
    total *= len(v)
print(f"Combinations: {total}")

best_pf = 0
best_sharpe = -999
best_params = None
best_stats = None
count = 0

for combo in itertools.product(*values):
    count += 1
    params = dict(zip(keys, combo))

    cfg = EnhancedConfig(
        ema_fast=20, ema_mid=50, ema_slow=100,
        donchian_fast=10, donchian_slow=50,
        w_ema=params["w_ema"],
        w_donchian_fast=params["w_donchian_fast"],
        w_donchian_slow=1.0 - params["w_ema"] - params["w_donchian_fast"],
        adx_period=14,
        adx_strong=params["adx_strong"],
        adx_normal=params["adx_normal"],
        adx_weak=params["adx_normal"] - 7,
        atr_period=14,
        risk_per_trade=0.02, max_leverage=10.0, allow_short=True,
        tanh_scale=params["tanh_scale"],
        tp_atr_mult=params["tp_atr_mult"],
        scale_out_pct=params["scale_out_pct"],
        chandelier_atr=params["chandelier_atr"],
        vol_lookback=20,
        vol_threshold_high=params["vol_threshold_high"],
        dd_reduce_threshold=0.05, dd_min_size=0.30,
        bull_atr_stop=params["bull_atr_stop"],
        bear_atr_stop=params["bear_atr_stop"],
        bull_chandelier=params["chandelier_atr"] + 0.5,
        bear_chandelier=params["chandelier_atr"] - 0.5,
    )

    enh = EnhancedCTA(cfg)
    _, stats = enh.run_backtest(df, capital=10000)

    pf = stats.get("profit_factor", 0)
    sharpe = stats.get("sharpe_ratio", -999)
    trades = stats.get("total_trades", 0)

    # Target: high profit factor, reasonable number of trades (>50)
    if pf > best_pf and trades >= 30:
        best_pf = pf
        best_params = params
        best_stats = stats

    if sharpe > best_sharpe and trades >= 30:
        best_sharpe = sharpe

    if count % 500 == 0:
        print(f"  [{count}/{total}] best PF={best_pf:.3f} best Sharpe={best_sharpe:.3f}")

print(f"\n{'='*60}")
print(f"  OPTIMIZATION COMPLETE ({count} combos tested)")
print(f"{'='*60}")
print(f"  Best Profit Factor: {best_pf:.4f}")
print(f"  Best Sharpe:        {best_sharpe:.3f}")
print(f"\n  Best Params:")
for k, v in best_params.items():
    print(f"    {k}: {v}")
print(f"\n  Key Metrics:")
for k in ["total_return_pct", "ann_return_pct", "ann_volatility_pct",
           "sharpe_ratio", "max_drawdown_pct", "calmar_ratio",
           "total_trades", "win_rate", "profit_factor",
           "long_pnl", "short_pnl", "avg_win", "avg_loss"]:
    v = best_stats.get(k, "N/A")
    if isinstance(v, float):
        print(f"    {k}: {v:.3f}")
    else:
        print(f"    {k}: {v}")
