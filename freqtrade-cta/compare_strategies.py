"""Compare baseline vs enhanced CTA on 2026 1h data."""
import pandas as pd
import numpy as np
from strategy.cta_strategy import MultiTF_CTA_Strategy, StrategyConfig
from strategy.cta_enhanced import EnhancedCTA, EnhancedConfig

df = pd.read_parquet("user_data/data/BTC_USDT_1h_2026.parquet")
print(f"2026 1h data: {len(df)} bars, {df.index[0]} to {df.index[-1]}")
print(f"Price: ${df['close'].min():,.0f} - ${df['close'].max():,.0f}\n")

capital = 10000

# === Baseline ===
print("Running BASELINE CTA...")
base_cfg = StrategyConfig(
    donchian_fast_period=10, donchian_fast_weight=0.30,
    ema_fast_period=20, ema_slow_period=80, ema_weight=0.35,
    donchian_slow_period=50, donchian_slow_weight=0.35,
    adx_period=14, adx_trend_threshold=25, adx_weak_threshold=20, adx_exit_threshold=20,
    atr_period=14, risk_per_trade=0.02, atr_stop_mult=1.5, chandelier_mult=2.0,
    max_leverage=10.0, allow_short=True,
)
base = MultiTF_CTA_Strategy(base_cfg)
base_eq, base_stats = base.run_backtest(df, capital=capital)

# === Enhanced ===
print("Running ENHANCED CTA...")
enh_cfg = EnhancedConfig(
    ema_fast=20, ema_mid=50, ema_slow=100,
    donchian_fast=10, donchian_slow=50,
    w_ema=0.30, w_donchian_fast=0.25, w_donchian_slow=0.45,
    adx_period=14, adx_strong=30, adx_normal=22, adx_weak=15,
    atr_period=14,
    risk_per_trade=0.02, max_leverage=10.0, allow_short=True,
    tanh_scale=0.25,
    tp_atr_mult=2.0, scale_out_pct=0.50, chandelier_atr=2.5,
    vol_lookback=20, vol_threshold_high=1.5,
    dd_reduce_threshold=0.05, dd_min_size=0.30,
    bull_atr_stop=2.0, bear_atr_stop=1.2,
    bull_chandelier=3.0, bear_chandelier=1.8,
)
enh = EnhancedCTA(enh_cfg)
enh_eq, enh_stats = enh.run_backtest(df, capital=capital)

# === Comparison ===
print()
print("=" * 70)
print("  BASELINE vs ENHANCED CTA — 2026 1h BTC/USDT")
print("=" * 70)
print(f"  {'Metric':<28s} {'BASELINE':>16s} {'ENHANCED':>16s} {'DELTA':>10s}")
print("-" * 70)

metrics = [
    ("Total Return %", "total_return_pct", "{:+.1f}%"),
    ("Annual Return %", "ann_return_pct", "{:.2f}%"),
    ("Annual Volatility %", "ann_volatility_pct", "{:.2f}%"),
    ("Sharpe Ratio", "sharpe_ratio", "{:.3f}"),
    ("Max Drawdown %", "max_drawdown_pct", "{:.2f}%"),
    ("Calmar Ratio", "calmar_ratio", "{:.3f}"),
    ("Total Trades", "total_trades", "{:.0f}"),
    ("Win Rate %", "win_rate", "{:.1f}%"),
    ("Avg Win $", "avg_win", "\${:,.2f}"),
    ("Avg Loss $", "avg_loss", "\${:,.2f}"),
    ("Profit Factor", "profit_factor", "{:.3f}"),
    ("Long PnL $", "long_pnl", "\${:,.2f}"),
    ("Short PnL $", "short_pnl", "\${:,.2f}"),
]

for label, key, fmt in metrics:
    bv = base_stats.get(key, 0)
    ev = enh_stats.get(key, 0)
    if bv and ev:
        delta = ev - bv
        print(f"  {label:<28s} {fmt.format(bv):>16s} {fmt.format(ev):>16s} {delta:>+9.2f}")
    else:
        print(f"  {label:<28s} {fmt.format(bv):>16s} {fmt.format(ev):>16s}")

print("=" * 70)

# Show trade list side by side
print(f"\n  Baseline: {len(base_eq[base_eq['action'].str.contains('close', na=False)])} closes")
print(f"  Enhanced: {len(enh_eq[enh_eq['action'].str.contains('close|scale_out', na=False)])} exits")
