"""Run final optimized backtest with leverage and shorts."""
import pandas as pd
from strategy.cta_strategy import MultiTF_CTA_Strategy, StrategyConfig

df = pd.read_parquet("user_data/data/BTC_USDT_1d.parquet")
mask = (df.index >= "2022-01-01") & (df.index <= "2025-12-31")
df = df[mask]

cfg = StrategyConfig(
    donchian_fast_period=10,
    donchian_fast_weight=0.30,
    ema_fast_period=20,
    ema_slow_period=80,
    ema_weight=0.35,
    donchian_slow_period=50,
    donchian_slow_weight=0.35,
    adx_period=14,
    adx_trend_threshold=25,
    adx_weak_threshold=20,
    adx_exit_threshold=20,
    atr_period=14,
    risk_per_trade=0.02,
    atr_stop_mult=1.5,
    chandelier_mult=2.0,
    max_leverage=10.0,
    allow_short=True,
)

s = MultiTF_CTA_Strategy(cfg)
equity_df, stats = s.run_backtest(df, capital=10000)

print()
print("=" * 60)
print("  FINAL CTA BACKTEST (10x Leverage + Short)")
print("=" * 60)
print(f"  Initial Capital:      ${stats['initial_capital']:>12,.2f}")
print(f"  Final Equity:         ${stats['final_equity']:>12,.2f}")
print(f"  Total Return:         {stats['total_return_pct']:>+11.2f}%")
print(f"  Annual Return:        {stats['ann_return_pct']:>11.2f}%")
print(f"  Annual Volatility:    {stats['ann_volatility_pct']:>11.2f}%")
print(f"  Sharpe Ratio:         {stats['sharpe_ratio']:>12.3f}")
print(f"  Max Drawdown:         {stats['max_drawdown_pct']:>11.2f}%")
print(f"  Calmar Ratio:         {stats['calmar_ratio']:>12.3f}")
print(f"  Total Trades:         {stats['total_trades']:>12d}")
print(f"  Long Trades:          {stats['long_trades']:>12d}")
print(f"  Short Trades:         {stats['short_trades']:>12d}")
print(f"  Long PnL:             ${stats['long_pnl']:>12,.2f}")
print(f"  Short PnL:            ${stats['short_pnl']:>12,.2f}")
print(f"  Win Rate:             {stats['win_rate']:>11.1f}%")
print(f"  Profit Factor:        {stats['profit_factor']:>12.3f}")
print("=" * 60)

# Save
equity_df.to_csv("user_data/backtest_results/leveraged_report.csv", index=False)
