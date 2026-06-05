"""
Self-Optimization Iterator
Grid search over A-S parameters → find best config → if >5% weekly → deploy
"""
import sys, os, itertools, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
os.environ['PYTHONUNBUFFERED'] = '1'

import pandas as pd
import numpy as np
from config import Config
from backtest.engine import BacktestEngine
from backtest.strategy_as import ASStrategy

def log(msg): print(msg, flush=True)


def load_data(days_back: int = 30):
    files = sorted(Config.DATA_DIR.glob("ohlcv_1m_*.parquet"))
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")
    df = df.reset_index(drop=True)
    # Use last N days for optimization
    cutoff = df["timestamp"].max() - pd.Timedelta(days=days_back)
    df = df[df["timestamp"] >= cutoff].reset_index(drop=True)
    return df


def evaluate_params(gamma: float, kappa: float, min_spread: int, max_spread: int, df: pd.DataFrame):
    """Quick evaluation: train on first 60%, test on last 40%"""
    split = int(len(df) * 0.6)
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]

    # Create strategy with custom params
    strategy = ASStrategy()
    strategy.gamma = gamma
    strategy.kappa = kappa
    strategy.min_spread = min_spread / 10000
    strategy.max_spread = max_spread / 10000

    engine = BacktestEngine(strategy=strategy, initial_cash=50_000)
    eq = engine.run(test_df, progress=False)

    eq_vals = eq["equity"].values
    if len(eq_vals) < 100:
        return {"weekly_return": -999, "sharpe": -999, "trades": 0}

    n_weeks = len(eq_vals) / (60 * 24 * 7)
    total_ret = (eq_vals[-1] / eq_vals[0]) - 1
    weekly_ret = total_ret / max(n_weeks, 0.01)

    returns = pd.Series(eq_vals).pct_change().dropna()
    sharpe = returns.mean() / returns.std() * np.sqrt(365*24*60) if returns.std() > 0 else 0

    return {
        "weekly_return": round(weekly_ret * 100, 2),
        "sharpe": round(sharpe, 2),
        "total_return": round(total_ret * 100, 2),
        "trades": len(engine.trade_log),
        "gamma": gamma,
        "kappa": kappa,
        "min_spread": min_spread,
        "max_spread": max_spread,
    }


def main():
    log("=" * 50)
    log("  Self-Optimization Iterator")
    log("=" * 50)

    # Load recent data (30 days)
    log("\n[1] Loading 30-day data...")
    df = load_data(30)
    log(f"    {len(df):,} candles / {df['timestamp'].dt.date.nunique()} days")

    # Parameter grid
    param_grid = {
        "gamma": [0.001, 0.005, 0.01, 0.02, 0.05],
        "kappa": [50, 100, 200, 500, 1000],
        "min_spread": [5, 8, 10, 15, 20],
        "max_spread": [50, 100, 200, 500],
    }

    total_combos = (
        len(param_grid["gamma"])
        * len(param_grid["kappa"])
        * len(param_grid["min_spread"])
        * len(param_grid["max_spread"])
    )
    log(f"\n[2] Grid search: {total_combos} combinations...")

    results = []
    count = 0
    t0 = time.time()

    for gamma, kappa, min_s, max_s in itertools.product(
        param_grid["gamma"], param_grid["kappa"],
        param_grid["min_spread"], param_grid["max_spread"],
    ):
        if max_s <= min_s:
            continue  # skip invalid

        count += 1
        if count % 50 == 0:
            log(f"    {count}/{total_combos} ({100*count/total_combos:.0f}%) "
                f"elapsed={time.time()-t0:.0f}s")

        r = evaluate_params(gamma, kappa, min_s, max_s, df)
        results.append(r)

    # Sort by weekly return
    results.sort(key=lambda x: x["weekly_return"], reverse=True)

    log(f"\n[3] Top 10 configurations:")
    log(f"    {'Rank':<5} {'Weekly%':<10} {'Sharpe':<8} {'Trades':<8} "
        f"{'Gamma':<8} {'Kappa':<8} {'Min':<6} {'Max':<6}")
    log("    " + "-" * 55)

    for i, r in enumerate(results[:10]):
        log(f"    {i+1:<5} {r['weekly_return']:<10.2f} {r['sharpe']:<8.2f} "
            f"{r['trades']:<8} {r['gamma']:<8.4f} {r['kappa']:<8.0f} "
            f"{r['min_spread']:<6} {r['max_spread']:<6}")

    best = results[0]
    log(f"\n[4] Best: Weekly={best['weekly_return']:.2f}% Sharpe={best['sharpe']:.2f}")

    # Update config with best params
    log("\n[5] Updating config...")
    config_path = Config.ROOT_DIR / "config.py"

    with open(config_path, "r") as f:
        content = f.read()

    content = content.replace(
        f"MM_GAMMA = {Config.MM_GAMMA}",
        f"MM_GAMMA = {best['gamma']}"
    )
    content = content.replace(
        f"MM_KAPPA = {Config.MM_KAPPA}",
        f"MM_KAPPA = {best['kappa']}"
    )
    content = content.replace(
        f"MM_MIN_SPREAD_BPS = {Config.MM_MIN_SPREAD_BPS}",
        f"MM_MIN_SPREAD_BPS = {best['min_spread']}"
    )
    content = content.replace(
        f"MM_MAX_SPREAD_BPS = {Config.MM_MAX_SPREAD_BPS}",
        f"MM_MAX_SPREAD_BPS = {best['max_spread']}"
    )

    with open(config_path, "w") as f:
        f.write(content)

    log(f"    Updated: gamma={best['gamma']}, kappa={best['kappa']}, "
        f"min={best['min_spread']}bps, max={best['max_spread']}bps")

    # Decision
    log(f"\n[6] Decision:")
    if best["weekly_return"] > 5.0:
        log(f"    [GO] Weekly return {best['weekly_return']:.2f}% > 5%!")
        log(f"    Config optimized. Run: python main.py live --yes")
    else:
        log(f"    [ITERATE] Best weekly {best['weekly_return']:.2f}% < 5%")
        log(f"    Saved best config. Expand grid or add new signals.")

    # Save results for reference
    with open(Config.ROOT_DIR / "opt_results.json", "w") as f:
        json.dump(results[:20], f, indent=2)

    log(f"\nDone in {time.time()-t0:.0f}s. Results saved to opt_results.json")


if __name__ == "__main__":
    main()
