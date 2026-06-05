"""
OKX_bot 自动流水线 v2.0 — HFTFramework 风格
1. 加载本地 Parquet 数据
2. GA 优化 A-S 参数 (γ, κ)
3. 训练 RL 模型 (DDQN, 11-action γ_multiplier)
4. A-S baseline vs RL 对比回测
5. 判定周收益 > 5% → 启动实盘
"""
import sys, time, os
from pathlib import Path
import pandas as pd
import numpy as np

sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None
os.environ['PYTHONUNBUFFERED'] = '1'

def log(msg: str):
    print(msg, flush=True)

sys.path.insert(0, str(Path(__file__).parent))
from config import Config
from models.rl_env import MarketMakingEnv
from models.rl_train import DDQNTrainer, HAS_TORCH
from backtest.engine import BacktestEngine
from backtest.strategy_as import ASStrategy, MarketState, PortfolioState, GAParameterOptimizer


def load_data():
    """从本地 Parquet 加载所有数据"""
    files = sorted(Config.DATA_DIR.glob("ohlcv_1m_*.parquet"))
    if not files:
        log("[FAIL] No parquet files found")
        sys.exit(1)

    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    log(f"[OK] Loaded {len(files)} files, {len(df):,} candles, {df['timestamp'].dt.date.nunique()} days")
    return df


def ga_optimize(df: pd.DataFrame) -> tuple[float, float]:
    """GA 优化 A-S 参数"""
    log(f"\n{'='*50}")
    log(f"  GA Parameter Optimization (HFTFramework Gen-AS)")
    log(f"{'='*50}")

    # Use last 3 days for fast GA optimization
    ga_df = df[df["timestamp"] >= df["timestamp"].max() - pd.Timedelta(days=3)]
    log(f"   GA data: {len(ga_df):,} candles (last 3 days)")

    ga = GAParameterOptimizer(ga_df, initial_cash=10_000)
    result = ga.optimize(
        population_size=20,
        generations=10,
        verbose=True,
    )
    return result.best_gamma, result.best_kappa


def train_rl(df: pd.DataFrame, best_gamma: float, best_kappa: float,
             episodes: int = 500):
    """训练 HFTFramework RL 模型"""
    split = int(len(df) * 0.8)
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]

    env = MarketMakingEnv(train_df, initial_cash=10_000, max_position_ct=10)

    log(f"\n{'='*50}")
    log(f"  RL Training: {episodes} episodes on {len(train_df):,} candles")
    log(f"  GA params: γ={best_gamma:.4f}, κ={best_kappa:.1f}")
    log(f"  Framework: {'PyTorch' if HAS_TORCH else 'NumPy'}")
    log(f"  Actions: {env.N_ACTIONS} γ multipliers {list(env.GAMMA_ACTIONS)}")
    log(f"{'='*50}")

    # 用 GA 参数初始化策略
    env.as_strategy = ASStrategy(gamma=best_gamma, kappa=best_kappa)

    trainer = DDQNTrainer(env, lr=0.001, epsilon_decay=episodes)
    trainer.train(n_episodes=episodes)

    return trainer, test_df


def compare_backtest(df: pd.DataFrame, best_gamma: float, best_kappa: float,
                     trainer: DDQNTrainer = None):
    """A-S baseline vs RL 对比回测"""
    last_14d = df[df["timestamp"] >= df["timestamp"].max() - pd.Timedelta(days=14)]

    log(f"\n{'='*50}")
    log(f"  Backtest: last 14 days ({len(last_14d):,} candles)")
    log(f"{'='*50}")

    # A-S baseline (with GA params)
    strategy_as = ASStrategy(gamma=best_gamma, kappa=best_kappa)

    cash_as = 10_000
    pos_as = 0.0
    prev_equity_as = cash_as
    equity_curve_as = []

    for i in range(len(last_14d) - 1):
        row = last_14d.iloc[i]
        next_row = last_14d.iloc[i + 1]
        mid = (row["high"] + row["low"] + row["close"]) / 3

        market = MarketState(mid_price=mid, volatility=0.60)
        portfolio = PortfolioState(cash=cash_as, position=pos_as)
        quote = strategy_as.compute_quotes(market, portfolio)

        bid_filled = next_row["low"] <= quote.bid
        ask_filled = next_row["high"] >= quote.ask

        ct_size = Config.CONTRACT_SIZE
        if bid_filled and cash_as >= quote.bid * ct_size * quote.bid_size:
            cash_as -= quote.bid * ct_size * quote.bid_size
            pos_as += quote.bid_size
        if ask_filled and pos_as >= quote.ask_size:
            cash_as += quote.ask * ct_size * quote.ask_size
            pos_as -= quote.ask_size

        equity_as = cash_as + pos_as * ct_size * next_row["close"]
        equity_curve_as.append(equity_as)

    final_equity_as = equity_curve_as[-1] if equity_curve_as else 10_000
    as_return = (final_equity_as / 10_000 - 1) * 100
    as_daily_returns = pd.Series(equity_curve_as).pct_change().dropna()
    as_sharpe = float(as_daily_returns.mean() / as_daily_returns.std() * np.sqrt(365)) if as_daily_returns.std() > 0 else 0
    as_max_dd = float((pd.Series(equity_curve_as).cummax() - pd.Series(equity_curve_as)).max() / 10_000 * 100)

    stats_as = {
        "最终权益": f"${final_equity_as:,.2f}",
        "收益率": f"{as_return:+.2f}%",
        "Sharpe": f"{as_sharpe:.3f}",
        "最大回撤": f"{as_max_dd:.2f}%",
    }

    # RL model
    stats_rl = None
    if trainer is not None:
        trainer.load("best_model")
        env_rl = MarketMakingEnv(last_14d, initial_cash=10_000, max_position_ct=10)
        env_rl.as_strategy = ASStrategy(gamma=best_gamma, kappa=best_kappa)
        state = env_rl.reset(max_episode_steps=len(last_14d))
        done = False
        while not done:
            action = trainer.select_action(state, evaluate=True)
            state, reward, done, info = env_rl.step(action)
        rl_final = info.get("equity", env_rl.prev_equity)
        rl_return = (rl_final / 10_000 - 1) * 100
        stats_rl = {
            "最终权益": f"${rl_final:,.2f}",
            "收益率": f"{rl_return:+.2f}%",
            "累计奖励": f"{sum(env_rl.episode_returns):+.1f}",
        }

    return stats_as, stats_rl, as_return / 100


def main():
    start = time.time()
    log("=" * 55)
    log("  OKX_bot Auto Pipeline v2.0 — HFTFramework")
    log("=" * 55)

    # Step 1: Load data
    log("\n[1/5] Loading data...")
    df = load_data()

    # Step 2: GA optimize
    log("\n[2/5] GA parameter optimization...")
    best_gamma, best_kappa = ga_optimize(df)

    # Step 3: Train RL
    log("\n[3/5] Training RL (DDQN + HFTFramework)...")
    trainer, test_df = train_rl(df, best_gamma, best_kappa, episodes=150)

    # Step 4: Compare
    log("\n[4/5] Comparing A-S vs RL...")
    stats_as, stats_rl, weekly_return = compare_backtest(
        df, best_gamma, best_kappa, trainer
    )

    # Step 5: Judge
    log("\n[5/5] Results & Decision")
    log("-" * 40)
    log(f"GA Optimized: γ={best_gamma:.4f}, κ={best_kappa:.1f}")
    log(f"\nA-S Baseline (14-day):")
    for k, v in stats_as.items():
        log(f"  {k}: {v}")

    if stats_rl:
        log(f"\nRL HFTFramework (14-day):")
        for k, v in stats_rl.items():
            log(f"  {k}: {v}")

    log(f"\n  Weekly Return: {weekly_return*100:.2f}%")

    if weekly_return > 0.05:
        log("\n  [GO] Weekly return > 5%! Launching live trading...")
        from live.executor import LiveExecutor
        executor = LiveExecutor(use_rl=True)
        log("  Live executor ready")
        # executor.run()  # 取消注释以自动启动
    else:
        log(f"\n  [HOLD] Weekly return {weekly_return*100:.2f}% < 5% threshold")

    elapsed = time.time() - start
    log(f"\nPipeline done in {elapsed:.0f}s")
    log(f"Models saved to: {Config.MODEL_DIR}")


if __name__ == "__main__":
    main()
