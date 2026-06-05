"""Optimization Pipeline: GA → RL Train → Backtest → Deploy"""
import sys, time, json
from pathlib import Path
import pandas as pd, numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import Config

def log(msg): print(msg, flush=True)

log("=" * 55)
log("  Optimization Pipeline: GA + RL + Backtest")
log("=" * 55)

# ── 1. Load Data ──
log("\n[1/4] Loading data...")
files = sorted(Config.DATA_DIR.glob("ohlcv_1m_*.parquet"))[-7:]
dfs = [pd.read_parquet(f) for f in files]
df = pd.concat(dfs).sort_values("timestamp").reset_index(drop=True)
log(f"  Loaded {len(df):,} candles ({df['timestamp'].dt.date.nunique()} days)")

# ── 2. GA Optimize ──
log("\n[2/4] GA Parameter Optimization...")
from backtest.strategy_as import GAParameterOptimizer

ga_df = df.tail(4320)  # Last 3 days
ga = GAParameterOptimizer(ga_df, initial_cash=10000,
    gamma_range=(0.005, 0.2), kappa_range=(30, 300))
result = ga.optimize(population_size=12, generations=8, verbose=True)

best_gamma = result.best_gamma
best_kappa = result.best_kappa
log(f"\n  GA Result: gamma={best_gamma:.4f}, kappa={best_kappa:.1f}, sharpe={result.best_fitness:.2f}")

# ── 3. Train RL ──
log("\n[3/4] Training RL Model (DDQN, 11-action γ_multiplier)...")
from models.rl_env import MarketMakingEnv
from models.rl_train import DDQNTrainer, HAS_TORCH

split = int(len(df) * 0.8)
train_df = df.iloc[:split]
test_df = df.iloc[split:]

log(f"  Framework: {'PyTorch' if HAS_TORCH else 'NumPy'}")
log(f"  Train: {len(train_df):,} candles | Test: {len(test_df):,} candles")
log(f"  GA params: gamma={best_gamma:.4f}, kappa={best_kappa:.1f}")

env = MarketMakingEnv(train_df, initial_cash=10000, max_position_ct=5)

# Use GA-optimized params for strategy
from backtest.strategy_as import ASStrategy
env.as_strategy = ASStrategy(gamma=best_gamma, kappa=best_kappa)

episodes = 200
trainer = DDQNTrainer(env, lr=0.001, epsilon_decay=episodes)
trainer.train(n_episodes=episodes)

# ── 4. Backtest Comparison ──
log("\n[4/4] Backtest: A-S Baseline vs RL...")
from backtest.strategy_as import MarketState, PortfolioState

def run_backtest(data, strategy, use_rl=False, rl_trainer=None):
    cash = 10000.0
    position = 0.0
    equity_curve = []
    ct = Config.CONTRACT_SIZE

    if use_rl and rl_trainer:
        rl_env = MarketMakingEnv(data, initial_cash=10000, max_position_ct=5)
        rl_env.as_strategy = strategy
        trainer_copy = rl_trainer
        trainer_copy.load("best_model")
        state = rl_env.reset(max_episode_steps=len(data))
        done = False
        while not done:
            action = trainer_copy.select_action(state, evaluate=True)
            state, reward, done, info = rl_env.step(action)
        return [info.get("equity", 10000)], 0  # Simplified

    # A-S rule-based
    for i in range(len(data) - 1):
        row = data.iloc[i]
        next_row = data.iloc[i + 1]
        mid = (row["high"] + row["low"] + row["close"]) / 3
        market = MarketState(mid_price=mid, volatility=0.60)
        portfolio = PortfolioState(cash=cash, position=position)
        quote = strategy.compute_quotes(market, portfolio)

        bid_filled = next_row["low"] <= quote.bid
        ask_filled = next_row["high"] >= quote.ask

        if bid_filled and cash >= quote.bid * ct * quote.bid_size:
            cash -= quote.bid * ct * quote.bid_size
            position += quote.bid_size
        if ask_filled and position >= quote.ask_size:
            cash += quote.ask * ct * quote.ask_size
            position -= quote.ask_size

        equity = cash + position * ct * next_row["close"]
        equity_curve.append(equity)

    return equity_curve, position

# Run both
strategy_ga = ASStrategy(gamma=best_gamma, kappa=best_kappa)
eq_as, pos_as = run_backtest(test_df, strategy_ga, use_rl=False)

# RL test
eq_rl = None
rl_final_equity = 10000
try:
    trainer.load("best_model")
    env_test = MarketMakingEnv(test_df, initial_cash=10000, max_position_ct=5)
    env_test.as_strategy = strategy_ga
    state = env_test.reset(max_episode_steps=len(test_df))
    done = False
    while not done:
        action = trainer.select_action(state, evaluate=True)
        state, reward, done, info = env_test.step(action)
    rl_final_equity = info.get("equity", 10000)
except Exception as e:
    log(f"  RL test failed: {e}")

# ── Results ──
log("\n" + "=" * 55)
log("  RESULTS")
log("=" * 55)

if eq_as:
    as_return = (eq_as[-1] / 10000 - 1) * 100
    as_dd = min((np.array(eq_as) / np.maximum.accumulate(eq_as) - 1)) * 100
    as_returns = pd.Series(eq_as).pct_change().dropna()
    as_sharpe = float(as_returns.mean() / as_returns.std() * np.sqrt(365*24*60)) if as_returns.std() > 0 else 0
    log(f"  A-S Baseline:")
    log(f"    Final Equity: ${eq_as[-1]:,.2f}")
    log(f"    Return: {as_return:+.2f}%")
    log(f"    Max DD: {as_dd:.2f}%")
    log(f"    Sharpe: {as_sharpe:.2f}")

rl_return = (rl_final_equity / 10000 - 1) * 100
log(f"\n  RL Model (DDQN HFTFramework):")
log(f"    Final Equity: ${rl_final_equity:,.2f}")
log(f"    Return: {rl_return:+.2f}%")

log(f"\n  GA Optimized Parameters:")
log(f"    gamma={best_gamma:.4f}, kappa={best_kappa:.1f}")

# Save best params
best_params = {"gamma": best_gamma, "kappa": best_kappa,
               "as_return": round(as_return, 2) if eq_as else 0,
               "rl_return": round(rl_return, 2)}
with open("logs/best_params.json", "w") as f:
    json.dump(best_params, f, indent=2)

log(f"\n[OK] Pipeline complete. Model saved to {Config.MODEL_DIR}")
log(f"     Best params saved to logs/best_params.json")
