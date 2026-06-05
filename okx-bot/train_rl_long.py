"""RL Training — Fast version with progress"""
import sys, time, json
from pathlib import Path
import pandas as pd, numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import Config

print("Loading data...", flush=True)
files = sorted(Config.DATA_DIR.glob("ohlcv_1m_*.parquet"))[-5:]
dfs = []
for f in files:
    dfs.append(pd.read_parquet(f))
df = pd.concat(dfs).sort_values("timestamp").reset_index(drop=True)
print(f"Loaded {len(df):,} candles ({df['timestamp'].dt.date.nunique()} days)", flush=True)

from models.rl_env import MarketMakingEnv
from models.rl_train import DDQNTrainer, HAS_TORCH
from backtest.strategy_as import ASStrategy

best_gamma, best_kappa = 0.0529, 36.8
split = int(len(df) * 0.8)
train_df = df.iloc[:split]

print(f"Train: {len(train_df):,} | Framework: {'PyTorch' if HAS_TORCH else 'NumPy'}", flush=True)

env = MarketMakingEnv(train_df, initial_cash=10000, max_position_ct=5)
env.as_strategy = ASStrategy(gamma=best_gamma, kappa=best_kappa)

episodes = 500
trainer = DDQNTrainer(env, lr=0.0005, epsilon_decay=episodes, batch_size=128)
trainer.train(n_episodes=episodes, log_interval=25)

trainer.save("best_model")
print("\n[DONE] Training complete.", flush=True)
