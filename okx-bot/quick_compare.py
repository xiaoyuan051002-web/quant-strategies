"""Quick comparison: A-S baseline vs RL (fast)"""
import sys, time, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
os.environ['PYTHONUNBUFFERED'] = '1'

import pandas as pd
from config import Config
from backtest.engine import BacktestEngine

def log(msg): print(msg, flush=True)

# ── Load ──
log("Loading...")
files = sorted(Config.DATA_DIR.glob("ohlcv_1m_*.parquet"))
dfs = [pd.read_parquet(f) for f in files]
df = pd.concat(dfs, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")
df = df.reset_index(drop=True)
log(f"Loaded {len(df):,} candles / {df['timestamp'].dt.date.nunique()} days")

# ── Split ──
split = int(len(df) * 0.8)
train_df = df.iloc[:split]
test_df = df.iloc[split:]
log(f"Train: {len(train_df):,}  Test: {len(test_df):,}")

# ── A-S Baseline on test ──
log("\n=== A-S Baseline (out-of-sample) ===")
engine = BacktestEngine(initial_cash=50_000)
eq = engine.run(test_df, progress=False)
stats = engine.stats(eq)

for k, v in stats.items():
    log(f"  {k}: {v}")

# Weekly return
eq_vals = eq["equity"].values
weekly_ret = (eq_vals[-1] / eq_vals[0] - 1) / (len(eq_vals) / (60*24*7))
log(f"\n  Weekly Return: {weekly_ret*100:.2f}%")

# ── RL Training (fast, 200 eps x 5000 steps) ──
log("\n=== RL Training (200 eps x 5000 steps) ===")
from models.rl_env import MarketMakingEnv
from models.rl_train import DDQNTrainer, HAS_TORCH

env = MarketMakingEnv(train_df, initial_cash=50_000)
log(f"Framework: {'PyTorch' if HAS_TORCH else 'NumPy'}")
trainer = DDQNTrainer(env, lr=0.001, epsilon_decay=200)
t0 = time.time()

for ep in range(1, 201):
    reward = trainer.train_episode()
    if ep % 20 == 0:
        log(f"  Ep {ep:3d}/200 | reward={reward:+.0f} | eps={trainer.epsilon:.3f} | elapsed={time.time()-t0:.0f}s")

trainer.save("best_model")
trainer.save("final_model")
log(f"Training done in {time.time()-t0:.0f}s")

# ── RL on test ──
log("\n=== RL Model (out-of-sample) ===")
trainer.load("best_model")
test_env = MarketMakingEnv(test_df, initial_cash=50_000)
state = test_env.reset(max_episode_steps=20000)
done = False
total_r = 0
while not done:
    action = trainer.select_action(state, evaluate=True)
    state, reward, done, info = test_env.step(action)
    total_r += reward

log(f"  Total Reward: {total_r:+.0f}")
log(f"  Final Equity: ${info.get('equity', test_env.prev_equity):,.2f}")

# ── Decision ──
log(f"\n{'='*40}")
if weekly_ret > 0.05:
    log(f"[GO] A-S Weekly Return {weekly_ret*100:.2f}% > 5%!")
    log("Ready for live trading.")
else:
    log(f"[HOLD] Weekly Return {weekly_ret*100:.2f}% < 5%")
    log("Suggested: tune MM_GAMMA/MM_KAPPA in config.py, re-run")
log(f"{'='*40}")
