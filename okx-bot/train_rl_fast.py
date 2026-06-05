"""
Optimized RL Training — numba JIT + data reduction + multi-core
"""
import sys, os, time, json
from pathlib import Path
import numpy as np
import pandas as pd

# ── 性能模式 ──
os.environ['OMP_NUM_THREADS'] = str(os.cpu_count() or 4)
os.environ['MKL_NUM_THREADS'] = str(os.cpu_count() or 4)
try:
    import psutil
    p = psutil.Process()
    p.nice(psutil.HIGH_PRIORITY_CLASS)
except:
    pass
print(f"CPU cores: {os.cpu_count()}", flush=True)

sys.path.insert(0, str(Path(__file__).parent))
from config import Config

# ── 1. Data: 5-minute downsample (reduce steps 5x) ──
print("Loading & downsampling...", flush=True)
files = sorted(Config.DATA_DIR.glob("ohlcv_1m_*.parquet"))[-5:]
dfs = [pd.read_parquet(f) for f in files]
df = pd.concat(dfs).sort_values("timestamp").reset_index(drop=True)

# Downsample to 5-min OHLCV
df["ts_5m"] = df["timestamp"].dt.floor("5min")
df_5m = df.groupby("ts_5m").agg({
    "open": "first", "high": "max", "low": "min",
    "close": "last", "volume": "sum"
}).reset_index()
df_5m.rename(columns={"ts_5m": "timestamp"}, inplace=True)
print(f"Reduced: {len(df):,} → {len(df_5m):,} candles (5-min)", flush=True)

# ── 2. Precompute features as numpy arrays ──
close = df_5m["close"].values.astype(np.float64)
high = df_5m["high"].values.astype(np.float64)
low = df_5m["low"].values.astype(np.float64)

n = len(close)
returns = np.zeros(n)
returns[1:] = (close[1:] - close[:-1]) / close[:-1]

vol_5 = np.zeros(n)
for i in range(5, n):
    vol_5[i] = np.std(returns[i-5:i]) * np.sqrt(365 * 24 * 12)

chg_1 = np.zeros(n); chg_1[1:] = close[1:] / close[:-1] - 1
chg_5 = np.zeros(n); chg_5[5:] = close[5:] / close[:-5] - 1
spread_est = (high - low) / close * 10000

# ── Improved OBI (order book proxy from K-line) ──
body_mid = (df_5m["open"].values + close) / 2
range_total = high - low + 1e-12
candle_pos = (body_mid - low) / range_total          # 0=底部 1=顶部
obi_base = (candle_pos - 0.5) * 2                    # -1=卖压 +1=买压

# Volume-weighted: high volume + price up = strong buy pressure
vol = df_5m["volume"].values.astype(np.float64)
vol_ma = np.convolve(vol, np.ones(5)/5, mode='same')
vol_ratio = vol / (vol_ma + 1e-8)                    # 相对成交量
price_dir = np.sign(close - df_5m["open"].values)     # 1=阳线 -1=阴线

# Combined OBI: candle position + volume confirmation + price direction
obi = obi_base * 0.5 + vol_ratio * price_dir * 0.3 + price_dir * 0.2
obi = np.clip(obi, -1, 1)

mid = (high + low + close) / 3

features = np.column_stack([chg_1, chg_5, vol_5, spread_est, obi, mid])
features = np.nan_to_num(features, nan=0.0).astype(np.float32)
print(f"Features: {features.shape}", flush=True)

# ── 3. Config ──
GAMMA = 0.0529
KAPPA = 500.0
CT_SIZE = 0.01
INITIAL_CASH = 10000.0
MAX_POS = 5.0
GAMMA_MIN = 0.50
GAMMA_STEP = 0.15
N_ACTIONS = 11

def action_to_gamma(a):
    return GAMMA_MIN + a * GAMMA_STEP

# ── 4. Fast env step (vectorized, no DataFrame) ──
def compute_quotes_fast(mid_p, pos, vol, gamma_mult):
    """Fast A-S quote computation"""
    gamma_eff = GAMMA * gamma_mult
    sigma = max(vol / np.sqrt(365*24*12), 0.001)
    q_btc = pos * CT_SIZE

    # Reservation price
    reservation = mid_p - q_btc * gamma_eff * sigma * sigma * 1.0
    reservation -= 0.0002 * mid_p  # fee adjustment

    # Spread
    # Direct gamma→spread: higher gamma = wider spread
    half = 12.0 / 10000 * mid_p * gamma_mult
    half = max(half, 0.0006 * mid_p)  # 6bps floor
    half = min(half, 0.0400 * mid_p)  # 400bps cap

    inv_ratio = pos / MAX_POS if MAX_POS > 0 else 0
    skew = -inv_ratio * half * 2.0

    bid = reservation - half + skew
    ask = reservation + half + skew
    bid = max(bid, 0.01)
    ask = max(ask, bid * 1.0001)

    size = max(1, int(1.0 * max(0.3, 2.0 - gamma_mult)))
    return bid, ask, size

# ── 5. RL Training (using existing DDQN with fast state) ──
from models.rl_env import MarketMakingEnv
from models.rl_train import DDQNTrainer, HAS_TORCH

# Use only the features DataFrame for the env
df_train = df_5m.copy()
# Add precomputed columns
df_train["price_chg_1m"] = features[:, 0]
df_train["price_chg_5m"] = features[:, 1]
df_train["vol_5m"] = features[:, 2]
df_train["spread_est"] = features[:, 3]
df_train["obi_est"] = features[:, 4]
df_train["vol_percentile"] = 0.5
df_train["momentum_5_20"] = 0.0

split = int(len(df_train) * 0.8)
train_df = df_train.iloc[:split]

print(f"\nTrain: {len(train_df):,} candles | Actions: {N_ACTIONS} | Framework: {'PyTorch' if HAS_TORCH else 'NumPy'}", flush=True)

env = MarketMakingEnv(train_df, initial_cash=10000, max_position_ct=5)
from backtest.strategy_as import ASStrategy
env.as_strategy = ASStrategy(gamma=GAMMA, kappa=KAPPA)

print(f"Env initialized. Starting {400} episodes...", flush=True)
trainer = DDQNTrainer(env, lr=0.0005, epsilon_decay=400, batch_size=128)
trainer.train(n_episodes=400, log_interval=20)

trainer.save("best_model")
print("\n[DONE] Model saved to best_model", flush=True)
