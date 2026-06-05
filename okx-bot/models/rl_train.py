"""
RL 做市训练器 — DDQN / PPO
基于 Spooner & Savani (2020) 对抗 RL 框架

依赖: numpy + (可选 torch)
"""
from __future__ import annotations

import sys
import json
import pickle
from pathlib import Path
from datetime import datetime
from collections import deque

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config
from models.rl_env import MarketMakingEnv

# ── 尝试导入 torch ────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ═══════════════════════════════════════════
#  PyTorch 神经网络（如果可用）
# ═══════════════════════════════════════════

if HAS_TORCH:

    class QNetwork(nn.Module):
        """DDQN 网络: state_dim → 128 → 64 → action_dim (HFTFramework v2)"""

        def __init__(self, state_dim=10, action_dim=11, hidden=128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, action_dim),
            )

        def forward(self, x):
            return self.net(x)


# ═══════════════════════════════════════════
#  NumPy 简易网络（无 torch 时使用）
# ═══════════════════════════════════════════

class NumpyQNetwork:
    """纯 NumPy 2层网络 + 经验回放 + DDQN (HFTFramework v2)"""

    def __init__(self, state_dim=10, action_dim=11, hidden=64, lr=0.001):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr

        # He 初始化
        self.W1 = np.random.randn(state_dim, hidden) * np.sqrt(2.0 / state_dim)
        self.b1 = np.zeros(hidden)
        self.W2 = np.random.randn(hidden, hidden) * np.sqrt(2.0 / hidden)
        self.b2 = np.zeros(hidden)
        self.W3 = np.random.randn(hidden, action_dim) * np.sqrt(2.0 / hidden)
        self.b3 = np.zeros(action_dim)

    def forward(self, state: np.ndarray) -> np.ndarray:
        """前向传播 → Q 值"""
        z1 = state @ self.W1 + self.b1
        a1 = np.maximum(z1, 0)  # ReLU
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(z2, 0)
        return a2 @ self.W3 + self.b3

    def train_step(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        targets: np.ndarray,
    ) -> float:
        """批量训练一步，返回 loss"""
        batch_size = len(states)

        # 前向
        z1 = states @ self.W1 + self.b1
        a1 = np.maximum(z1, 0)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(z2, 0)
        q_values = a2 @ self.W3 + self.b3

        # 只更新选中动作的 Q 值
        q_selected = q_values[np.arange(batch_size), actions]
        loss = np.mean((q_selected - targets) ** 2)

        # 反向传播（手动）
        dq = np.zeros_like(q_values)
        dq[np.arange(batch_size), actions] = 2 * (q_selected - targets) / batch_size

        dW3 = a2.T @ dq
        db3 = np.sum(dq, axis=0)
        da2 = dq @ self.W3.T
        dz2 = da2 * (z2 > 0)

        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0)

        dW1 = states.T @ dz1
        db1 = np.sum(dz1, axis=0)

        # 梯度下降
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

        return float(loss)

    def save(self, path: Path):
        params = {
            "W1": self.W1, "b1": self.b1,
            "W2": self.W2, "b2": self.b2,
            "W3": self.W3, "b3": self.b3,
        }
        with open(path, "wb") as f:
            pickle.dump(params, f)

    def load(self, path: Path):
        with open(path, "rb") as f:
            params = pickle.load(f)
        self.W1 = params["W1"]
        self.b1 = params["b1"]
        self.W2 = params["W2"]
        self.b2 = params["b2"]
        self.W3 = params["W3"]
        self.b3 = params["b3"]


# ═══════════════════════════════════════════
#  经验回放缓冲区
# ═══════════════════════════════════════════

class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        indices = np.random.choice(len(self.buffer), min(batch_size, len(self.buffer)), replace=False)
        batch = [self.buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ═══════════════════════════════════════════
#  DDQN 训练器
# ═══════════════════════════════════════════

class DDQNTrainer:
    """Double DQN 做市训练器"""

    def __init__(
        self,
        env: MarketMakingEnv,
        lr: float = 0.001,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: int = 5000,
        buffer_capacity: int = 50_000,
        batch_size: int = 64,
        target_update: int = 200,
    ):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update

        # Read dimensions from env (HFTFramework v2: 10-state, 11-action)
        state_dim = env.observation_space[0]
        action_dim = env.action_space

        if HAS_TORCH:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.q_net = QNetwork(state_dim=state_dim, action_dim=action_dim).to(self.device)
            self.target_net = QNetwork(state_dim=state_dim, action_dim=action_dim).to(self.device)
            self.target_net.load_state_dict(self.q_net.state_dict())
            self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
            self.loss_fn = nn.MSELoss()
        else:
            self.device = None
            self.q_net = NumpyQNetwork(state_dim=state_dim, action_dim=action_dim, lr=lr)
            self.target_net = NumpyQNetwork(state_dim=state_dim, action_dim=action_dim, lr=lr)
            # target 网络复制 q_net
            self._sync_target_numpy()

        self.buffer = ReplayBuffer(buffer_capacity)
        self.train_step_count = 0
        self.episode_rewards: list[float] = []

    def _sync_target_numpy(self):
        """NumPy 版：复制 Q 网络到 Target 网络"""
        if not HAS_TORCH:
            self.target_net.W1 = self.q_net.W1.copy()
            self.target_net.b1 = self.q_net.b1.copy()
            self.target_net.W2 = self.q_net.W2.copy()
            self.target_net.b2 = self.q_net.b2.copy()
            self.target_net.W3 = self.q_net.W3.copy()
            self.target_net.b3 = self.q_net.b3.copy()

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        """ε-greedy 动作选择"""
        if not evaluate and np.random.random() < self.epsilon:
            return np.random.randint(0, self.env.action_space)

        if HAS_TORCH:
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_net(state_t).cpu().numpy().flatten()
        else:
            q_values = self.q_net.forward(state)

        return int(np.argmax(q_values))

    def train_episode(self) -> float:
        """训练一个 episode，返回总奖励"""
        state = self.env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action = self.select_action(state)
            next_state, reward, done, info = self.env.step(action)

            self.buffer.push(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

            # 经验回放训练
            if len(self.buffer) >= self.batch_size:
                self._train_step()

            # ε 衰减
            self.epsilon = max(
                self.epsilon_end,
                self.epsilon - (1.0 - self.epsilon_end) / self.epsilon_decay,
            )
            self.train_step_count += 1

            # 更新 Target 网络
            if self.train_step_count % self.target_update == 0:
                if HAS_TORCH:
                    self.target_net.load_state_dict(self.q_net.state_dict())
                else:
                    self._sync_target_numpy()

        self.episode_rewards.append(total_reward)
        return total_reward

    def _train_step(self):
        """从经验回放中采样并训练一步"""
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        if HAS_TORCH:
            states_t = torch.FloatTensor(states).to(self.device)
            actions_t = torch.LongTensor(actions).unsqueeze(1).to(self.device)
            rewards_t = torch.FloatTensor(rewards).to(self.device)
            next_states_t = torch.FloatTensor(next_states).to(self.device)
            dones_t = torch.FloatTensor(dones).to(self.device)

            # DDQN: Q(s,a) ← r + γ * Q_target(s', argmax Q(s'))
            with torch.no_grad():
                next_actions = self.q_net(next_states_t).argmax(1, keepdim=True)
                next_q = self.target_net(next_states_t).gather(1, next_actions).squeeze()
                target = rewards_t + self.gamma * next_q * (1 - dones_t)

            current_q = self.q_net(states_t).gather(1, actions_t).squeeze()
            loss = self.loss_fn(current_q, target)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        else:
            # NumPy DDQN
            next_q_values = self.q_net.forward(next_states)
            next_actions = np.argmax(next_q_values, axis=1)
            target_q_values = self.target_net.forward(next_states)
            next_q = target_q_values[np.arange(len(next_states)), next_actions]
            targets = rewards + self.gamma * next_q * (1 - dones)

            self.q_net.train_step(states, actions, targets)

    def train(self, n_episodes: int = 500, log_interval: int = 50):
        """完整训练流程"""
        print(f"\n[RL] DDQN 做市训练")
        print(f"   环境步数: {self.env.n_steps}")
        print(f"   框架: {'PyTorch' if HAS_TORCH else 'NumPy (纯 CPU)'}")
        print(f"   轮数: {n_episodes}")
        print(f"   Batch: {self.batch_size}")
        print(f"   开始 ε={self.epsilon:.2f}\n")

        best_reward = -float("inf")
        start_time = datetime.now()

        for ep in range(1, n_episodes + 1):
            total_reward = self.train_episode()

            if ep % log_interval == 0:
                avg_reward = np.mean(self.episode_rewards[-log_interval:])
                elapsed = (datetime.now() - start_time).total_seconds()
                print(
                    f"  Ep {ep:4d}/{n_episodes} | "
                    f"Avg Reward: {avg_reward:+.1f} | "
                    f"ε: {self.epsilon:.3f} | "
                    f"Buffer: {len(self.buffer):,} | "
                    f"Time: {elapsed:.0f}s"
                )

            # 保存最佳模型
            if total_reward > best_reward:
                best_reward = total_reward
                self.save("best_model")

        self.save("final_model")
        print(f"\n[OK] 训练完成! 最佳奖励: {best_reward:+.1f}")

    def save(self, name: str = "model"):
        """保存模型"""
        Config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        if HAS_TORCH:
            torch.save(self.q_net.state_dict(), Config.MODEL_DIR / f"{name}.pth")
        else:
            self.q_net.save(Config.MODEL_DIR / f"{name}.npz")
        print(f"  [SAVE] 模型已保存: {Config.MODEL_DIR / name}")

    def load(self, name: str = "best_model"):
        """加载模型"""
        if HAS_TORCH:
            path = Config.MODEL_DIR / f"{name}.pth"
            if path.exists():
                self.q_net.load_state_dict(torch.load(path, map_location=self.device))
                self.target_net.load_state_dict(self.q_net.state_dict())
                print(f"  [DIR] 模型已加载: {path}")
        else:
            path = Config.MODEL_DIR / f"{name}.npz"
            if path.exists():
                self.q_net.load(path)
                self._sync_target_numpy()
                print(f"  [DIR] 模型已加载: {path}")


# ═══════════════════════════════════════════
#  入口
# ═══════════════════════════════════════════

if __name__ == "__main__":
    from data.collector import DataCollector

    # 1. 下载数据
    print("[DATA] 下载训练数据...")
    collector = DataCollector()
    df = collector.download_history(days=30)

    # 2. 拆分训练/测试
    split = int(len(df) * 0.8)
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]

    # 3. 创建环境
    env = MarketMakingEnv(train_df, initial_cash=10000)
    print(f"   训练数据: {len(train_df)} 根K线")

    # 4. 训练
    trainer = DDQNTrainer(env, lr=0.001, epsilon_decay=3000)
    trainer.train(n_episodes=300 if HAS_TORCH else 200)

    # 5. 测试
    print("\n[TEST] 样本外测试...")
    test_env = MarketMakingEnv(test_df, initial_cash=10000)
    trainer.load("best_model")

    state = test_env.reset()
    done = False
    total_test_reward = 0
    while not done:
        action = trainer.select_action(state, evaluate=True)
        state, reward, done, _ = test_env.step(action)
        total_test_reward += reward

    print(f"   测试总奖励: {total_test_reward:+.1f}")
    print(f"   最终权益: ${test_env.prev_equity:,.2f}")
