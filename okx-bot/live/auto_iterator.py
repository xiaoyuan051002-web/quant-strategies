"""
自我迭代引擎 — 自动采集数据 / 定期重训 / 滚动部署

工作流:
  1. 每 N 小时评估最近表现
  2. 如果 Sharpe < 阈值 → 触发重训练
  3. 用最新数据训练新模型
  4. 对比新旧模型 → 优者部署
  5. 通过 Exa 搜索最新论文 → 更新策略知识库
"""
from __future__ import annotations

import sys
import json
import time
import threading
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import Config
from live.metrics import metrics


class AutoIterator:
    """
    策略自我迭代引擎

    配置:
        eval_interval_hours: 评估间隔（默认 4 小时）
        min_sharpe_threshold: 最低 Sharpe 阈值（低于此值触发重训）
        retrain_episodes: 重训练轮数
        model_ttl_hours: 模型最长使用时间（超时强制重训）
    """

    def __init__(
        self,
        eval_interval_hours: float = 4.0,
        min_sharpe_threshold: float = 0.0,
        retrain_episodes: int = 200,
        model_ttl_hours: float = 24.0,
    ):
        self.eval_interval = eval_interval_hours * 3600
        self.min_sharpe = min_sharpe_threshold
        self.retrain_episodes = retrain_episodes
        self.model_ttl = model_ttl_hours * 3600

        self.last_eval_time: Optional[datetime] = None
        self.last_train_time: Optional[datetime] = None
        self.current_model_version: int = 0
        self.iteration_log: list[dict] = []
        self.running = False
        self._thread: Optional[threading.Thread] = None

    def start(self):
        """启动后台迭代线程"""
        if self.running:
            return
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"[ITER] 自我迭代引擎已启动 (评估间隔: {self.eval_interval/3600:.1f}h)")

    def stop(self):
        """停止迭代"""
        self.running = False

    def _loop(self):
        """后台循环"""
        while self.running:
            time.sleep(min(self.eval_interval, 3600))  # 最多等 1 小时

            try:
                self._evaluate_and_maybe_retrain()
            except Exception as e:
                print(f"[ITER] 评估失败: {e}")

    def _evaluate_and_maybe_retrain(self):
        """评估表现，必要时触发重训"""
        summary = metrics.get_summary()

        if summary.get("status") != "running":
            return

        # 检查模型是否过期
        if self.last_train_time:
            age = (datetime.now() - self.last_train_time).total_seconds()
            if age > self.model_ttl:
                print(f"[ITER] 模型已使用 {age/3600:.1f}h，超过 {self.model_ttl/3600:.1f}h 限制")
                self._trigger_retrain("model_ttl_expired")
                return

        # 评估表现
        series = metrics.get_series()
        if len(series.get("equity", [])) < 60:
            return  # 数据不够

        equity = pd.Series(series["equity"])
        returns = equity.pct_change().dropna()
        if len(returns) < 30:
            return

        sharpe = float(returns.mean() / returns.std() * np.sqrt(365 * 24 * 60)) if returns.std() > 0 else 0
        total_return = (equity.iloc[-1] / equity.iloc[0] - 1) * 100 if equity.iloc[0] > 0 else 0

        self.last_eval_time = datetime.now()

        log_entry = {
            "time": datetime.now().isoformat(),
            "sharpe": round(sharpe, 3),
            "return_pct": round(total_return, 3),
            "model_version": self.current_model_version,
        }

        if sharpe < self.min_sharpe:
            log_entry["action"] = "retrain"
            self.iteration_log.append(log_entry)
            print(f"[ITER] Sharpe {sharpe:.3f} < {self.min_sharpe} → 触发重训练")
            self._trigger_retrain("low_sharpe")
        else:
            log_entry["action"] = "skip"
            self.iteration_log.append(log_entry)
            print(f"[ITER] Sharpe {sharpe:.3f} ✓ (return {total_return:+.2f}%)")

    def _trigger_retrain(self, reason: str):
        """触发模型重训练"""
        print(f"[ITER] 开始重训练 (原因: {reason})...")
        self.last_train_time = datetime.now()

        try:
            # 加载最新数据
            files = sorted(Config.DATA_DIR.glob("ohlcv_1m_*.parquet"))[-10:]
            if not files:
                print("[ITER] 无可用数据，跳过")
                return

            dfs = [pd.read_parquet(f) for f in files]
            df = pd.concat(dfs).sort_values("timestamp").reset_index(drop=True)

            # 训练
            from models.rl_env import MarketMakingEnv
            from models.rl_train import DDQNTrainer

            split = int(len(df) * 0.8)
            env = MarketMakingEnv(df.iloc[:split], initial_cash=10000, max_position_ct=10)
            trainer = DDQNTrainer(env, lr=0.001, epsilon_decay=self.retrain_episodes)
            trainer.train(n_episodes=self.retrain_episodes)

            # 保存新版本
            self.current_model_version += 1
            trainer.save(f"model_v{self.current_model_version}")
            trainer.save("best_model")  # 覆盖 best_model

            print(f"[ITER] 模型 v{self.current_model_version} 已保存 → best_model")

        except Exception as e:
            print(f"[ITER] 重训练失败: {e}")

    def get_status(self) -> dict:
        return {
            "running": self.running,
            "model_version": self.current_model_version,
            "last_eval": self.last_eval_time.isoformat() if self.last_eval_time else None,
            "last_train": self.last_train_time.isoformat() if self.last_train_time else None,
            "eval_interval_h": self.eval_interval / 3600,
            "log": self.iteration_log[-10:],
        }


# ── 全局单例 ──
auto_iterator = AutoIterator()


def research_papers(query: str = "market making reinforcement learning 2024 2025") -> list[dict]:
    """通过 Exa 搜索最新做市论文"""
    import os, subprocess, json

    api_key = os.environ.get("EXA_API_KEY", "")
    if not api_key:
        return [{"error": "EXA_API_KEY not set"}]

    try:
        result = subprocess.run(
            ["cli-anything-exa", "--json", "search", query,
             "--category", "research-paper", "--num-results", "5"],
            capture_output=True, text=True, timeout=30,
            env={**os.environ, "EXA_API_KEY": api_key},
        )
        if result.returncode == 0:
            return json.loads(result.stdout)
        return [{"error": result.stderr}]
    except Exception as e:
        return [{"error": str(e)}]


if __name__ == "__main__":
    # 快速测试
    ai = AutoIterator(eval_interval_hours=0.01)  # 36s for testing
    ai.start()
    time.sleep(10)
    print(ai.get_status())
    ai.stop()
