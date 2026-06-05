#!/usr/bin/env python
"""
OKX_bot — 分钟级做市量化系统
CLI 统一入口

用法:
    python main.py download      下载历史数据
    python main.py backtest      运行 A-S 回测
    python main.py train         训练 RL 模型
    python main.py backtest-rl   用训练好的 RL 模型回测
    python main.py live          启动实盘做市（模拟盘）
    python main.py test          连接测试
    python main.py info          系统信息
"""
from __future__ import annotations

import sys
import argparse
from pathlib import Path

# 确保项目根在 path 中
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))


def cmd_download(args):
    """下载历史分钟K线数据"""
    from data.collector import DataCollector
    collector = DataCollector()
    days = getattr(args, "days", 30)
    collector.download_history(days=days)


def cmd_backtest(args):
    """运行 A-S 规则式回测"""
    from data.collector import DataCollector
    from backtest.engine import BacktestEngine
    from config import Config

    # 1. 加载数据
    collector = DataCollector()
    data_dir = Config.DATA_DIR
    parquet_files = sorted(data_dir.glob("ohlcv_1m_*.parquet"))

    import pandas as pd

    if parquet_files:
        print(f"[DIR] 从本地加载 {len(parquet_files)} 个 Parquet 文件...")
        dfs = [pd.read_parquet(f) for f in parquet_files]
        df = pd.concat(dfs, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")
        print(f"   共 {len(df):,} 根K线")
    else:
        print("[DATA] 本地无数据，先下载...")
        collector.download_history(days=getattr(args, "days", 30))
        parquet_files = sorted(data_dir.glob("ohlcv_1m_*.parquet"))
        if not parquet_files:
            print("[FAIL] 数据下载失败")
            return
        dfs = [pd.read_parquet(f) for f in parquet_files]
        df = pd.concat(dfs, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")

    # 2. 运行回测
    initial_cash = getattr(args, "cash", 10_000)
    print(f"\n[TEST] 运行回测 (初始资金 ${initial_cash:,})...")
    engine = BacktestEngine(initial_cash=initial_cash)
    equity_df = engine.run(df)
    engine.print_report(equity_df)


def cmd_train(args):
    """训练 RL 做市模型"""
    from data.collector import DataCollector
    from models.rl_env import MarketMakingEnv
    from models.rl_train import DDQNTrainer
    from config import Config

    # 加载数据
    collector = DataCollector()
    df = collector.download_history(days=getattr(args, "days", 60))

    # 拆分
    split = int(len(df) * 0.8)
    train_df = df.iloc[:split]

    # 环境
    env = MarketMakingEnv(train_df, initial_cash=getattr(args, "cash", 50_000))
    print(f"   训练数据: {len(train_df):,} 根K线 ({len(train_df)//1440} 天)")

    # 训练
    episodes = getattr(args, "episodes", 300)
    trainer = DDQNTrainer(env, lr=0.001, epsilon_decay=episodes)
    trainer.train(n_episodes=episodes)

    # 测试
    test_df = df.iloc[split:]
    test_env = MarketMakingEnv(test_df, initial_cash=getattr(args, "cash", 50_000))
    trainer.load("best_model")

    state = test_env.reset()
    done = False
    total = 0
    while not done:
        action = trainer.select_action(state, evaluate=True)
        state, reward, done, _ = test_env.step(action)
        total += reward

    print(f"\n[TEST] 样本外测试: 总奖励 {total:+.1f}, 最终权益 ${test_env.prev_equity:,.2f}")


def cmd_live(args):
    """启动实盘做市"""
    from live.executor import LiveExecutor

    if not args.yes:
        print("[WARN]  即将启动实盘做市引擎")
        print(f"   交易对: BTC/USDT")
        print(f"   模式:   模拟盘 (Demo Trading)")
        print(f"   最大持仓: 0.1 BTC")
        print(f"   日亏损上限: $200")
        print()
        confirm = input("   确认启动? [y/N]: ")
        if confirm.lower() != "y":
            print("   已取消")
            return

    executor = LiveExecutor()
    executor.run()


def cmd_test(args):
    """连接测试"""
    from test_connection import test_connection
    test_connection()


def cmd_info(args):
    """系统信息"""
    from config import Config
    from pathlib import Path

    print(Config.summary())

    # 依赖检查
    deps = {
        "ccxt": False, "numpy": False, "pandas": False,
        "pyarrow": False, "torch": False, "loguru": False,
    }
    for dep in deps:
        try:
            __import__(dep)
            deps[dep] = True
        except ImportError:
            pass

    print("依赖状态:")
    for dep, ok in deps.items():
        print(f"  {'[OK]' if ok else '[WARN] '} {dep}")

    # 数据统计
    data_dir = Config.DATA_DIR
    if data_dir.exists():
        parquets = list(data_dir.glob("*.parquet"))
        total_size = sum(f.stat().st_size for f in parquets)
        print(f"\n数据文件: {len(parquets)} 个 ({total_size/1024/1024:.1f} MB)")

    # 模型统计
    model_dir = Config.MODEL_DIR
    if model_dir.exists():
        models = list(model_dir.glob("*"))
        if models:
            print(f"模型文件: {len(models)} 个")


def main():
    parser = argparse.ArgumentParser(
        description="OKX_bot — 分钟级做市量化系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py download --days 30      下载30天历史数据
  python main.py backtest --cash 10000   A-S策略回测
  python main.py train --episodes 500    训练RL模型
  python main.py live --yes              启动实盘做市
  python main.py test                    测试API连接
  python main.py info                    系统信息
        """,
    )

    sub = parser.add_subparsers(dest="command", help="可用命令")

    # download
    p = sub.add_parser("download", help="下载历史数据")
    p.add_argument("--days", type=int, default=30)
    p.set_defaults(func=cmd_download)

    # backtest
    p = sub.add_parser("backtest", help="A-S 策略回测")
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--cash", type=int, default=10_000)
    p.set_defaults(func=cmd_backtest)

    # train
    p = sub.add_parser("train", help="训练 RL 模型")
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--cash", type=int, default=50_000)
    p.add_argument("--episodes", type=int, default=300)
    p.set_defaults(func=cmd_train)

    # live
    p = sub.add_parser("live", help="启动实盘做市")
    p.add_argument("--yes", action="store_true", help="跳过确认")
    p.set_defaults(func=cmd_live)

    # test
    p = sub.add_parser("test", help="测试 API 连接")
    p.set_defaults(func=cmd_test)

    # info
    p = sub.add_parser("info", help="系统信息")
    p.set_defaults(func=cmd_info)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()
