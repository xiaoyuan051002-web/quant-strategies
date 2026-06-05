"""
OKX_bot 一键启动 — Dashboard + Executor + AutoIterator
用法: python run_all.py
"""
import sys, time, threading, webbrowser
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from live.executor import LiveExecutor
from live.auto_iterator import AutoIterator
from dashboard.app import run_dashboard

DASHBOARD_PORT = 8050


def main():
    print("=" * 55)
    print("  OKX_bot v2.0 — 全栈启动")
    print("=" * 55)

    # 1. Dashboard (后台线程)
    print("\n[1/3] 启动监控面板...")
    dash_thread = threading.Thread(
        target=lambda: run_dashboard(host="0.0.0.0", port=DASHBOARD_PORT, debug=False),
        daemon=True
    )
    dash_thread.start()
    time.sleep(1.5)

    # 自动打开浏览器
    try:
        webbrowser.open(f"http://localhost:{DASHBOARD_PORT}")
    except Exception:
        pass

    # 2. 自我迭代引擎
    print("[2/3] 启动自我迭代引擎...")
    iterator = AutoIterator(
        eval_interval_hours=4.0,
        min_sharpe_threshold=0.0,
        retrain_episodes=200,
    )
    iterator.start()

    # 3. 实盘做市
    print("[3/3] 启动合约做市引擎...")
    executor = LiveExecutor(use_rl=False)
    executor.quote_interval = 30  # 30s 更新间隔

    print(f"""
{'='*55}
  系统已启动!
  
  📊 监控面板: http://localhost:{DASHBOARD_PORT}
  🤖 做市引擎: 运行中 ({executor.symbol})
  🔄 迭代引擎: {iterator.eval_interval/3600:.0f}h 评估间隔
  
  按 Ctrl+C 停止
{'='*55}
""")

    try:
        executor.run()
    except KeyboardInterrupt:
        print("\n[STOP] 收到退出信号...")
    finally:
        iterator.stop()
        print("[DONE] 系统已停止")


if __name__ == "__main__":
    main()
