"""
OKX_bot 生产级启动器 — 24H 运行 + 崩溃自动恢复
用法: python run_24h.py
"""
import sys, time, signal, threading, os
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

HEALTH_FILE = Path(__file__).parent / "logs" / "health.txt"
CRASH_LOG = Path(__file__).parent / "logs" / "crashes.log"
MAX_RESTARTS = 20  # 最多自动重启 20 次
RESTART_DELAY = 5  # 崩溃后等 5 秒重启


def write_health(status: str, msg: str = ""):
    """写入健康状态"""
    HEALTH_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(HEALTH_FILE, "w") as f:
        f.write(f"{datetime.now().isoformat()}|{status}|{msg}")


def log_crash(msg: str):
    """记录崩溃"""
    CRASH_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(CRASH_LOG, "a") as f:
        f.write(f"{datetime.now().isoformat()} | {msg}\n")


def run_executor():
    """运行 executor，捕获所有异常"""
    from live.executor import LiveExecutor
    executor = LiveExecutor(use_rl=True)
    executor.quote_interval = 30
    executor.run()


def main():
    print("=" * 55)
    print(f"  OKX_bot 24H 生产运行")
    print(f"  启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  最大重启: {MAX_RESTARTS} 次")
    print("=" * 55)

    write_health("starting", "Executor starting")

    # 启动 Dashboard
    from dashboard.app import run_dashboard
    dash_thread = threading.Thread(
        target=lambda: run_dashboard(host="0.0.0.0", port=8050, debug=False),
        daemon=True,
    )
    dash_thread.start()
    time.sleep(1)
    print(f"\n  Dashboard: http://localhost:8050\n")

    # 主循环：自动重启
    restart_count = 0

    while restart_count <= MAX_RESTARTS:
        try:
            write_health("running", f"Restarts: {restart_count}")
            run_executor()
            # 正常退出
            write_health("stopped", "Normal exit")
            print("\n[DONE] Executor 正常退出")
            break

        except KeyboardInterrupt:
            write_health("stopped", "User interrupt")
            print("\n[STOP] 用户中断")
            break

        except Exception as e:
            restart_count += 1
            msg = f"Crash #{restart_count}: {type(e).__name__}: {e}"
            log_crash(msg)
            write_health("crashed", msg)

            if restart_count > MAX_RESTARTS:
                print(f"\n[FATAL] 已达最大重启次数 ({MAX_RESTARTS})，停止")
                write_health("fatal", f"Max restarts reached")
                break

            print(f"\n[CRASH] {msg}")
            print(f"[RESTART] {RESTART_DELAY}s 后第 {restart_count} 次重启...")
            time.sleep(RESTART_DELAY)

    write_health("exited", f"Total restarts: {restart_count}")
    print(f"\n[END] 运行结束，共重启 {restart_count} 次")


if __name__ == "__main__":
    main()
