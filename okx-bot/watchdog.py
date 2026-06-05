"""
OKX_bot 健康检查 — 每分钟一次（轻量版，不调用 API）
"""
import sys, time, os, json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

HEALTH_FILE = Path("logs") / "health.txt"
METRICS_FILE = Path("logs") / "metrics.jsonl"
ALERT_FILE = Path("logs") / "alerts.log"


def alert(msg: str):
    ALERT_FILE.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    with open(ALERT_FILE, "a") as f:
        f.write(line + "\n")
    print(line)


def check():
    now = time.time()
    ok = True

    # 1. Health file
    if HEALTH_FILE.exists():
        age = now - os.path.getmtime(HEALTH_FILE)
        status = "OK" if age < 120 else "STALE"
        if age >= 120:
            alert(f"Health file stale ({age:.0f}s)")
            ok = False
    else:
        status = "MISSING"
        alert("Health file missing")
        ok = False

    # 2. Metrics file
    if METRICS_FILE.exists():
        age = now - os.path.getmtime(METRICS_FILE)
        m_status = "OK" if age < 300 else "STALE"
        if age >= 300:
            alert(f"No new metrics for {age/60:.0f}min")
            ok = False
        # Read last line for quick stats
        try:
            lines = open(METRICS_FILE, 'r', encoding='utf-8').readlines()
            latest = json.loads(lines[-1]) if lines else {}
            eq = latest.get('equity', 0)
            pos = latest.get('position', 0)
            pnl = latest.get('daily_pnl', 0)
        except:
            eq = pos = pnl = 0
    else:
        m_status = "MISSING"
        eq = pos = pnl = 0

    # 3. Position safety
    if abs(pos) > 10:
        alert(f"Position limit: {pos} > 10")
        ok = False

    # 4. PnL safety
    if pnl < -200:
        alert(f"Daily loss: ${abs(pnl):.0f} > $200")
        ok = False

    return {"ok": ok, "health": status, "metrics": m_status,
            "equity": eq, "position": pos, "pnl": pnl}


def main():
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Watchdog started (60s interval)")
    count = 0

    while True:
        count += 1
        r = check()
        icon = "[OK]" if r["ok"] else "[!!]"
        print(f"[{datetime.now().strftime('%H:%M:%S')}] #{count} {icon} "
              f"Health:{r['health']} Metrics:{r['metrics']} "
              f"Eq:${r['equity']:,.0f} Pos:{r['position']:.0f} PnL:${r['pnl']:+,.0f}")
        time.sleep(60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nWatchdog stopped")
