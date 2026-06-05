"""Quick live test — run executor for 45s then stop"""
import sys, time, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from live.executor import LiveExecutor

executor = LiveExecutor(use_rl=False)
executor.quote_interval = 5

# Auto-stop after 45s
def auto_stop():
    print("\n[STOP] Time limit reached")
    executor.running = False

timer = threading.Timer(45, auto_stop)
timer.start()

print("[START] Running live executor for 45s...")
executor.run()
print("[DONE] Live executor test complete")
