"""Quick live test with metrics — 120s"""
import sys, time, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from live.executor import LiveExecutor

executor = LiveExecutor(use_rl=False)
executor.quote_interval = 5

def auto_stop():
    print("\n[STOP] 120s reached")
    executor.running = False

timer = threading.Timer(120, auto_stop)
timer.start()

print("[START] Live swap with metrics — 120s")
executor.run()
print("[DONE]")
