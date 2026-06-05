"""Live swap market making test — 60s"""
import sys, time, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from live.executor import LiveExecutor

executor = LiveExecutor(use_rl=False)
executor.quote_interval = 5  # faster for testing

def auto_stop():
    print("\n[STOP] 60s time limit reached")
    executor.running = False

timer = threading.Timer(60, auto_stop)
timer.start()

print("[START] Live swap market making — 60s test")
executor.run()
print("[DONE]")
