"""Quick live test — spot mode, 45s"""
import sys, time, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from live.executor import LiveExecutor

# Override to spot mode for testing
import config
config.Config.TRADING_PAIR = "BTC/USDT"

executor = LiveExecutor(use_rl=False)
executor.symbol = "BTC/USDT"  # spot symbol
executor.exchange.options["defaultType"] = "spot"
executor.quote_interval = 5

def auto_stop():
    print("\n[STOP] Time limit reached")
    executor.running = False

timer = threading.Timer(45, auto_stop)
timer.start()

print("[START] Running live spot executor for 45s...")
executor.run()
print("[DONE] Live executor test complete")
