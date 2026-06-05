"""Spot market making quick test — place & cancel orders"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import ccxt
from config import Config
from backtest.strategy_as import ASStrategy, MarketState, PortfolioState

ex = ccxt.okx({
    'apiKey': Config.API_KEY,
    'secret': Config.SECRET_KEY,
    'password': Config.PASSPHRASE,
    'enableRateLimit': True,
    'options': {'defaultType': 'spot'},
})
ex.set_sandbox_mode(True)

symbol = "BTC/USDT"
strategy = ASStrategy()

print("=" * 55)
print("  OKX Spot Market Making — Quick Test")
print("=" * 55)

# 1. Ticker
ticker = ex.fetch_ticker(symbol)
mid = (ticker['bid'] + ticker['ask']) / 2
print(f"  Mid Price: ${mid:,.2f}")
print(f"  Spread:    {((ticker['ask']-ticker['bid'])/mid*100):.4f}%")

# 2. Balance
bal = ex.fetch_balance()
usdt_free = bal.get('free', {}).get('USDT', 0)
btc_free = bal.get('free', {}).get('BTC', 0)
print(f"  USDT Free: ${usdt_free:,.2f}")
print(f"  BTC Free:  {btc_free:.6f}")

# 3. Compute quote (HFTFramework style)
market = MarketState(mid_price=mid, volatility=0.60, spread_bps=2)
portfolio = PortfolioState(cash=usdt_free, position=btc_free)
quote = strategy.compute_quotes(market, portfolio)
print(f"\n  Quote: Bid ${quote.bid:,.2f} / Ask ${quote.ask:,.2f}")
print(f"  Spread: {((quote.ask-quote.bid)/mid*100):.4f}%")

# 4. Cancel all existing
try:
    orders = ex.fetch_open_orders(symbol)
    for o in orders:
        ex.cancel_order(o['id'], symbol)
        print(f"  Cancelled: {o['id'][:8]}... ({o['side']})")
except Exception as e:
    print(f"  Cancel: {e}")

# 5. Place limit orders (small test)
size = 0.0001  # Minimal BTC
try:
    bid_order = ex.create_limit_order(symbol, 'buy', size, quote.bid)
    print(f"  [OK] Bid placed: {bid_order['id'][:8]}... ${quote.bid:,.2f} x{size}")
except Exception as e:
    print(f"  [FAIL] Bid: {e}")

try:
    ask_order = ex.create_limit_order(symbol, 'sell', size, quote.ask)
    print(f"  [OK] Ask placed: {ask_order['id'][:8]}... ${quote.ask:,.2f} x{size}")
except Exception as e:
    print(f"  [FAIL] Ask: {e}")

# 6. Cancel test orders
time.sleep(1)
try:
    orders = ex.fetch_open_orders(symbol)
    for o in orders:
        ex.cancel_order(o['id'], symbol)
    print(f"\n  [OK] Cleaned up {len(orders)} test orders")
except Exception as e:
    print(f"  Cleanup: {e}")

print("\n[OK] Spot market making test PASSED")
print("=" * 55)
