"""
OKX API 连接测试
验证 API Key 有效性、查询账户余额、测试行情接收
"""
import sys
import ccxt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import Config


def test_connection():
    """测试 OKX 连接并打印详细诊断"""
    print(Config.summary())

    issues = Config.validate()
    if any("[FAIL]" in i for i in issues):
        for i in issues:
            print(f"  {i}")
        print("\n[STOP] 配置有致命错误，请先修复 .env 文件")
        return False

    # ── 1. 创建交易所实例 ──────────────────
    print("━" * 44)
    print("▶ 测试 1/5: 创建交易所实例")
    exchange = ccxt.okx({
        "apiKey": Config.API_KEY,
        "secret": Config.SECRET_KEY,
        "password": Config.PASSPHRASE,
        "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    })

    if Config.TESTNET:
        exchange.set_sandbox_mode(True)
        print("  [OK] 实例已创建（模拟盘模式）")
    else:
        print("  [OK] 实例已创建（实盘模式）")

    # ── 2. 加载市场 ────────────────────────
    print("▶ 测试 2/5: 加载交易市场数据")
    try:
        markets = exchange.load_markets()
        print(f"  [OK] 已加载 {len(markets)} 个交易对")
    except Exception as e:
        print(f"  [FAIL] 加载市场失败: {e}")
        return False

    # ── 3. 获取行情 ────────────────────────
    print(f"▶ 测试 3/5: 获取 {Config.TRADING_PAIR} 行情")
    try:
        ticker = exchange.fetch_ticker(Config.TRADING_PAIR)
        print(f"  [OK] 最新价 : ${ticker['last']:,.2f}")
        print(f"  [OK] 买一   : ${ticker['bid']:,.2f}")
        print(f"  [OK] 卖一   : ${ticker['ask']:,.2f}")
        print(f"  [OK] 价差   : {((ticker['ask'] - ticker['bid']) / ticker['last'] * 100):.4f}%")
        print(f"  [OK] 24h成交量 : {ticker['baseVolume']:,.2f} BTC")
    except Exception as e:
        print(f"  [FAIL] 获取行情失败: {e}")
        return False

    # ── 4. 查询账户余额 ────────────────────
    print("▶ 测试 4/5: 查询账户余额（验证 API Key 权限）")
    try:
        balance = exchange.fetch_balance()
        total_equity = balance.get("total", {}).get("USDT", 0)
        free_usdt = balance.get("free", {}).get("USDT", 0)
        free_btc = balance.get("free", {}).get("BTC", 0)
        print(f"  [OK] 总权益(USDT) : ${total_equity:,.2f}")
        print(f"  [OK] 可用 USDT    : ${free_usdt:,.2f}")
        print(f"  [OK] 可用 BTC     : {free_btc:.6f}")
    except Exception as e:
        print(f"  [FAIL] 查询余额失败: {e}")
        print("     → 检查 1: Secret Key 是否正确")
        print("     → 检查 2: IP 白名单是否已配置")
        print("     → 检查 3: API Key 权限是否包含「读取」")
        return False

    # ── 5. 测试交易权限（仅查询，不实际下单） ──
    print("▶ 测试 5/5: 验证交易权限")
    if "trade" in Config.PERMISSIONS:
        try:
            open_orders = exchange.fetch_open_orders(Config.TRADING_PAIR)
            print(f"  [OK] 交易权限正常（当前挂单数: {len(open_orders)}）")
        except Exception as e:
            print(f"  [WARN]  交易权限异常: {e}")
            print("     → 模拟盘可忽略，实盘请检查 API Key 权限设置")
    else:
        print(f"  [WARN]  未配置交易权限，跳过")

    # ── 总结 ────────────────────────────────
    print("━" * 44)
    print("[OK] 全部测试通过 — OKX API 连接正常")
    print(f"   交易对 : {Config.TRADING_PAIR}")
    print(f"   模式   : {'模拟盘' if Config.TESTNET else '实盘'}")
    print(f"   可用资金: ${free_usdt:,.2f} USDT")
    return True


if __name__ == "__main__":
    success = test_connection()
    sys.exit(0 if success else 1)
