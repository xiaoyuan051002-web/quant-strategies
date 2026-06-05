"""
OKX_bot 配置中心
从 .env 加载，提供统一配置入口
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env
env_path = Path(__file__).parent / ".env"
load_dotenv(env_path, override=True)


class Config:
    """全局配置单例"""

    # ── OKX API ──────────────────────────────
    API_KEY = os.getenv("OKX_API_KEY", "")
    SECRET_KEY = os.getenv("OKX_SECRET_KEY", "")
    PASSPHRASE = os.getenv("OKX_PASSPHRASE", "")
    LABEL = os.getenv("OKX_LABEL", "量化 01")
    PERMISSIONS = os.getenv("OKX_PERMISSIONS", "read,trade")

    # ── 交易配置 ──────────────────────────────
    TRADING_PAIR = os.getenv("TRADING_PAIR", "BTC/USDT")
    INITIAL_CAPITAL = float(os.getenv("INITIAL_CAPITAL", "10000"))
    MAX_POSITION_CT = float(os.getenv("MAX_POSITION_CT", "5"))      # V1: 最大持仓 5 张
    MAX_DAILY_LOSS_USD = float(os.getenv("MAX_DAILY_LOSS_USD", "100"))  # V1: 日亏损上限 $100

    # ── 合约配置 ──────────────────────────────
    CONTRACT_TYPE = "swap"        # swap = 永续合约
    CONTRACT_SIZE = 0.01           # BTC-USDT-SWAP 每张 = 0.01 BTC
    LEVERAGE = int(os.getenv("LEVERAGE", "10"))  # 杠杆倍数 10x

    # ── 交易所配置 ────────────────────────────
    EXCHANGE_ID = "okx"
    TESTNET = True   # True = 模拟盘, False = 实盘 (当前 API Key 为模拟盘密钥)

    # ── 路径 ──────────────────────────────────
    ROOT_DIR = Path(__file__).parent
    DATA_DIR = ROOT_DIR / "data"
    LOG_DIR = ROOT_DIR / "logs"
    MODEL_DIR = ROOT_DIR / "models"

    # ── 做市参数 ──────────────────────────────
    # ── 做市参数 (V1 高手续费优化) ──
    # V1 swap: Maker 0.020% / Taker 0.050% → 需宽价差覆盖成本
    MM_MIN_SPREAD_BPS = 6       # 最小价差 6bps (覆盖maker往返4bps+2bps安全边际)
    MM_MAX_SPREAD_BPS = 400     # 最大价差 400bps
    MM_ORDER_TIMEOUT_SEC = 120  # 挂单超时 (秒)
    MM_QUOTE_UPDATE_SEC = 30    # 报价更新间隔 (秒)
    MM_GAMMA = 0.0529           # GA优化
    MM_KAPPA = 500.0            # 修正: 高κ使价差合理 (~40bps基础)
    MM_TARGET_POSITION = 0.0    # 目标净持仓
    MM_BASE_ORDER_CT = 1        # 基础挂单量 (合约张数)
    MM_FUNDING_BIAS = 0.2       # 资金费率偏向

    @classmethod
    def validate(cls) -> list[str]:
        """检查配置完整性，返回问题列表"""
        issues = []
        if not cls.API_KEY:
            issues.append("[FAIL] OKX_API_KEY 未设置")
        if not cls.SECRET_KEY:
            issues.append("[FAIL] OKX_SECRET_KEY 未设置")
        if not cls.PASSPHRASE:
            issues.append("[WARN]  OKX_PASSPHRASE 为空（如不需要可忽略）")
        return issues

    @classmethod
    def summary(cls) -> str:
        """打印配置摘要（隐藏敏感信息）"""
        return f"""
╔══════════════════════════════════════╗
║        OKX_bot 配置摘要               ║
╠══════════════════════════════════════╣
║  API Key    : {cls.API_KEY[:12]}...{cls.API_KEY[-4:]}
║  Secret     : {cls.SECRET_KEY[:8]}...{cls.SECRET_KEY[-4:]}
║  Passphrase : {'(已设置)' if cls.PASSPHRASE else '(空)'}
║  备注名      : {cls.LABEL}
║  权限        : {cls.PERMISSIONS}
║  交易对      : {cls.TRADING_PAIR}-SWAP
║  初始资金    : ${cls.INITIAL_CAPITAL:,.0f}
║  杠杆        : {cls.LEVERAGE}x
║  最大持仓    : {cls.MAX_POSITION_CT} 张 (名义 ${cls.MAX_POSITION_CT * cls.CONTRACT_SIZE * 100000:,.0f})
║  日亏损上限  : ${cls.MAX_DAILY_LOSS_USD:.0f}
║  模式        : {'模拟盘' if cls.TESTNET else '实盘'}
╚══════════════════════════════════════╝
"""


if __name__ == "__main__":
    print(Config.summary())
    issues = Config.validate()
    if issues:
        print("配置问题：")
        for i in issues:
            print(f"  {i}")
    else:
        print("[OK] 配置完整")
