"""
HFT Market Maker — 启动入口 / 协程编排 / 优雅退出

启动顺序
────────
RiskAgent → DataAgent（等待首条数据 + 缓冲就绪）→ FactorAgent / PricingAgent / ExecutionAgent

使用方式
────────
    # 模拟盘 dry-run（不真实下单，测试逻辑）
    python main.py

    # 模拟盘实单（需要 OKX demo API key）
    python main.py --live

    # 实盘（需要 OKX 实盘 API key）
    python main.py --live --no-demo

    # UI 仪表盘（另开终端）
    streamlit run ui/dashboard.py
"""

import argparse
import asyncio
import logging
import os
import sys
import time

from agents.data import DataAgent
from agents.execution import ExecutionAgent
from agents.factor import FactorAgent
from agents.pricing import PricingAgent
from agents.risk import RiskAgent
from config import cfg
from core.bus import Bus
from core.metrics import MetricsStore

# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------

LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "hft_maker.log")


def setup_logging() -> None:
    """配置双输出日志：控制台 + 文件，统一格式。"""
    os.makedirs(LOG_DIR, exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s [%(name)s] %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(fmt)
    console.setLevel(logging.DEBUG)

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(fmt)
    file_handler.setLevel(logging.DEBUG)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(console)
    root.addHandler(file_handler)

    # 抑制第三方库自身过于冗长的 DEBUG 日志
    logging.getLogger("okx").setLevel(logging.WARNING)
    logging.getLogger("websockets").setLevel(logging.WARNING)


logger = logging.getLogger("hft_maker")

# ---------------------------------------------------------------------------
# 等待数据就绪
# ---------------------------------------------------------------------------

DATA_READY_TIMEOUT = 30.0  # 最长等待秒数


async def _wait_data_ready(data_agent: DataAgent) -> bool:
    """等待 DataAgent 缓冲区积累足够数据。

    返回 True 表示就绪；超时返回 False。
    """
    deadline = time.monotonic() + DATA_READY_TIMEOUT
    min_buffer = cfg.window_size // 2

    while time.monotonic() < deadline:
        buf_len = len(data_agent.snapshot_buffer)
        if buf_len >= min_buffer:
            return True
        await asyncio.sleep(0.2)

    return False

# ---------------------------------------------------------------------------
# 心跳
# ---------------------------------------------------------------------------

HEARTBEAT_INTERVAL = 30.0


async def _heartbeat(
    tasks: dict[str, asyncio.Task[None]],
    data_agent: DataAgent,
    risk_agent: RiskAgent,
    interval: float = HEARTBEAT_INTERVAL,
) -> None:
    """每 interval 秒打印各 Agent 存活状态 + 写入 metrics.json 供 UI 消费。"""
    while True:
        await asyncio.sleep(interval)
        alive = {name: not t.done() for name, t in tasks.items() if name != "heartbeat"}
        logger.info(
            "HEARTBEAT | alive=%s | buffer=%d | daily_pnl=%+.4f",
            alive,
            len(data_agent.snapshot_buffer),
            risk_agent.daily_pnl,
        )

# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

async def _metrics_writer(store: MetricsStore, interval: float = 1.0) -> None:
    """每秒将 MetricsStore 快照写入 JSON 文件供 UI 读取。"""
    while True:
        await asyncio.sleep(interval)
        try:
            os.makedirs("logs", exist_ok=True)
            store.dump_json(os.path.join("logs", "metrics.json"))
        except Exception:
            pass


async def main() -> None:
    """编排所有 Agent 的启动、运行和退出。"""

    # ── 0. 环境变量检查（dry_run 模式下不强制要求） ──
    api_key = os.environ.get("OKX_API_KEY", "")
    api_secret = os.environ.get("OKX_API_SECRET", "")
    passphrase = os.environ.get("OKX_PASSPHRASE", "")

    if not cfg.dry_run and (not api_key or not api_secret or not passphrase):
        print(
            "FATAL: OKX_API_KEY / OKX_API_SECRET / OKX_PASSPHRASE "
            "not set in environment (required for live trading)",
            file=sys.stderr,
        )
        sys.exit(1)

    # ── 1. 日志 ──
    setup_logging()
    logger.info("=" * 50)
    logger.info("HFT Market Maker starting — symbol=%s", cfg.symbol)
    logger.info("=" * 50)

    # ── 2. 创建实例 ──
    bus = Bus.instance()
    store = MetricsStore.instance()
    logger.info("MetricsStore initialized")

    data_agent = DataAgent(bus)
    factor_agent = FactorAgent(bus)
    pricing_agent = PricingAgent(bus)
    execution_agent = ExecutionAgent(bus, data_agent)
    risk_agent = RiskAgent(bus, data_agent)

    tasks: dict[str, asyncio.Task[None]] = {}

    # ── 3. 按序启动 ──
    try:
        # 3a. RiskAgent 先跑（后台轮询）
        tasks["risk"] = asyncio.create_task(risk_agent.start(), name="risk")
        logger.info("RiskAgent started")

        # 3b. DataAgent 连接交易所
        tasks["data"] = asyncio.create_task(data_agent.start(), name="data")
        logger.info("DataAgent started — waiting for first data ...")

        # 3c. 等待数据就绪
        ready = await _wait_data_ready(data_agent)
        if not ready:
            logger.error(
                "DataAgent timeout after %.0fs — no data received", DATA_READY_TIMEOUT
            )
            return

        logger.info(
            "DataAgent ready — snapshot_buffer=%d  window_size/2=%d",
            len(data_agent.snapshot_buffer),
            cfg.window_size // 2,
        )

        # 3d. 启动下游 Agent
        tasks["factor"] = asyncio.create_task(factor_agent.start(), name="factor")
        tasks["pricing"] = asyncio.create_task(pricing_agent.start(), name="pricing")
        tasks["execution"] = asyncio.create_task(execution_agent.start(), name="execution")
        tasks["heartbeat"] = asyncio.create_task(
            _heartbeat(tasks, data_agent, risk_agent), name="heartbeat"
        )
        tasks["metrics_dump"] = asyncio.create_task(
            _metrics_writer(store), name="metrics_dump"
        )

        logger.info("All agents running — %d tasks", len(tasks))

        # 3e. 阻塞等待（直到异常或中断）
        await asyncio.gather(*tasks.values())

    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received — starting graceful shutdown")

    except Exception:
        logger.exception("Fatal error in agent loop")

    finally:
        # ── 4. 优雅退出 ──
        logger.info("Cancelling all open orders ...")
        try:
            await asyncio.wait_for(execution_agent.cancel_all(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("cancel_all timed out after 5s")
        except Exception:
            logger.exception("Error during cancel_all")

        # ── 5. PnL 汇总 ──
        logger.info(
            "=== SHUTDOWN SUMMARY ==========================\n"
            "  Daily PnL:       %+.4f\n"
            "  Initial Equity:  %.4f\n"
            "  Final Equity:    %.4f\n"
            "  ==============================================",
            risk_agent.daily_pnl,
            risk_agent.initial_equity,
            risk_agent.initial_equity + risk_agent.daily_pnl,
        )

        # ── 6. 清理任务 ──
        for name, t in tasks.items():
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)

        # 关闭 DataAgent 连接
        try:
            await data_agent.stop()
        except Exception:
            pass

        logger.info("Shutdown complete — goodbye")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HFT Market Maker — OKX Live/Demo Trading"
    )
    parser.add_argument(
        "--live", action="store_true",
        help="Enable live order placement (disable dry_run)",
    )
    parser.add_argument(
        "--no-demo", action="store_true",
        help="Use live OKX API instead of demo (flag=0)",
    )
    parser.add_argument(
        "--leverage", type=int, default=None,
        help="Override leverage (default from config: 10)",
    )
    args = parser.parse_args()

    # 应用 CLI 覆盖到 cfg（frozen dataclass → 需要重建）
    if args.live:
        cfg = __import__("config").cfg
        object.__setattr__(cfg, "dry_run", False)
    if args.no_demo:
        object.__setattr__(cfg, "use_demo", False)
    if args.leverage is not None:
        object.__setattr__(cfg, "leverage", args.leverage)

    asyncio.run(main())
