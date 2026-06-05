"""
recorder.py — 从 OKX WebSocket 录制实时订单簿数据到 .npz 文件。

使用方式
────────
在 dry_run=True 模式下运行 DataAgent 时，可选开启录制：
    recorder = Recorder("BTC-USDT", "data/BTC-USDT_2025-01-15.npz")
    await recorder.start()
    # ... DataAgent 每次 OrderBook → recorder.record(orderbook)
    await recorder.stop()
"""

from __future__ import annotations

import logging
import time
from collections import deque

import numpy as np

from core.models import OrderBook

logger = logging.getLogger(__name__)

MAX_LEVELS = 20  # 录制前 20 档


class Recorder:
    """累积 OrderBook 快照，stop 时一次性写入 .npz。"""

    def __init__(self, symbol: str, filepath: str) -> None:
        self.symbol = symbol
        self.filepath = filepath
        self._records: deque[dict] = deque()

    def record(self, ob: OrderBook) -> None:
        """追加一帧快照到内存缓冲区。"""
        ts_us = int(ob.ts * 1_000_000)

        row: dict[str, float | int] = {"timestamp": ts_us}

        for i in range(MAX_LEVELS):
            row[f"ask_px_{i:02d}"] = (
                ob.ask_levels[i][0] if i < len(ob.ask_levels) else np.nan
            )
            row[f"ask_sz_{i:02d}"] = (
                ob.ask_levels[i][1] if i < len(ob.ask_levels) else np.nan
            )
            row[f"bid_px_{i:02d}"] = (
                ob.bid_levels[i][0] if i < len(ob.bid_levels) else np.nan
            )
            row[f"bid_sz_{i:02d}"] = (
                ob.bid_levels[i][1] if i < len(ob.bid_levels) else np.nan
            )

        self._records.append(row)

    def save(self) -> None:
        """将累积数据写入 .npz 文件并清空缓冲区。"""
        if not self._records:
            logger.warning("No records to save")
            return

        arrays: dict[str, np.ndarray] = {}
        keys = list(self._records[0].keys())

        for key in keys:
            arrays[key] = np.array([r[key] for r in self._records], dtype=np.float64)

        np.savez_compressed(self.filepath, **arrays)
        logger.info(
            "Saved %d snapshots → %s (%.1f MB)",
            len(self._records),
            self.filepath,
            sum(a.nbytes for a in arrays.values()) / 1_048_576,
        )
        self._records.clear()

    @property
    def count(self) -> int:
        return len(self._records)
