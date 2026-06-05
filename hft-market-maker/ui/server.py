"""
ui/server.py — HFT Market Maker 后端 API 服务 (FastAPI)

提供 REST + WebSocket 双通道：
  GET  /api/snapshot  — 当前指标快照
  GET  /api/equity    — 净值曲线
  GET  /api/trades    — 最近成交
  WS   /ws            — 实时推送 (每秒)

启动: uvicorn ui.server:app --host 0.0.0.0 --port 8502
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ── Config ──────────────────────────────────────────────

METRICS_PATH = os.path.join("logs", "metrics.json")

app = FastAPI(title="HFT Market Maker API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── WebSocket 连接池 ────────────────────────────────────

_ws_clients: list[WebSocket] = []


def _read_metrics() -> dict | None:
    path = Path(METRICS_PATH)
    if not path.exists():
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


# ═══════════════════════════════════════════════════════
# REST Endpoints
# ═══════════════════════════════════════════════════════


@app.get("/api/snapshot")
async def api_snapshot():
    """当前完整指标快照。"""
    data = _read_metrics()
    if data is None:
        return JSONResponse({"error": "no data"}, status_code=503)
    return data.get("snapshot", {})


@app.get("/api/equity")
async def api_equity():
    """净值曲线数据。"""
    data = _read_metrics()
    if data is None:
        return JSONResponse({"error": "no data"}, status_code=503)
    return data.get("equity_curve", [])


@app.get("/api/trades")
async def api_trades(limit: int = 50):
    """最近 N 笔成交记录。"""
    data = _read_metrics()
    if data is None:
        return JSONResponse({"error": "no data"}, status_code=503)
    trades = data.get("recent_trades", [])
    return trades[-limit:]


@app.get("/api/health")
async def api_health():
    """健康检查。"""
    data = _read_metrics()
    return {
        "status": "ok" if data else "waiting",
        "has_data": data is not None,
    }


# ═══════════════════════════════════════════════════════
# WebSocket — 实时推送
# ═══════════════════════════════════════════════════════


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    _ws_clients.append(ws)
    try:
        while True:
            data = _read_metrics()
            if data:
                try:
                    await ws.send_json(data.get("snapshot", {}))
                except Exception:
                    break
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        pass
    finally:
        if ws in _ws_clients:
            _ws_clients.remove(ws)


# ═══════════════════════════════════════════════════════
# 启动
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8502, log_level="info")
