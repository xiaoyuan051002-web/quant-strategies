"""
SQLite 持久化存储 — 数据重启不丢失
"""
import sqlite3
import json
import threading
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).parent.parent / "logs" / "okx_bot.db"


class DB:
    """SQLite 数据库（单例，线程安全）"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._init()
        return cls._instance

    def _init(self):
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._create_tables()

    def _create_tables(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                balance REAL DEFAULT 0,       -- 账户 USDT 余额
                equity REAL DEFAULT 0,         -- 策略跟踪权益（兼容旧）
                position REAL DEFAULT 0,
                mid_price REAL DEFAULT 0,
                bid REAL DEFAULT 0,
                ask REAL DEFAULT 0,
                spread_pct REAL DEFAULT 0,
                gamma REAL DEFAULT 1.0,
                daily_pnl REAL DEFAULT 0,
                total_trades INTEGER DEFAULT 0,
                active_orders INTEGER DEFAULT 0,
                estimated_fees REAL DEFAULT 0,
                volume REAL DEFAULT 0,
                funding_rate REAL DEFAULT 0,
                volatility REAL DEFAULT 0,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                type TEXT DEFAULT '',
                side TEXT DEFAULT '',
                price REAL DEFAULT 0,
                size REAL DEFAULT 0,
                pnl REAL DEFAULT 0,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS stats (
                key TEXT PRIMARY KEY,
                value TEXT DEFAULT '',
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                side TEXT DEFAULT '',
                price REAL DEFAULT 0,
                size REAL DEFAULT 0,
                ts TEXT DEFAULT '',
                active INTEGER DEFAULT 1,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
        """)
        self._conn.commit()

    # ── Metrics ──

    def insert_metric(self, data: dict):
        self._conn.execute("""
            INSERT INTO metrics (ts, balance, equity, position, mid_price, bid, ask,
                spread_pct, gamma, daily_pnl, total_trades, active_orders,
                estimated_fees, volume, funding_rate, volatility)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            data.get("ts", ""),
            data.get("balance", 0),
            data.get("equity", 0),
            data.get("position", 0),
            data.get("mid_price", 0),
            data.get("bid", 0),
            data.get("ask", 0),
            data.get("spread_pct", 0),
            data.get("gamma", 1.0),
            data.get("daily_pnl", 0),
            data.get("total_trades", 0),
            data.get("active_orders", 0),
            data.get("estimated_fees", 0),
            data.get("volume", 0),
            data.get("funding_rate", 0),
            data.get("volatility", 0),
        ))
        self._conn.commit()

        # Keep only last 20000 rows
        self._conn.execute("DELETE FROM metrics WHERE id NOT IN (SELECT id FROM metrics ORDER BY id DESC LIMIT 20000)")

    def get_metrics(self, limit: int = 500) -> list[dict]:
        rows = self._conn.execute(
            "SELECT ts, balance, equity, position, mid_price, bid, ask, spread_pct, gamma, daily_pnl, total_trades, active_orders, estimated_fees, funding_rate, volatility FROM metrics ORDER BY id DESC LIMIT ?",
            (limit,)
        ).fetchall()
        rows.reverse()
        return [{
            "timestamp": r[0], "balance": r[1], "equity": r[2], "position": r[3],
            "mid_price": r[4], "bid": r[5], "ask": r[6], "spread_pct": r[7],
            "gamma": r[8], "daily_pnl": r[9], "total_trades": r[10],
            "active_orders": r[11], "estimated_fees": r[12], "funding_rate": r[13],
            "volatility": r[14],
        } for r in rows]

    def get_latest_metric(self) -> dict | None:
        row = self._conn.execute(
            "SELECT ts, balance, equity, position, mid_price, bid, ask, spread_pct, gamma, daily_pnl, total_trades, active_orders, estimated_fees, funding_rate, volatility FROM metrics ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        return {
            "ts": row[0], "balance": row[1], "equity": row[2], "position": row[3],
            "mid_price": row[4], "bid": row[5], "ask": row[6], "spread_pct": row[7],
            "gamma": row[8], "daily_pnl": row[9], "total_trades": row[10],
            "active_orders": row[11], "estimated_fees": row[12], "funding_rate": row[13],
            "volatility": row[14],
        }

    # ── Trades ──

    def insert_trade(self, data: dict):
        self._conn.execute(
            "INSERT INTO trades (ts, type, side, price, size, pnl) VALUES (?,?,?,?,?,?)",
            (data.get("time", ""), data.get("type", ""), data.get("side", ""),
             data.get("price", 0), data.get("size", 0), data.get("pnl", 0))
        )
        self._conn.commit()
        self._conn.execute("DELETE FROM trades WHERE id NOT IN (SELECT id FROM trades ORDER BY id DESC LIMIT 500)")

    def get_trades(self, limit: int = 100) -> list[dict]:
        rows = self._conn.execute(
            "SELECT ts, type, side, price, size, pnl FROM trades ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        rows.reverse()
        return [{"time": r[0], "type": r[1], "side": r[2], "price": r[3], "size": r[4], "pnl": r[5]} for r in rows]

    # ── Orders ──

    def set_orders(self, orders: list[dict]):
        self._conn.execute("DELETE FROM orders")
        for o in orders:
            self._conn.execute(
                "INSERT INTO orders (side, price, size, ts, active) VALUES (?,?,?,?,1)",
                (o.get("side", ""), o.get("price", 0), o.get("size", 0), o.get("time", ""))
            )
        self._conn.commit()

    def get_orders(self) -> list[dict]:
        rows = self._conn.execute("SELECT side, price, size, ts FROM orders WHERE active=1 ORDER BY id").fetchall()
        return [{"side": r[0], "price": r[1], "size": r[2], "time": r[3]} for r in rows]

    # ── Stats ──

    def set_stat(self, key: str, value: str):
        self._conn.execute(
            "INSERT OR REPLACE INTO stats (key, value, updated_at) VALUES (?,?,CURRENT_TIMESTAMP)", (key, value)
        )
        self._conn.commit()

    def get_stat(self, key: str, default: str = "") -> str:
        row = self._conn.execute("SELECT value FROM stats WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def get_all_stats(self) -> dict:
        rows = self._conn.execute("SELECT key, value FROM stats").fetchall()
        return {r[0]: r[1] for r in rows}


# 全局单例
db = DB()
