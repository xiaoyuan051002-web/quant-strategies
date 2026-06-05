"""
实盘执行引擎 v2.0 — 永续合约做市主循环
HFTFramework 风格: RL 动态调整 γ → A-S 报价 → 下单

切换: Spot → 永续合约 Swap (BTC-USDT-SWAP)
初始资金: 10,000 USDT | 杠杆: 3x | 合约面值: 0.01 BTC/张
"""
from __future__ import annotations

import sys
import time
import signal
import math
from pathlib import Path
from datetime import datetime
from typing import Optional

import numpy as np
import ccxt
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config
from backtest.strategy_as import ASStrategy, MarketState, PortfolioState, Quote
from live.risk_manager import RiskManager, RiskLevel
from live.metrics import metrics, MetricPoint

# ── RL 模型 (可选) ──
try:
    from models.rl_env import MarketMakingEnv as RLEnv
    from models.rl_train import DDQNTrainer, HAS_TORCH
    HAS_RL = True
except Exception:
    HAS_RL = False

# 日志配置
logger.remove()
logger.add(
    Config.LOG_DIR / "live_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="30 days",
    level="INFO",
    format="{time:HH:mm:ss.SSS} | {level:<7} | {message}",
)
logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | {message}")


class LiveExecutor:
    """
    永续合约做市执行引擎 v2.0

    主循环（每 30 秒）:
        1. 获取行情（ticker + 资金费率）
        2. 获取持仓/余额
        3. RL 推理 → γ_multiplier（如有模型）
        4. A-S 策略计算报价
        5. 风控检查
        6. 撤旧挂新
        7. 记录日志
    """

    def __init__(self, use_rl: bool = True):
        # ── OKX 永续合约连接 ──
        self.exchange = ccxt.okx({
            "apiKey": Config.API_KEY,
            "secret": Config.SECRET_KEY,
            "password": Config.PASSPHRASE,
            "enableRateLimit": True,
            "options": {"defaultType": "swap"},  # ← 永续合约
        })
        if Config.TESTNET:
            self.exchange.set_sandbox_mode(True)

        self.symbol = f"{Config.TRADING_PAIR.replace('/', '-')}-SWAP"  # BTC-USDT-SWAP
        self.contract_size = Config.CONTRACT_SIZE  # 0.01 BTC/张
        self.leverage = Config.LEVERAGE  # 3x

        # ── 策略引擎 ──
        self.strategy = ASStrategy()
        self.use_rl = use_rl and HAS_RL

        # ── RL 模型 ──
        self.rl_trainer: Optional[DDQNTrainer] = None
        self.rl_state: Optional[np.ndarray] = None
        if self.use_rl:
            self._load_rl_model()

        # ── 风控 ──
        self.risk = RiskManager(
            max_position=Config.MAX_POSITION_CT,
            max_daily_loss=Config.MAX_DAILY_LOSS_USD,
        )

        # ── 运行状态 ──
        self.running = True
        self.last_quote_time = 0
        self.quote_interval = Config.MM_QUOTE_UPDATE_SEC  # 30s
        self.order_timeout = Config.MM_ORDER_TIMEOUT_SEC

        # 当前订单追踪
        self.current_bid_id: Optional[str] = None
        self.current_ask_id: Optional[str] = None
        self.current_bid_price: float = 0.0
        self.current_ask_price: float = 0.0

        # 资金费率缓存
        self.last_funding_rate: float = 0.0

        # 历史波动率缓存 (5分钟)
        self._price_history: list[float] = []

        # ── 独立策略资金跟踪 (10000U 基准) ──
        self.initial_capital = Config.INITIAL_CAPITAL
        self.strategy_cash = self.initial_capital   # 策略自有现金
        self.strategy_position = 0.0                 # 策略持仓（合约张数）
        self.avg_entry_price = 0.0                   # 平均入场价（用于计算止盈）
        self.cumulative_pnl = 0.0                    # 累计已实现盈亏
        self.estimated_fees = 0.0                    # 累计预估手续费
        self.total_volume = 0.0                      # 累计成交量 (USDT)
        self.trade_count = 0                         # 总成交笔数
        self.win_count = 0                           # 盈利笔数
        self.gross_profit = 0.0                      # 总盈利
        self.gross_loss = 0.0                        # 总亏损
        self.trade_history: list[dict] = []          # 成交记录
        self.daily_start_equity: Optional[float] = None

        # 注册信号处理
        signal.signal(signal.SIGINT, self._shutdown)
        signal.signal(signal.SIGTERM, self._shutdown)

    def _load_rl_model(self):
        """加载训练好的 RL 模型"""
        try:
            best_path = Config.MODEL_DIR / "best_model.pth"
            npz_path = Config.MODEL_DIR / "best_model.npz"

            if best_path.exists() or npz_path.exists():
                self.rl_trainer = DDQNTrainer.__new__(DDQNTrainer)
                # Minimal init for inference only
                self.rl_trainer.q_net = None
                self.rl_trainer.device = None

                if HAS_TORCH and best_path.exists():
                    import torch
                    from models.rl_train import QNetwork
                    self.rl_trainer.q_net = QNetwork(state_dim=10, action_dim=11)
                    self.rl_trainer.q_net.load_state_dict(
                        torch.load(best_path, map_location="cpu")
                    )
                    self.rl_trainer.q_net.eval()
                    self.rl_trainer.device = torch.device("cpu")
                    logger.info(f"[RL] 模型已加载: {best_path}")
                elif npz_path.exists():
                    from models.rl_train import NumpyQNetwork
                    net = NumpyQNetwork(state_dim=10, action_dim=11)
                    net.load(npz_path)
                    self.rl_trainer.q_net = net
                    logger.info(f"[RL] 模型已加载: {npz_path}")
            else:
                logger.warning("[RL] 未找到模型文件，使用纯 A-S 策略")
                self.use_rl = False
        except Exception as e:
            logger.warning(f"[RL] 模型加载失败: {e}，使用纯 A-S 策略")
            self.use_rl = False

    def _rl_infer(self, state: np.ndarray) -> float:
        """RL 推理 → γ_multiplier"""
        if not self.use_rl or self.rl_trainer is None or self.rl_trainer.q_net is None:
            return 1.0

        try:
            if HAS_TORCH and hasattr(self.rl_trainer, 'device') and self.rl_trainer.device is not None:
                import torch
                state_t = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.rl_trainer.q_net(state_t).detach().numpy().flatten()
            else:
                q_values = self.rl_trainer.q_net.forward(state)

            action = int(np.argmax(q_values))
            return RLEnv.action_to_gamma(action)
        except Exception as e:
            logger.warning(f"[RL] 推理失败: {e}")
            return 1.0

    def _shutdown(self, signum, frame):
        """安全退出"""
        logger.warning("收到退出信号，撤单并关闭...")
        self.running = False
        self._cancel_all_orders()

    # ── 行情获取 ──────────────────────────────

    def _fetch_market_state(self) -> Optional[MarketState]:
        """获取永续合约市场状态（含资金费率）"""
        try:
            ticker = self.exchange.fetch_ticker(self.symbol)
            mid_price = (ticker["bid"] + ticker["ask"]) / 2 if ticker.get("bid") and ticker.get("ask") else ticker["last"]
            spread_bps = 0.0
            if ticker.get("bid") and ticker.get("ask") and mid_price > 0:
                spread_bps = (ticker["ask"] - ticker["bid"]) / mid_price * 10000

            # 资金费率
            try:
                funding_info = self.exchange.fetch_funding_rate(self.symbol)
                funding_rate = funding_info.get("fundingRate", 0.0) or 0.0
                self.last_funding_rate = funding_rate
            except Exception:
                funding_rate = self.last_funding_rate

            # 滚动波动率
            self._price_history.append(mid_price)
            if len(self._price_history) > 10:
                self._price_history.pop(0)

            volatility = 0.60
            if len(self._price_history) >= 5:
                returns = [
                    (self._price_history[i] - self._price_history[i-1]) / self._price_history[i-1]
                    for i in range(1, len(self._price_history))
                ]
                if returns:
                    vol_5m = np.std(returns) if returns else 0.001
                    volatility = vol_5m * np.sqrt(365 * 24 * 60)
                    volatility = max(volatility, 0.10)

            # 订单簿不平衡度（简易版）
            obi = 0.0
            try:
                ob = self.exchange.fetch_order_book(self.symbol, limit=5)
                if ob.get("bids") and ob.get("asks"):
                    bid_vol = sum(b[1] for b in ob["bids"][:5])
                    ask_vol = sum(a[1] for a in ob["asks"][:5])
                    total_vol = bid_vol + ask_vol
                    if total_vol > 0:
                        obi = (bid_vol - ask_vol) / total_vol
            except Exception:
                pass

            return MarketState(
                mid_price=mid_price,
                volatility=volatility,
                spread_bps=spread_bps,
                funding_rate=funding_rate,
                orderbook_imbalance=obi,
                timestamp=datetime.now().isoformat(),
            )
        except Exception as e:
            logger.error(f"行情获取失败: {e}")
            self.risk.on_api_failure()
            return None

    def _fetch_portfolio_state(self) -> PortfolioState:
        """获取持仓状态（合约账户）"""
        try:
            balance = self.exchange.fetch_balance({"type": "swap"})
            cash = balance.get("free", {}).get("USDT", 0.0)

            # 查询当前持仓
            position = 0.0
            try:
                positions = self.exchange.fetch_positions([self.symbol])
                for pos in positions:
                    if pos.get("symbol") == self.symbol:
                        contracts = float(pos.get("contracts", 0) or 0)
                        side = pos.get("side", "long")
                        position = contracts if side == "long" else -contracts
                        break
            except Exception:
                pass

            return PortfolioState(
                cash=cash,
                position=position,
                initial_cash=self.initial_capital,
            )
        except Exception as e:
            logger.error(f"余额查询失败: {e}")
            return PortfolioState(cash=0, position=self.risk.current_position)

    # ── 成交检测 ──────────────────────────────

    def _check_fills(self, market: MarketState):
        """检测成交并分类：ENTRY / EXIT / TP_EXIT"""
        ct = self.contract_size
        mid = market.mid_price
        pos_before = self.strategy_position

        # 检查买方挂单
        if self.current_bid_id:
            try:
                order = self.exchange.fetch_order(self.current_bid_id, self.symbol)
                if order.get("status") == "closed" and order.get("filled", 0) > 0:
                    fill_price = float(order.get("average", order.get("price", 0)) or 0)
                    fill_size = float(order.get("filled", 1))
                    cost = fill_price * ct * fill_size

                    # ── 判断类型 ──
                    if pos_before < 0:
                        # 有空仓 → BUY 是回补 = 平空
                        pnl = (self.avg_entry_price - fill_price) * ct * fill_size if self.avg_entry_price > 0 else 0
                        ttype = "TP EXIT" if pnl > 0 else "EXIT"
                    else:
                        # 无仓或多仓 → BUY 是入场/加仓
                        pnl = 0.0
                        ttype = "ENTRY LONG"

                    self.strategy_cash -= cost
                    self.strategy_position += fill_size
                    fee = cost * self.strategy.maker_fee
                    self.estimated_fees += fee
                    self.total_volume += cost
                    if pos_before <= 0:
                        self.avg_entry_price = fill_price
                    self.trade_count += 1

                    if pnl > 0:
                        self.win_count += 1
                        self.gross_profit += pnl
                    elif pnl < 0:
                        self.gross_loss += abs(pnl)
                    self.cumulative_pnl += pnl

                    trade = {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "type": ttype,
                        "side": "BUY",
                        "price": round(fill_price, 1),
                        "size": int(fill_size),
                        "pnl": round(pnl, 2),
                        "equity_after": round(self._strategy_equity(mid), 2),
                    }
                    self.trade_history.append(trade)
                    tag = "[TP]" if ttype == "TP EXIT" else ""
                    logger.info(f"[FILL] {tag} {ttype} BUY {int(fill_size)}ct @ ${fill_price:,.1f} | PnL: ${pnl:+,.2f}")
                    self.current_bid_id = None
            except Exception:
                pass

        # 检查卖方挂单
        if self.current_ask_id:
            try:
                order = self.exchange.fetch_order(self.current_ask_id, self.symbol)
                if order.get("status") == "closed" and order.get("filled", 0) > 0:
                    fill_price = float(order.get("average", order.get("price", 0)) or 0)
                    fill_size = float(order.get("filled", 1))
                    revenue = fill_price * ct * fill_size

                    # ── 判断类型 ──
                    if pos_before > 0:
                        # 有多仓 → SELL 是平多
                        pnl = (fill_price - self.avg_entry_price) * ct * fill_size if self.avg_entry_price > 0 else 0
                        ttype = "TP EXIT" if pnl > 0 else "EXIT"
                    else:
                        # 无仓或空仓 → SELL 是入场做空
                        pnl = 0.0
                        ttype = "ENTRY SHORT"

                    self.strategy_cash += revenue
                    self.strategy_position -= fill_size
                    fee = revenue * self.strategy.maker_fee
                    self.estimated_fees += fee
                    self.total_volume += revenue
                    if pos_before >= 0:
                        self.avg_entry_price = fill_price
                    self.trade_count += 1

                    if pnl > 0:
                        self.win_count += 1
                        self.gross_profit += pnl
                    elif pnl < 0:
                        self.gross_loss += abs(pnl)
                    self.cumulative_pnl += pnl

                    trade = {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "type": ttype,
                        "side": "SELL",
                        "price": round(fill_price, 1),
                        "size": int(fill_size),
                        "pnl": round(pnl, 2),
                        "equity_after": round(self._strategy_equity(mid), 2),
                    }
                    self.trade_history.append(trade)
                    tag = "[TP]" if ttype == "TP EXIT" else ""
                    logger.info(f"[FILL] {tag} {ttype} SELL {int(fill_size)}ct @ ${fill_price:,.1f} | PnL: ${pnl:+,.2f}")
                    self.current_ask_id = None
            except Exception:
                pass

        # 限制历史长度
        if len(self.trade_history) > 200:
            self.trade_history = self.trade_history[-100:]

    def _strategy_equity(self, mid_price: float) -> float:
        """计算策略独立权益 (10000U 基准)"""
        return self.strategy_cash + self.strategy_position * self.contract_size * mid_price

    # ── 订单管理 ──────────────────────────────

    def _cancel_all_orders(self):
        """取消所有挂单"""
        try:
            open_orders = self.exchange.fetch_open_orders(self.symbol)
            for order in open_orders:
                self.exchange.cancel_order(order["id"], self.symbol)
                logger.info(f"撤单: {order['id']} ({order['side']})")
                self.risk.on_cancel()
        except Exception as e:
            logger.error(f"撤单失败: {e}")

        self.current_bid_id = None
        self.current_ask_id = None

    def _place_swap_order(self, side: str, price: float, contracts: int) -> Optional[str]:
        """挂永续合约限价单"""
        try:
            # OKX swap 订单参数（多币种保证金模式需要 posSide）
            pos_side = "long" if side == "buy" else "short"
            params = {
                "tdMode": "cross",   # 全仓模式
                "lever": str(self.leverage),
                "posSide": pos_side, # 多币种保证金必须指定
            }

            order = self.exchange.create_limit_order(
                self.symbol, side, float(contracts), price, params
            )
            logger.info(
                f"挂单: {side.upper()} {contracts}张 @ ${price:,.1f} "
                f"[ID:{order.get('id', '?')[:8]}]"
            )
            self.risk.on_place()
            return order.get("id", "")
        except Exception as e:
            logger.error(f"挂单失败 ({side} ${price}): {e}")
            self.risk.on_api_failure()
            return None

    def _update_orders(self, bid: float, ask: float, bid_ct: int, ask_ct: int):
        """更新挂单：价格变化 > 0.05% 则撤旧挂新"""
        cancel_threshold = 0.0005  # 合约阈值略宽

        # 买方挂单
        bid_changed = (
            self.current_bid_id is None
            or (self.current_bid_price > 0
                and abs(bid - self.current_bid_price) / self.current_bid_price > cancel_threshold)
        )
        if bid_changed:
            if self.current_bid_id:
                try:
                    self.exchange.cancel_order(self.current_bid_id, self.symbol)
                    self.risk.on_cancel()
                except Exception:
                    pass
            self.current_bid_id = self._place_swap_order("buy", bid, bid_ct)
            self.current_bid_price = bid

        # 卖方挂单
        ask_changed = (
            self.current_ask_id is None
            or (self.current_ask_price > 0
                and abs(ask - self.current_ask_price) / self.current_ask_price > cancel_threshold)
        )
        if ask_changed:
            if self.current_ask_id:
                try:
                    self.exchange.cancel_order(self.current_ask_id, self.symbol)
                    self.risk.on_cancel()
                except Exception:
                    pass
            self.current_ask_id = self._place_swap_order("sell", ask, ask_ct)
            self.current_ask_price = ask

    # ── 主循环 ────────────────────────────────

    def run(self):
        """启动永续合约做市主循环"""
        logger.info("=" * 55)
        logger.info(f"  OKX_bot 永续合约做市引擎 v2.0")
        logger.info(f"  交易对:   {self.symbol}")
        logger.info(f"  模式:     {'模拟盘' if Config.TESTNET else '⚠️ 实盘'}")
        logger.info(f"  初始资金: ${self.initial_capital:,.0f}")
        logger.info(f"  杠杆:     {self.leverage}x")
        logger.info(f"  合约面值: {self.contract_size} BTC/张")
        logger.info(f"  最大持仓: {Config.MAX_POSITION_CT} 张")
        logger.info(f"  策略:     {'A-S + RL(HFTFramework)' if self.use_rl else 'A-S (规则)'}")
        logger.info(f"  更新间隔: {self.quote_interval}s")
        logger.info("=" * 55)

        # 设置杠杆
        try:
            self.exchange.set_leverage(self.leverage, self.symbol, {"tdMode": "cross"})
            logger.info(f"[OK] 杠杆已设为 {self.leverage}x 全仓")
        except Exception as e:
            logger.warning(f"[WARN] 设置杠杆失败: {e}")

        # 初始清理
        self._cancel_all_orders()

        loop_count = 0

        while self.running:
            loop_count += 1
            t_start = time.time()

            # ── 每日重置 ────────────────────────
            try:
                balance = self.exchange.fetch_balance({"type": "swap"})
                equity = balance.get("total", {}).get("USDT", 0)
                self.risk.daily_reset(equity)
            except Exception:
                pass

            # ── 1. 获取行情 ──────────────────────
            market = self._fetch_market_state()
            if market is None:
                time.sleep(5)
                continue
            self.risk.on_api_success()

            # ── 2. 获取持仓 + 检测成交 ────────────
            portfolio = self._fetch_portfolio_state()
            self._check_fills(market)

            # ── 3. RL 推理 → γ_multiplier ────────
            gamma_mult = 1.0
            if self.use_rl:
                # 构建 RL 状态向量（简化版）
                inv_ratio = portfolio.position / Config.MAX_POSITION_CT if Config.MAX_POSITION_CT > 0 else 0
                vol_pct = 0.5
                rl_state = np.array([
                    np.clip(inv_ratio, -1, 1),
                    np.clip(portfolio.cash / self.initial_capital, 0, 2),
                    0.0, 0.0,  # price_chg placeholder
                    np.clip(market.volatility, 0, 5),
                    vol_pct,
                    np.clip(market.spread_bps, 0, 100),
                    np.clip(market.orderbook_imbalance, -1, 1),
                    0.0,  # momentum placeholder
                    1.0,  # time_ratio
                ], dtype=np.float32)
                gamma_mult = self._rl_infer(rl_state)

            # ── 4. A-S 策略报价 ──────────────────
            quote = self.strategy.compute_quotes(
                market, portfolio,
                gamma_multiplier=gamma_mult,
            )

            # ── 5. 风控检查 ──────────────────────
            bid_ct = int(quote.bid_size)
            ask_ct = int(quote.ask_size)

            report_bid = self.risk.pre_trade_check(
                "buy", quote.bid, bid_ct,
                market.mid_price, portfolio.cash
            )
            report_ask = self.risk.pre_trade_check(
                "sell", quote.ask, ask_ct,
                market.mid_price, portfolio.cash
            )

            if not report_bid.allowed:
                logger.warning(f"买方挂单被风控拦截: {report_bid.blocked_reasons}")
            if not report_ask.allowed:
                logger.warning(f"卖方挂单被风控拦截: {report_ask.blocked_reasons}")

            # ── 6. 下单 ──────────────────────────
            if report_bid.allowed and report_ask.allowed:
                self._update_orders(quote.bid, quote.ask, bid_ct, ask_ct)

            # ── 7. 记录指标到 Dashboard ──────────
            # 同时更新健康文件 (watchdog 每分钟检查)
            try:
                from pathlib import Path as _P
                hf = _P("logs") / "health.txt"
                hf.parent.mkdir(parents=True, exist_ok=True)
                hf.write_text(f"{datetime.now().isoformat()}|running|loop={loop_count}")
            except Exception:
                pass

            spread_pct = (quote.ask - quote.bid) / market.mid_price * 100 if market.mid_price > 0 else 0
            pos_value = self.strategy_position * self.contract_size * market.mid_price
            strategy_eq = self._strategy_equity(market.mid_price)

            # 利润因子
            profit_factor = self.gross_profit / self.gross_loss if self.gross_loss > 0 else (999.0 if self.gross_profit > 0 else 0.0)
            win_rate = self.win_count / self.trade_count * 100 if self.trade_count > 0 else 0.0

            metrics.record(MetricPoint(
                timestamp=datetime.now().strftime("%H:%M:%S"),
                equity=strategy_eq,
                cash=self.strategy_cash,
                position=self.strategy_position,
                position_value=pos_value,
                mid_price=market.mid_price,
                bid=quote.bid,
                ask=quote.ask,
                spread_pct=round(spread_pct, 4),
                gamma_multiplier=round(gamma_mult, 2),
                daily_pnl=round(self.cumulative_pnl, 2),
                total_trades=self.trade_count,
                active_orders=2 if self.current_bid_id and self.current_ask_id else 0,
                funding_rate=round(market.funding_rate * 100, 4),
                volatility=round(market.volatility * 100, 1),
                actual_balance=round(portfolio.cash, 2),
                estimated_fees=round(self.estimated_fees, 2),
                volume=round(self.total_volume, 2),
            ))

            # 活跃挂单列表（供 UI 展示）
            open_orders_list = []
            if self.current_bid_id:
                open_orders_list.append({
                    "side": "BUY", "price": round(quote.bid, 1),
                    "size": bid_ct, "time": datetime.now().strftime("%H:%M:%S"),
                })
            if self.current_ask_id:
                open_orders_list.append({
                    "side": "SELL", "price": round(quote.ask, 1),
                    "size": ask_ct, "time": datetime.now().strftime("%H:%M:%S"),
                })
            metrics.set_open_orders(open_orders_list)

            # 存储交易记录到 metrics
            metrics.set_trades(self.trade_history[-20:])
            metrics.set_stats({
                "profit_factor": round(profit_factor, 2),
                "win_rate": round(win_rate, 1),
                "gross_profit": round(self.gross_profit, 2),
                "gross_loss": round(self.gross_loss, 2),
                "trade_count": self.trade_count,
                "cumulative_pnl": round(self.cumulative_pnl, 2),
            })

            # 状态日志（每 10 轮）
            if loop_count % 10 == 0:
                logger.info(
                    f"#{loop_count} | "
                    f"Mid:${market.mid_price:,.0f} | "
                    f"Bid/Ask:${quote.bid:,.0f}/${quote.ask:,.0f} | "
                    f"Spread:{spread_pct:.3f}% | "
                    f"γ×{gamma_mult:.2f} | "
                    f"Pos:{portfolio.position:.0f}张 | "
                    f"FR:{market.funding_rate*100:.4f}% | "
                    f"{self.risk.status()}"
                )

            # ── 8. 等待下一轮 ────────────────────
            elapsed = time.time() - t_start
            sleep_time = max(1, self.quote_interval - elapsed)
            time.sleep(sleep_time)

        # 退出清理
        self._cancel_all_orders()
        logger.info("实盘引擎已停止")


if __name__ == "__main__":
    executor = LiveExecutor(use_rl=True)
    executor.run()
