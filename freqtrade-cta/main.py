"""
CTA 趋势跟踪交易机器人 — 主程序入口

用法:
    python main.py --mode backtest    # 回测模式
    python main.py --mode live        # 实盘模拟 (testnet)
    python main.py --mode dryrun      # 纸交易 (dry run)
    python main.py --mode optimize    # 参数优化

依赖:
    pip install -r requirements.txt
"""

import argparse
import sys
import os
from datetime import datetime
from pathlib import Path

import yaml
import pandas as pd
import numpy as np
from loguru import logger

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from strategy.cta_strategy import MultiTF_CTA_Strategy, StrategyConfig
from core.risk_manager import RiskManager


def load_config(config_path: str = "config.yaml") -> dict:
    """加载配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def setup_logging(config: dict):
    """配置日志"""
    log_cfg = config.get("logging", {})
    logger.remove()
    logger.add(
        sys.stderr,
        level=log_cfg.get("level", "INFO"),
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
    )
    log_file = log_cfg.get("file", "user_data/logs/bot.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logger.add(
        log_file,
        level="DEBUG",
        rotation=log_cfg.get("max_size", "10 MB"),
        retention=log_cfg.get("retention", "7 days"),
    )


def fetch_ohlcv(symbol: str, timeframe: str, since: str, limit: int = 1000,
                exchange_name: str = "binance") -> pd.DataFrame:
    """从交易所获取 OHLCV 数据"""
    import ccxt
    from dotenv import load_dotenv
    load_dotenv()

    proxy = os.getenv("HTTP_PROXY", "") or os.getenv("HTTPS_PROXY", "")

    exchange_class = getattr(ccxt, exchange_name)
    params = {"enableRateLimit": True}
    if proxy:
        params["proxies"] = {"http": proxy, "https": proxy}
    exchange = exchange_class(params)

    since_ts = exchange.parse8601(since + "T00:00:00Z")
    all_candles = []

    while True:
        candles = exchange.fetch_ohlcv(symbol, timeframe, since=since_ts, limit=limit)
        if not candles:
            break
        all_candles.extend(candles)
        since_ts = candles[-1][0] + 1
        if len(candles) < limit:
            break
        logger.info(f"  获取数据... {datetime.fromtimestamp(since_ts / 1000)}")

    df = pd.DataFrame(all_candles, columns=[
        "timestamp", "open", "high", "low", "close", "volume"
    ])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    df.sort_index(inplace=True)
    return df


def run_backtest(config: dict):
    """回测模式"""
    bt_cfg = config.get("backtest", {})
    strat_cfg = config.get("strategy", {})
    trading_cfg = config.get("trading", {})

    logger.info("=" * 60)
    logger.info("CTA 趋势跟踪策略 — 历史回测")
    logger.info(f"策略: {strat_cfg['name']}")
    logger.info(f"交易对: {trading_cfg['symbol']}  |  周期: {trading_cfg['timeframe']}")
    logger.info(f"回测区间: {bt_cfg['start_date']} → {bt_cfg['end_date']}")
    logger.info("=" * 60)

    # 获取数据
    logger.info("正在获取历史数据...")
    data_path = Path(f"user_data/data/{trading_cfg['symbol'].replace('/', '_')}_{trading_cfg['timeframe']}.parquet")

    if data_path.exists():
        df = pd.read_parquet(data_path)
        logger.info(f"从缓存加载数据: {len(df)} K线")
    else:
        try:
            df = fetch_ohlcv(
                trading_cfg["symbol"],
                trading_cfg["timeframe"],
                bt_cfg["start_date"],
                exchange_name=config["exchange"]["name"],
            )
            os.makedirs(data_path.parent, exist_ok=True)
            df.to_parquet(data_path)
            logger.info(f"数据已缓存: {len(df)} K线")
        except Exception as e:
            logger.warning(f"交易所连接失败: {e}")
            logger.info("自动生成模拟数据用于回测验证...")
            from core.data_generator import generate_btc_data, save_sample_data
            tf_days = {"1h": 1460, "4h": 1460, "1d": 1460, "1w": 1825}
            days = tf_days.get(trading_cfg["timeframe"], 1460)
            df = generate_btc_data(days=days, timeframe=trading_cfg["timeframe"])
            save_sample_data(df, str(data_path))
            logger.info(f"模拟数据已生成: {len(df)} K线")

    # 过滤日期范围
    mask = (df.index >= bt_cfg["start_date"]) & (df.index <= bt_cfg["end_date"])
    df = df[mask].copy()
    logger.info(f"回测数据量: {len(df)} K线, 区间: {df.index[0]} → {df.index[-1]}")

    # 创建策略
    strategy_config = StrategyConfig(
        donchian_fast_period=strat_cfg["trend_signals"]["donchian_fast"]["period"],
        donchian_fast_weight=strat_cfg["trend_signals"]["donchian_fast"]["weight"],
        ema_fast_period=strat_cfg["trend_signals"]["ema_crossover"]["fast_period"],
        ema_slow_period=strat_cfg["trend_signals"]["ema_crossover"]["slow_period"],
        ema_weight=strat_cfg["trend_signals"]["ema_crossover"]["weight"],
        donchian_slow_period=strat_cfg["trend_signals"]["donchian_slow"]["period"],
        donchian_slow_weight=strat_cfg["trend_signals"]["donchian_slow"]["weight"],
        adx_period=strat_cfg["regime_filter"]["adx_period"],
        adx_trend_threshold=strat_cfg["regime_filter"]["adx_trend_threshold"],
        adx_weak_threshold=strat_cfg["regime_filter"]["adx_weak_threshold"],
        adx_exit_threshold=strat_cfg["exit"]["adx_exit_threshold"],
        atr_period=strat_cfg["volatility"]["atr_period"],
        risk_per_trade=strat_cfg["volatility"]["risk_per_trade"],
        atr_stop_mult=strat_cfg["volatility"]["atr_stop_mult"],
        chandelier_mult=strat_cfg["exit"]["chandelier_atr_mult"],
        max_leverage=trading_cfg.get("max_leverage", 10.0),
        allow_short=trading_cfg.get("allow_short", True),
    )

    strategy = MultiTF_CTA_Strategy(strategy_config)

    # 运行回测
    logger.info("正在运行回测...")
    equity_df, stats = strategy.run_backtest(df, capital=bt_cfg["initial_capital"])

    # 输出结果
    print("\n" + "=" * 60)
    print("                     回测结果")
    print("=" * 60)
    print(f"  初始资金:        ${stats.get('initial_capital', 0):,.2f}")
    print(f"  最终权益:        ${stats.get('final_equity', 0):,.2f}")
    print(f"  总收益率:        {stats.get('total_return_pct', 0):+.2f}%")
    print(f"  年化收益率:      {stats.get('ann_return_pct', 0):.2f}%")
    print(f"  年化波动率:      {stats.get('ann_volatility_pct', 0):.2f}%")
    print(f"  夏普比率:        {stats.get('sharpe_ratio', 0):.2f}")
    print(f"  最大回撤:        {stats.get('max_drawdown_pct', 0):.2f}%")
    print(f"  Calmar 比率:     {stats.get('calmar_ratio', 0):.2f}")
    print(f"  总交易次数:      {stats.get('total_trades', 0)}")
    print(f"  胜率:            {stats.get('win_rate', 0):.1f}%")
    print(f"  平均盈利:        ${stats.get('avg_win', 0):,.2f}")
    print(f"  平均亏损:        ${stats.get('avg_loss', 0):,.2f}")
    print(f"  盈亏比:          {stats.get('profit_factor', 0):.2f}")
    print("=" * 60)

    # 保存结果
    save_equity_plot(equity_df, stats)
    save_backtest_report(equity_df, stats)
    logger.info("回测完成!")

    return equity_df, stats


def save_equity_plot(equity_df: pd.DataFrame, stats: dict):
    """保存权益曲线图"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # 尝试使用中文字体
        for font in ["SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei", "Noto Sans CJK SC"]:
            try:
                matplotlib.font_manager.findfont(font, fallback_to_default=False)
                plt.rcParams["font.sans-serif"] = [font]
                plt.rcParams["axes.unicode_minus"] = False
                break
            except Exception:
                continue

        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

        # 权益曲线
        ax = axes[0]
        ax.plot(equity_df["timestamp"], equity_df["equity"], color="#2962FF", linewidth=0.8)
        ax.fill_between(equity_df["timestamp"], equity_df["equity"].min(),
                        equity_df["equity"], alpha=0.1, color="#2962FF")
        ax.set_ylabel("Equity (USDT)")
        ax.set_title(f"CTA Trend Following — BTC/USDT\n"
                     f"Return: {stats.get('total_return_pct', 0):.1f}% | "
                     f"Sharpe: {stats.get('sharpe_ratio', 0):.2f} | "
                     f"MaxDD: {stats.get('max_drawdown_pct', 0):.1f}% | "
                     f"Trades: {stats.get('total_trades', 0)}")
        ax.grid(True, alpha=0.3)

        # Drawdown
        ax = axes[1]
        peak = equity_df["equity"].cummax()
        drawdown = (equity_df["equity"] - peak) / peak * 100
        ax.fill_between(equity_df["timestamp"], drawdown, 0, color="#FF5252", alpha=0.3)
        ax.set_ylabel("Drawdown (%)")
        ax.grid(True, alpha=0.3)

        # Position
        ax = axes[2]
        ax.fill_between(equity_df["timestamp"], equity_df["position"], 0,
                        color=["#FF5252" if x < 0 else "#4CAF50" for x in equity_df["position"]],
                        alpha=0.5)
        ax.set_ylabel("Position")
        ax.set_xlabel("Date")
        ax.set_ylim(-1.5, 1.5)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = "user_data/backtest_results/equity_curve.png"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"权益曲线已保存: {path}")
        plt.close()
    except Exception as e:
        logger.warning(f"图表生成失败: {e}")


def save_backtest_report(equity_df: pd.DataFrame, stats: dict):
    """保存回测报告 CSV"""
    path = "user_data/backtest_results/report.csv"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    equity_df.to_csv(path, index=False)
    logger.info(f"详细数据已保存: {path}")


def run_live(config: dict):
    """实盘/模拟交易"""
    import time
    import ccxt

    trading_cfg = config["trading"]
    strat_cfg = config["strategy"]
    exch_cfg = config["exchange"]

    from dotenv import load_dotenv
    load_dotenv()

    api_key = os.getenv("API_KEY", "")
    api_secret = os.getenv("API_SECRET", "")
    proxy = os.getenv("HTTP_PROXY", "") or os.getenv("HTTPS_PROXY", "")

    exchange_class = getattr(ccxt, exch_cfg["name"])

    if exch_cfg["name"] == "binance":
        if exch_cfg.get("testnet", True):
            exchange_params = {
                "apiKey": api_key,
                "secret": api_secret,
                "enableRateLimit": True,
                "urls": {"api": "https://testnet.binance.vision/api"},
                "options": {"defaultType": "spot"},
            }
            if proxy:
                exchange_params["proxies"] = {"http": proxy, "https": proxy}
                exchange_params["urls"]["api"] = "https://api.binance.com/api"
            exchange = exchange_class(exchange_params)
        else:
            exchange = exchange_class({
                "apiKey": api_key, "secret": api_secret,
                "enableRateLimit": True,
                "options": {"defaultType": "spot"},
            })
    else:
        exchange = exchange_class({
            "apiKey": api_key, "secret": api_secret,
            "enableRateLimit": True,
        })

    strategy_config = StrategyConfig(
        donchian_fast_period=strat_cfg["trend_signals"]["donchian_fast"]["period"],
        donchian_fast_weight=strat_cfg["trend_signals"]["donchian_fast"]["weight"],
        ema_fast_period=strat_cfg["trend_signals"]["ema_crossover"]["fast_period"],
        ema_slow_period=strat_cfg["trend_signals"]["ema_crossover"]["slow_period"],
        ema_weight=strat_cfg["trend_signals"]["ema_crossover"]["weight"],
        donchian_slow_period=strat_cfg["trend_signals"]["donchian_slow"]["period"],
        donchian_slow_weight=strat_cfg["trend_signals"]["donchian_slow"]["weight"],
        adx_period=strat_cfg["regime_filter"]["adx_period"],
        adx_trend_threshold=strat_cfg["regime_filter"]["adx_trend_threshold"],
        adx_weak_threshold=strat_cfg["regime_filter"]["adx_weak_threshold"],
        adx_exit_threshold=strat_cfg["exit"]["adx_exit_threshold"],
        atr_period=strat_cfg["volatility"]["atr_period"],
        risk_per_trade=strat_cfg["volatility"]["risk_per_trade"],
        atr_stop_mult=strat_cfg["volatility"]["atr_stop_mult"],
        chandelier_mult=strat_cfg["exit"]["chandelier_atr_mult"],
        max_leverage=trading_cfg.get("max_leverage", 10.0),
        allow_short=trading_cfg.get("allow_short", True),
    )

    strategy = MultiTF_CTA_Strategy(strategy_config)
    symbol = trading_cfg["symbol"]
    timeframe = trading_cfg["timeframe"]

    logger.info(f"CTA Bot 启动 — {symbol} {timeframe} — {'TESTNET' if exch_cfg['testnet'] else 'LIVE'}")
    logger.info(f"杠杆: {trading_cfg.get('max_leverage', 10)}x | 做空: {'ON' if trading_cfg.get('allow_short', True) else 'OFF'}")
    if proxy:
        logger.info(f"使用代理: {proxy}")

    # 测试连接
    try:
        exchange.load_markets()
        logger.info(f"交易所连接成功 — {exchange.name}")
        ticker = exchange.fetch_ticker(symbol)
        logger.info(f"当前 {symbol} 价格: ${ticker['last']:,.2f}")
    except Exception as e:
        logger.error(f"交易所连接失败: {e}")
        logger.info("提示: 国内用户需配置代理，请设置环境变量 HTTP_PROXY 和 HTTPS_PROXY")
        logger.info("  export HTTP_PROXY=http://127.0.0.1:7890")
        logger.info("  export HTTPS_PROXY=http://127.0.0.1:7890")
        return

    logger.info("开始监控市场信号...")

    while True:
        try:
            candles = exchange.fetch_ohlcv(symbol, timeframe, limit=200)
            df = pd.DataFrame(candles, columns=[
                "timestamp", "open", "high", "low", "close", "volume"
            ])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            df.set_index("timestamp", inplace=True)

            signals = strategy.compute_signals(df)
            last = signals.iloc[-1]
            price = last["close"]

            signal_str = "LONG" if last["signal"] == 1 else "SHORT" if last["signal"] == -1 else "FLAT"
            logger.info(
                f"{df.index[-1]} | Price: {price:.2f} | "
                f"Signal: {signal_str:5s} | "
                f"Ensemble: {last['ensemble_raw']:+.3f} | "
                f"ADX: {last['adx_value']:.1f} | "
                f"Regime: {last['regime']} | "
                f"ATR: ${last['atr_value']:.2f}"
            )

            time.sleep(60)
        except KeyboardInterrupt:
            logger.info("用户中断，bot 停止")
            break
        except Exception as e:
            logger.error(f"错误: {e}")
            time.sleep(60)


def run_optimize(config: dict):
    """参数优化 (网格搜索)"""
    import itertools

    strat_cfg = config["strategy"]
    trading_cfg = config["trading"]
    bt_cfg = config["backtest"]

    logger.info("=" * 60)
    logger.info("CTA 策略参数优化 — 网格搜索")
    logger.info("=" * 60)

    # 加载数据
    data_path = Path(f"user_data/data/{trading_cfg['symbol'].replace('/', '_')}_{trading_cfg['timeframe']}.parquet")
    if data_path.exists():
        df = pd.read_parquet(data_path)
    else:
        df = fetch_ohlcv(trading_cfg["symbol"], trading_cfg["timeframe"],
                         bt_cfg["start_date"], exchange_name=config["exchange"]["name"])
    mask = (df.index >= bt_cfg["start_date"]) & (df.index <= bt_cfg["end_date"])
    df = df[mask].copy()

    # 搜索空间
    param_grid = {
        "donchian_fast_period": [10, 20, 30],
        "donchian_slow_period": [40, 50, 60, 100],
        "ema_fast_period": [10, 20],
        "ema_slow_period": [50, 80],
        "adx_trend_threshold": [20, 25, 30],
        "atr_stop_mult": [1.5, 2.0, 3.0],
        "chandelier_mult": [2.0, 3.0, 4.0],
    }

    keys = list(param_grid.keys())
    values = list(param_grid.values())
    best_sharpe = -float("inf")
    best_params = None
    best_stats = None

    total = 1
    for v in values:
        total *= len(v)
    logger.info(f"待测试组合数: {total}")

    count = 0
    for combo in itertools.product(*values):
        count += 1
        params = dict(zip(keys, combo))
        cfg = StrategyConfig(
            **params,
            ema_weight=strat_cfg["trend_signals"]["ema_crossover"]["weight"],
            donchian_fast_weight=strat_cfg["trend_signals"]["donchian_fast"]["weight"],
            donchian_slow_weight=strat_cfg["trend_signals"]["donchian_slow"]["weight"],
            risk_per_trade=strat_cfg["volatility"]["risk_per_trade"],
        )
        s = MultiTF_CTA_Strategy(cfg)
        _, stats = s.run_backtest(df, capital=bt_cfg["initial_capital"])

        sharpe = stats.get("sharpe_ratio", -999)
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_params = params
            best_stats = stats
            logger.info(f"[{count}/{total}] 新最佳! Sharpe: {sharpe:.3f} | Params: {params}")

    print("\n" + "=" * 60)
    print("                 参数优化结果")
    print("=" * 60)
    print(f"最佳参数: {best_params}")
    print(f"夏普比率: {best_stats.get('sharpe_ratio', 0):.3f}")
    print(f"总收益率: {best_stats.get('total_return_pct', 0):.1f}%")
    print(f"最大回撤: {best_stats.get('max_drawdown_pct', 0):.1f}%")
    print(f"胜率:     {best_stats.get('win_rate', 0):.1f}%")
    print(f"交易次数: {best_stats.get('total_trades', 0)}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="CTA 趋势跟踪交易机器人")
    parser.add_argument("--mode", "-m", choices=["backtest", "live", "dryrun", "optimize"],
                        default="backtest", help="运行模式")
    parser.add_argument("--config", "-c", default="config.yaml", help="配置文件路径")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config)

    logger.info(f"CTA Bot v1.0 | 模式: {args.mode}")

    if args.mode == "backtest":
        run_backtest(config)
    elif args.mode == "live":
        run_live(config)
    elif args.mode == "dryrun":
        logger.info("Dry run 模式 — 仅监控信号，不实际下单")
        run_live(config)
    elif args.mode == "optimize":
        run_optimize(config)


if __name__ == "__main__":
    main()
