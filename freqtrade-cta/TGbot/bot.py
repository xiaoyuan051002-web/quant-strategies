"""
TGbot — Telegram 控制器 for CTA Trading Bot
只响应 @Nanshan_1002 的指令
"""

import asyncio
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
import pandas as pd
import numpy as np
from telegram import Update, BotCommand
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters

# ── Path setup ──────────────────────────────────────────────
load_dotenv()
BOT_TOKEN = os.getenv("BOT_TOKEN", "")
ALLOWED_USER = os.getenv("ALLOWED_USER", "@Nanshan_1002").lstrip("@")
FREQBOT_PATH = os.getenv("FREQBOT_PATH", str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, FREQBOT_PATH)

from strategy.cta_strategy import MultiTF_CTA_Strategy, StrategyConfig
from strategy.cta_enhanced import EnhancedCTA, EnhancedConfig

logger.add("TGbot/logs/bot.log", rotation="10 MB", retention="7 days")

# ── Auth guard ───────────────────────────────────────────────
def is_allowed(update: Update) -> bool:
    user = update.effective_user
    if user is None:
        return False
    username = user.username or ""
    return username.lower() == ALLOWED_USER.lower()

def guard(func):
    """Decorator: only respond to ALLOWED_USER"""
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not is_allowed(update):
            user = update.effective_user
            logger.warning(f"Unauthorized access attempt: @{user.username if user else 'unknown'}")
            await update.message.reply_text("⛔ 未授权的用户，请联系管理员。")
            return
        return await func(update, context)
    return wrapper

# ── Strategy helpers ─────────────────────────────────────────
def get_strategy():
    """Create Enhanced CTA strategy with optimized params"""
    cfg = EnhancedConfig(
        ema_fast=20, ema_mid=50, ema_slow=100,
        donchian_fast=10, donchian_slow=50,
        w_ema=0.25, w_donchian_fast=0.20, w_donchian_slow=0.55,
        adx_period=14, adx_strong=28, adx_normal=25, adx_weak=18,
        atr_period=14,
        risk_per_trade=0.02, max_leverage=10.0, allow_short=True,
        tanh_scale=0.25,
        tp_atr_mult=3.0, scale_out_pct=0.30, chandelier_atr=2.8,
        vol_lookback=20, vol_threshold_high=1.3,
        dd_reduce_threshold=0.05, dd_min_size=0.30,
        bull_atr_stop=2.5, bear_atr_stop=1.0,
        bull_chandelier=3.3, bear_chandelier=2.3,
    )
    return EnhancedCTA(cfg)

def fetch_recent_data():
    """Fetch recent BTC/USDT 1h data for signal computation"""
    data_path = Path(FREQBOT_PATH) / "user_data" / "data" / "BTC_USDT_1h_2026.parquet"
    if data_path.exists():
        df = pd.read_parquet(str(data_path))
        return df
    return None

# ── Bot commands ─────────────────────────────────────────────

@guard
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🤖 <b>CTA Trend Bot</b> — 已启动\n\n"
        "基于学术文献优化的CTA趋势跟踪策略\n"
        "亏损比优化: Profit Factor 1.35 | Sharpe 1.62\n\n"
        "发送 /help 查看可用命令",
        parse_mode="HTML",
    )

@guard
async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "<b>📋 可用命令</b>\n\n"
        "/status  — 查看bot运行状态\n"
        "/signal  — 获取最新交易信号\n"
        "/position — 查看当前持仓 (模拟)\n"
        "/backtest — 运行快速回测\n"
        "/config  — 查看当前策略参数\n"
        "/help    — 显示此帮助",
        parse_mode="HTML",
    )

@guard
async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = await update.message.reply_text("⏳ 正在获取最新市场数据...")

    try:
        df = fetch_recent_data()
        if df is None:
            await msg.edit_text("❌ 未找到数据文件，请先运行回测拉取数据")
            return

        strategy = get_strategy()
        signals = strategy.compute_signals(df)
        last = signals.iloc[-1]
        prev = signals.iloc[-2]

        price = last["close"]
        sig = last["signal"]
        sig_cont = last["signal_continuous"]
        adx_val = last["adx"]
        atr_val = last["atr"]
        regime = last["regime"]
        emsemble = last["ensemble_raw"]
        vol_ratio = last["vol_ratio"]

        signal_text = "🟢 LONG" if sig > 0 else "🔴 SHORT" if sig < 0 else "⚪ FLAT"
        sig_pct = f"{sig_cont:.1%}"

        await msg.edit_text(
            f"<b>📊 Bot 状态</b> — <code>{df.index[-1].strftime('%Y-%m-%d %H:%M')}</code>\n\n"
            f"💰 价格: <b>${price:,.2f}</b>\n"
            f"📶 信号: <b>{signal_text}</b> ({sig_pct})\n"
            f"🎯 集成值: {emsemble:+.3f}\n"
            f"📐 ADX: {adx_val:.1f} | ATR: ${atr_val:,.2f}\n"
            f"🌊 波动率比率: {vol_ratio:.2f}\n"
            f"🏷️ 市场状态: <b>{regime}</b>\n\n"
            f"<i>策略: Enhanced CTA | 优化: Profit Factor 1.35</i>",
            parse_mode="HTML",
        )
    except Exception as e:
        logger.error(f"Status error: {e}")
        await msg.edit_text(f"❌ 获取状态失败: {e}")

@guard
async def cmd_signal(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = await update.message.reply_text("⏳ 计算交易信号...")

    try:
        df = fetch_recent_data()
        if df is None:
            await msg.edit_text("❌ 未找到数据文件")
            return

        strategy = get_strategy()
        signals = strategy.compute_signals(df)

        # Last 10 bars summary
        recent = signals.iloc[-10:]
        lines = ["<b>📶 最近10根K线信号</b>\n"]
        lines.append(f"<pre>{'Time':<12s} {'Price':>10s} {'Signal':>8s} {'ADX':>6s} {'Regime':>12s}</pre>")

        for _, row in recent.iterrows():
            ts = row.name.strftime("%m-%d %H:%M") if hasattr(row.name, 'strftime') else str(row.name)[-8:]
            sig_val = row["signal_continuous"]
            sig_str = f"{sig_val:+.2f}"
            lines.append(
                f"<pre>{ts:<12s} {row['close']:>10,.1f} "
                f"{sig_str:>8s} {row['adx']:>6.1f} {row['regime']:>12s}</pre>"
            )

        # Latest signal detail
        last = signals.iloc[-1]
        sig_cont = last["signal_continuous"]
        if abs(sig_cont) > 0.15:
            direction = "🟢 看多" if sig_cont > 0 else "🔴 看空"
            confidence = min(abs(sig_cont) * 100, 100)
            suggestion = f"\n\n<b>当前建议: {direction}</b> (信心: {confidence:.0f}%)"
        else:
            suggestion = "\n\n<b>当前建议: ⚪ 观望</b> (信号不够强)"

        lines.append(suggestion)
        lines.append(f"\n<i>最新: {df.index[-1]}</i>")

        await msg.edit_text("\n".join(lines), parse_mode="HTML")
    except Exception as e:
        logger.error(f"Signal error: {e}")
        await msg.edit_text(f"❌ 信号计算失败: {e}")

@guard
async def cmd_position(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "<b>💼 当前模拟持仓</b>\n\n"
        "⚠️ 实盘交易模块未激活\n"
        "当前为离线信号模式，不持实际仓位\n\n"
        "使用 /signal 查看最新交易信号",
        parse_mode="HTML",
    )

@guard
async def cmd_backtest(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = await update.message.reply_text("⏳ 正在运行快速回测 (2026数据)...\n这可能需要几秒钟...")

    try:
        import io
        df = fetch_recent_data()
        if df is None:
            await msg.edit_text("❌ 未找到数据文件")
            return

        strategy = get_strategy()
        equity_df, stats = strategy.run_backtest(df, capital=10000)

        text = (
            f"<b>📈 快速回测结果</b> — 2026年1h数据\n"
            f"<pre>"
            f"  总收益率:     {stats.get('total_return_pct', 0):>+8.2f}%\n"
            f"  年化收益:     {stats.get('ann_return_pct', 0):>8.2f}%\n"
            f"  夏普比率:     {stats.get('sharpe_ratio', 0):>8.3f}\n"
            f"  最大回撤:     {stats.get('max_drawdown_pct', 0):>8.2f}%\n"
            f"  盈亏比:       {stats.get('profit_factor', 0):>8.3f}\n"
            f"  总交易:       {stats.get('total_trades', 0):>8.0f}\n"
            f"  胜率:         {stats.get('win_rate', 0):>8.1f}%\n"
            f"  做多收益:     ${stats.get('long_pnl', 0):>8,.2f}\n"
            f"  做空收益:     ${stats.get('short_pnl', 0):>8,.2f}\n"
            f"</pre>"
        )

        await msg.edit_text(text, parse_mode="HTML")
    except Exception as e:
        logger.error(f"Backtest error: {e}")
        await msg.edit_text(f"❌ 回测失败: {e}")

@guard
async def cmd_config(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cfg = get_strategy().cfg
    text = (
        f"<b>⚙️ 当前策略参数</b> — Enhanced CTA\n"
        f"<pre>"
        f"  EMA:       {cfg.ema_fast}/{cfg.ema_mid}/{cfg.ema_slow}\n"
        f"  Donchian:   {cfg.donchian_fast}/{cfg.donchian_slow}\n"
        f"  Weights:    EMA={cfg.w_ema} DCfast={cfg.w_donchian_fast} DCslow={cfg.w_donchian_slow}\n"
        f"  ADX:        strong&gt;{cfg.adx_strong} normal&gt;{cfg.adx_normal} weak&gt;{cfg.adx_weak}\n"
        f"  Risk/Trade: {cfg.risk_per_trade*100:.0f}%\n"
        f"  Max Lev:    {cfg.max_leverage:.0f}x\n"
        f"  Short:      {'ON' if cfg.allow_short else 'OFF'}\n"
        f"  Tanh Scale: {cfg.tanh_scale}\n"
        f"  TP ATR:     {cfg.tp_atr_mult}x\n"
        f"  Scale Out:  {cfg.scale_out_pct*100:.0f}%\n"
        f"  Chandelier: {cfg.chandelier_atr} ATR\n"
        f"  Vol Thresh: {cfg.vol_threshold_high}\n"
        f"  Bull Stop:  {cfg.bull_atr_stop} ATR\n"
        f"  Bear Stop:  {cfg.bear_atr_stop} ATR\n"
        f"</pre>"
    )
    await update.message.reply_text(text, parse_mode="HTML")

@guard
async def cmd_unknown(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("未知命令，发送 /help 查看可用命令")

# ── Main ─────────────────────────────────────────────────────
async def setup_commands(app: Application):
    commands = [
        BotCommand("start", "启动bot"),
        BotCommand("help", "查看帮助"),
        BotCommand("status", "查看市场状态和信号"),
        BotCommand("signal", "查看最近10根K线信号"),
        BotCommand("position", "查看当前持仓"),
        BotCommand("backtest", "运行快速回测"),
        BotCommand("config", "查看策略参数"),
    ]
    await app.bot.set_my_commands(commands)

async def main():
    if not BOT_TOKEN:
        logger.error("BOT_TOKEN not set in .env file!")
        return

    app = Application.builder().token(BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("signal", cmd_signal))
    app.add_handler(CommandHandler("position", cmd_position))
    app.add_handler(CommandHandler("backtest", cmd_backtest))
    app.add_handler(CommandHandler("config", cmd_config))
    app.add_handler(MessageHandler(filters.COMMAND, cmd_unknown))

    # Set bot commands menu
    await setup_commands(app)

    logger.info(f"TGbot 启动中... 只响应 @{ALLOWED_USER}")
    logger.info("按 Ctrl+C 停止")

    await app.initialize()
    await app.start()
    await app.updater.start_polling(allowed_updates=Update.ALL_TYPES)

    try:
        # Keep running until interrupted
        await asyncio.Event().wait()
    except (KeyboardInterrupt, SystemExit):
        logger.info("TGbot 正在停止...")
    finally:
        await app.updater.stop()
        await app.stop()
        await app.shutdown()

if __name__ == "__main__":
    asyncio.run(main())
