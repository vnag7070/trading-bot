"""
alerts/notifier.py
Sends formatted trade signals via Slack and Telegram.
"""
import json
import requests
from typing import List, Optional
from loguru import logger
from config.settings import ALERTS


class AlertNotifier:
    """Handles Slack and Telegram notifications for trade signals."""

    def __init__(self):
        self.slack_token = ALERTS.slack_token
        self.slack_channel = ALERTS.slack_channel
        self.telegram_token = ALERTS.telegram_token
        self.telegram_chat_id = ALERTS.telegram_chat_id

    # ─── FORMAT SIGNAL ──────────────────────────────────────────
    def _format_signal_slack(self, signal) -> dict:
        """Build a rich Slack Block Kit message."""
        icon = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}.get(signal.signal, "⚪")
        status = "✅ ACTIONABLE" if signal.is_actionable else "⛔ MONITOR ONLY"

        color_map = {"BUY": "#36a64f", "SELL": "#ff0000", "HOLD": "#ffa500"}
        color = color_map.get(signal.signal, "#cccccc")

        blocks = [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": f"{icon}  {signal.ticker}  —  {signal.signal}  |  {status}"
                }
            },
            {"type": "divider"},
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*Date:* {signal.date}"},
                    {"type": "mrkdwn", "text": f"*Confidence:* {signal.confidence:.0%}"},
                    {"type": "mrkdwn", "text": f"*Entry:* ${signal.entry_price:.2f}"},
                    {"type": "mrkdwn", "text": f"*Stop Loss:* ${signal.stop_loss:.2f}"},
                    {"type": "mrkdwn", "text": f"*Target:* ${signal.target_price:.2f}"},
                    {"type": "mrkdwn", "text": f"*R/R Ratio:* {signal.risk_reward_ratio:.1f}:1"},
                    {"type": "mrkdwn", "text": f"*Position Size:* {signal.position_size_pct:.1%}"},
                    {"type": "mrkdwn", "text": f"*Max Loss:* {signal.max_loss_pct:.1%}"},
                    {"type": "mrkdwn", "text": f"*Regime:* {signal.regime}"},
                    {"type": "mrkdwn", "text": f"*SPY Regime:* {signal.spy_regime}"},
                    {"type": "mrkdwn", "text": f"*VIX:* {signal.vix:.1f}"},
                    {"type": "mrkdwn", "text": f"*Sentiment:* {signal.sentiment_score:+.2f}"},
                ]
            },
            {"type": "divider"},
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Technical Scores:*\n"
                         f"• Trend: {signal.technical_scores.get('trend', 0):.1f}/10  "
                         f"• Momentum: {signal.technical_scores.get('momentum', 0):.1f}/10  "
                         f"• Volume: {signal.technical_scores.get('volume', 0):.1f}/10\n"
                         f"• Volatility: {signal.technical_scores.get('volatility', 0):.1f}/10  "
                         f"• Key Levels: {signal.technical_scores.get('key_levels', 0):.1f}/10  "
                         f"• *Total: {signal.technical_scores.get('total', 0):.1f}/10*"}
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Reasoning:*\n{signal.reasoning}"}
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"*Invalidation:*\n{signal.invalidation}"}
            },
        ]

        if signal.high_risk_flag:
            blocks.append({
                "type": "section",
                "text": {"type": "mrkdwn",
                         "text": "⚠️ *HIGH RISK FLAG* — Elevated VIX, upcoming earnings, or high IV Rank"}
            })

        if signal.rejection_reasons:
            blocks.append({
                "type": "section",
                "text": {"type": "mrkdwn",
                         "text": "❌ *Rejection Reasons:*\n" + "\n".join(f"• {r}" for r in signal.rejection_reasons)}
            })

        return {"color": color, "blocks": blocks}

    def _format_signal_telegram(self, signal) -> str:
        """Build a Telegram HTML message."""
        icon = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}.get(signal.signal, "⚪")
        status = "✅ ACTIONABLE" if signal.is_actionable else "⛔ Monitor Only"

        msg = (
            f"{icon} <b>{signal.ticker} — {signal.signal}</b>  {status}\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"📅 <b>Date:</b> {signal.date}\n"
            f"🎯 <b>Confidence:</b> {signal.confidence:.0%}\n"
            f"💵 <b>Entry:</b> ${signal.entry_price:.2f}\n"
            f"🛑 <b>Stop Loss:</b> ${signal.stop_loss:.2f}\n"
            f"🎯 <b>Target:</b> ${signal.target_price:.2f}\n"
            f"⚖️ <b>R/R:</b> {signal.risk_reward_ratio:.1f}:1\n"
            f"📊 <b>Size:</b> {signal.position_size_pct:.1%} of portfolio\n"
            f"📉 <b>Max Loss:</b> {signal.max_loss_pct:.1%}\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"🌍 <b>Regime:</b> {signal.regime} (SPY: {signal.spy_regime})\n"
            f"😱 <b>VIX:</b> {signal.vix:.1f}\n"
            f"📰 <b>Sentiment:</b> {signal.sentiment_score:+.2f}\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<b>Scores:</b> Trend {signal.technical_scores.get('trend',0):.0f} | "
            f"Mom {signal.technical_scores.get('momentum',0):.0f} | "
            f"Vol {signal.technical_scores.get('volume',0):.0f} | "
            f"Total {signal.technical_scores.get('total',0):.1f}/10\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"💭 {signal.reasoning}\n"
            f"❌ <i>{signal.invalidation}</i>"
        )

        if signal.high_risk_flag:
            msg += "\n\n⚠️ <b>HIGH RISK FLAG</b>"

        if signal.rejection_reasons:
            msg += "\n\n🚫 <b>Blocked:</b>\n" + "\n".join(f"• {r}" for r in signal.rejection_reasons)

        return msg

    # ─── SEND METHODS ────────────────────────────────────────────
    def send_slack(self, signal) -> bool:
        if not self.slack_token:
            logger.debug("Slack token not configured")
            return False

        try:
            formatted = self._format_signal_slack(signal)
            payload = {
                "channel": self.slack_channel,
                "attachments": [formatted],
            }
            resp = requests.post(
                "https://slack.com/api/chat.postMessage",
                headers={"Authorization": f"Bearer {self.slack_token}"},
                json=payload,
                timeout=10,
            )
            data = resp.json()
            if data.get("ok"):
                logger.info(f"Slack alert sent for {signal.ticker}")
                return True
            else:
                logger.warning(f"Slack error: {data.get('error')}")
                return False
        except Exception as e:
            logger.error(f"Slack send failed: {e}")
            return False

    def send_telegram(self, signal) -> bool:
        if not self.telegram_token:
            logger.debug("Telegram token not configured")
            return False

        try:
            text = self._format_signal_telegram(signal)
            url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
            payload = {
                "chat_id": self.telegram_chat_id,
                "text": text,
                "parse_mode": "HTML",
            }
            resp = requests.post(url, json=payload, timeout=10)
            if resp.status_code == 200:
                logger.info(f"Telegram alert sent for {signal.ticker}")
                return True
            else:
                logger.warning(f"Telegram error: {resp.text}")
                return False
        except Exception as e:
            logger.error(f"Telegram send failed: {e}")
            return False

    def send_all(self, signal) -> None:
        """Send to all configured channels."""
        self.send_slack(signal)
        self.send_telegram(signal)

    # ─── OPTIONS ALERTS ──────────────────────────────────────────
    def _format_options_telegram(self, stock_signal, strategy) -> str:
        """Build Telegram HTML message for an options strategy."""
        strategy_icons = {
            "LONG_CALL":        "📈🟢",
            "LONG_PUT":         "📉🔴",
            "BULL_CALL_SPREAD":  "📊🟢",
            "BEAR_PUT_SPREAD":   "📊🔴",
            "BULL_PUT_SPREAD":   "💰🟢",
            "BEAR_CALL_SPREAD":  "💰🔴",
            "IRON_CONDOR":      "🦅⚖️",
            "SKIP":             "💤",
        }
        icon = strategy_icons.get(strategy.strategy_name, "⚪")
        status = "✅ ACTIONABLE" if strategy.is_actionable else "⛔ Skip"
        leg1 = strategy.leg1
        leg2 = strategy.leg2

        msg = (
            f"{icon} <b>{stock_signal.ticker} — {strategy.strategy_name.replace('_', ' ')}</b>  {status}\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"📊 <b>Stock Signal:</b> {stock_signal.signal} ({stock_signal.confidence:.0%} confidence)\n"
            f"🌐 <b>IV Regime:</b> {strategy.iv_regime.upper()}\n"
            f"━━━━━━━━━━━━━━━━━━\n"
        )

        if strategy.strategy_name == "SKIP":
            msg += f"⛔ {'; '.join(strategy.rejection_reasons)}"
            return msg

        if leg1:
            msg += (
                f"📌 <b>Leg 1:</b> ${leg1.strike} {leg1.option_type.upper()}  "
                f"Δ={leg1.delta:+.2f}  Θ=${leg1.theta:.2f}/day  IV={leg1.iv:.0%}\n"
                f"   Premium: ${leg1.premium:.2f}  ({leg1.dte} DTE)\n"
            )
        if leg2:
            msg += (
                f"📌 <b>Leg 2:</b> ${leg2.strike} {leg2.option_type.upper()}  "
                f"Δ={leg2.delta:+.2f}  Θ=${leg2.theta:.2f}/day  IV={leg2.iv:.0%}\n"
                f"   Premium: ${leg2.premium:.2f}  ({leg2.dte} DTE)\n"
            )

        msg += "━━━━━━━━━━━━━━━━━━\n"

        if strategy.net_debit > 0:
            msg += f"💵 <b>Net Debit:</b> ${strategy.net_debit:.2f}/share\n"
        if strategy.net_credit > 0:
            msg += f"💵 <b>Net Credit:</b> ${strategy.net_credit:.2f}/share\n"

        msg += (
            f"📦 <b>Contracts:</b> {strategy.contracts}  (${strategy.total_cost:,.0f} total  |  "
            f"{strategy.portfolio_risk_pct:.1%} of portfolio)\n"
            f"📈 <b>Max Profit:</b> ${strategy.max_profit:,.0f}\n"
            f"📉 <b>Max Loss:</b>   ${strategy.max_loss:,.0f}  (R/R {strategy.risk_reward:.1f}:1)\n"
        )

        if strategy.breakeven2 > 0:
            msg += f"⚖️ <b>Breakevens:</b> ${strategy.breakeven:.2f} — ${strategy.breakeven2:.2f}\n"
        else:
            msg += f"⚖️ <b>Breakeven:</b> ${strategy.breakeven:.2f}\n"

        msg += (
            f"🛑 <b>Stop:</b> exit if worth ${strategy.stop_premium:.2f}\n"
            f"🎯 <b>Target:</b> exit if worth ${strategy.target_premium:.2f}\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"💭 {strategy.reasoning[:300]}{'…' if len(strategy.reasoning) > 300 else ''}"
        )
        return msg

    def _format_options_slack(self, stock_signal, strategy) -> dict:
        """Build Slack Block Kit message for options strategy."""
        strategy_icons = {
            "LONG_CALL": "📈",   "LONG_PUT": "📉",
            "BULL_CALL_SPREAD": "📊", "BEAR_PUT_SPREAD": "📊",
            "BULL_PUT_SPREAD": "💰",  "BEAR_CALL_SPREAD": "💰",
            "IRON_CONDOR": "🦅",      "SKIP": "💤",
        }
        icon = strategy_icons.get(strategy.strategy_name, "⚪")
        color = ("#36a64f" if strategy.direction == "bullish"
                 else "#ff0000" if strategy.direction == "bearish"
                 else "#ffa500")

        leg1 = strategy.leg1
        leg2 = strategy.leg2
        leg_text = ""
        if leg1:
            leg_text += (f"*Leg 1:* ${leg1.strike} {leg1.option_type.upper()}  "
                         f"Δ={leg1.delta:+.2f}  Θ=${leg1.theta:.2f}/day  "
                         f"IV={leg1.iv:.0%}  Premium=${leg1.premium:.2f}\n")
        if leg2:
            leg_text += (f"*Leg 2:* ${leg2.strike} {leg2.option_type.upper()}  "
                         f"Δ={leg2.delta:+.2f}  Θ=${leg2.theta:.2f}/day  "
                         f"IV={leg2.iv:.0%}  Premium=${leg2.premium:.2f}\n")

        pnl_text = (
            f"• Max Profit: ${strategy.max_profit:,.0f}  |  Max Loss: ${strategy.max_loss:,.0f}"
            f"  |  R/R: {strategy.risk_reward:.1f}:1\n"
            f"• Breakeven: ${strategy.breakeven:.2f}"
            + (f" — ${strategy.breakeven2:.2f}" if strategy.breakeven2 > 0 else "") + "\n"
            + (f"• Net Debit: ${strategy.net_debit:.2f}/share" if strategy.net_debit > 0
               else f"• Net Credit: ${strategy.net_credit:.2f}/share")
        )

        blocks = [
            {"type": "header", "text": {"type": "plain_text",
             "text": (f"{icon}  {stock_signal.ticker}  —  "
                      f"{strategy.strategy_name.replace('_', ' ')}  "
                      f"[{strategy.iv_regime.upper()} IV]  "
                      f"{'✅ ACTIONABLE' if strategy.is_actionable else '⛔ SKIP'}")}},
            {"type": "divider"},
            {"type": "section", "fields": [
                {"type": "mrkdwn",
                 "text": f"*Stock Signal:* {stock_signal.signal} ({stock_signal.confidence:.0%})"},
                {"type": "mrkdwn",
                 "text": f"*Contracts:* {strategy.contracts} (${strategy.total_cost:,.0f})"},
                {"type": "mrkdwn",
                 "text": f"*Portfolio Risk:* {strategy.portfolio_risk_pct:.1%}"},
                {"type": "mrkdwn",
                 "text": f"*Direction:* {strategy.direction.capitalize()}"},
            ]},
            {"type": "section",
             "text": {"type": "mrkdwn", "text": f"*Legs:*\n{leg_text}"}},
            {"type": "section",
             "text": {"type": "mrkdwn", "text": f"*P&L:*\n{pnl_text}"}},
            {"type": "section", "text": {"type": "mrkdwn",
             "text": (f"*Exit Rules:* Stop at ${strategy.stop_premium:.2f} "
                      f"| Target at ${strategy.target_premium:.2f}")}},
            {"type": "section", "text": {"type": "mrkdwn",
             "text": f"*Reasoning:*\n{strategy.reasoning[:500]}"}},
        ]
        return {"color": color, "blocks": blocks}

    def send_options_alert(self, stock_signal, options_strategy) -> None:
        """Send options strategy alert via all configured channels."""
        if not options_strategy.is_actionable:
            logger.debug(
                f"Options strategy for {stock_signal.ticker} not actionable — skipping alert")
            return

        if self.slack_token:
            try:
                formatted = self._format_options_slack(stock_signal, options_strategy)
                payload = {"channel": self.slack_channel, "attachments": [formatted]}
                resp = requests.post(
                    "https://slack.com/api/chat.postMessage",
                    headers={"Authorization": f"Bearer {self.slack_token}"},
                    json=payload, timeout=10,
                )
                if resp.json().get("ok"):
                    logger.info(f"Options Slack alert sent for {stock_signal.ticker}")
            except Exception as e:
                logger.error(f"Options Slack send failed: {e}")

        if self.telegram_token:
            try:
                text = self._format_options_telegram(stock_signal, options_strategy)
                requests.post(
                    f"https://api.telegram.org/bot{self.telegram_token}/sendMessage",
                    json={"chat_id": self.telegram_chat_id,
                          "text": text, "parse_mode": "HTML"},
                    timeout=10,
                )
                logger.info(f"Options Telegram alert sent for {stock_signal.ticker}")
            except Exception as e:
                logger.error(f"Options Telegram send failed: {e}")

    def send_daily_summary(self, signals: List) -> None:
        """Send a daily digest of all signals."""
        buy_signals = [s for s in signals if s.signal == "BUY" and s.is_actionable]
        sell_signals = [s for s in signals if s.signal == "SELL" and s.is_actionable]
        hold_signals = [s for s in signals if s.signal == "HOLD"]

        summary = (
            f"📊 <b>Daily Signal Summary — {signals[0].date if signals else 'N/A'}</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"🟢 BUY ({len(buy_signals)}): {', '.join(s.ticker for s in buy_signals) or 'None'}\n"
            f"🔴 SELL ({len(sell_signals)}): {', '.join(s.ticker for s in sell_signals) or 'None'}\n"
            f"🟡 HOLD ({len(hold_signals)}): {', '.join(s.ticker for s in hold_signals) or 'None'}\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"SPY Regime: {signals[0].spy_regime.upper() if signals else 'N/A'} | "
            f"VIX: {signals[0].vix if signals else 'N/A'}"
        )

        if self.telegram_token:
            try:
                requests.post(
                    f"https://api.telegram.org/bot{self.telegram_token}/sendMessage",
                    json={"chat_id": self.telegram_chat_id, "text": summary, "parse_mode": "HTML"},
                    timeout=10,
                )
            except Exception as e:
                logger.error(f"Summary send failed: {e}")
