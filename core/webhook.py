"""
Webhook integrations for sending trade signals to external services.
Supports Discord, Slack, and generic webhooks.
"""

import logging
import json
from typing import Optional
from urllib.request import Request, urlopen
from urllib.error import URLError

from core.models import TradeSignal, Directive

logger = logging.getLogger(__name__)


class WebhookClient:
    """Send signals to Discord, Slack, or generic webhook endpoints."""
    
    def __init__(self):
        """Initialize webhook client."""
        self.discord_webhook: Optional[str] = None
        self.slack_webhook: Optional[str] = None
        self.generic_webhook: Optional[str] = None
        
    def set_discord_webhook(self, url: str):
        """Set Discord webhook URL."""
        self.discord_webhook = url
        
    def set_slack_webhook(self, url: str):
        """Set Slack webhook URL."""
        self.slack_webhook = url
        
    def set_generic_webhook(self, url: str):
        """Set generic webhook URL."""
        self.generic_webhook = url
        
    def send_signal(
        self,
        signal: TradeSignal,
        asset: str,
        timeframe: str,
        confidence_threshold: int = 78,
    ) -> bool:
        """
        Send trade signal to configured webhooks.
        
        Args:
            signal: The TradeSignal to send
            asset: Asset pair
            timeframe: Timeframe
            confidence_threshold: Only send if confidence >= this (default 78)
            
        Returns:
            True if sent successfully to at least one webhook
        """
        # Only send high-confidence signals
        if signal.confidence_percentage < confidence_threshold:
            logger.debug(f"Signal confidence {signal.confidence_percentage}% below threshold {confidence_threshold}%")
            return False
        
        # Build message
        message = self._build_message(signal, asset, timeframe)
        
        sent = False
        if self.discord_webhook:
            if self._send_discord(message, signal):
                sent = True
        if self.slack_webhook:
            if self._send_slack(message, signal):
                sent = True
        if self.generic_webhook:
            if self._send_generic(message):
                sent = True
                
        return sent
    
    def _build_message(self, signal: TradeSignal, asset: str, timeframe: str) -> str:
        """Build a human-readable signal message."""
        emoji = "🟢" if signal.directive == Directive.CALL else "🔴" if signal.directive == Directive.PUT else "⚪"
        return (
            f"{emoji} **{signal.directive.value}** | {asset} @ {timeframe}\n"
            f"💯 Confidence: {signal.confidence_percentage}%\n"
            f"📊 Confluence: {signal.strategy_confluence_score}/10\n"
            f"🎯 Expiry: {signal.recommended_expiration_candles} candles\n"
            f"📈 Phase: {signal.market_phase.value}\n"
            f"📝 {signal.analysis_summary}\n"
            f"🚫 Invalidation: {signal.invalidation_trigger}"
        )
    
    def _send_discord(self, message: str, signal: TradeSignal) -> bool:
        """Send to Discord webhook."""
        try:
            # Choose color based on directive
            color = 0x00FF00 if signal.directive == Directive.CALL else 0xFF0000 if signal.directive == Directive.PUT else 0xFFFF00
            
            payload = {
                "embeds": [{
                    "title": f"{signal.directive.value} Signal",
                    "description": message,
                    "color": color,
                    "fields": [
                        {"name": "Confidence", "value": f"{signal.confidence_percentage}%", "inline": True},
                        {"name": "Confluence", "value": f"{signal.strategy_confluence_score}/10", "inline": True},
                    ]
                }]
            }
            
            req = Request(
                self.discord_webhook,
                data=json.dumps(payload).encode('utf-8'),
                headers={'Content-Type': 'application/json'}
            )
            with urlopen(req, timeout=10) as response:
                if response.status == 204:
                    logger.info("Signal sent to Discord")
                    return True
        except URLError as e:
            logger.error(f"Discord webhook failed: {e}")
        except Exception as e:
            logger.error(f"Discord send error: {e}")
        return False
    
    def _send_slack(self, message: str, signal: TradeSignal) -> bool:
        """Send to Slack webhook."""
        try:
            color = "good" if signal.directive == Directive.CALL else "danger" if signal.directive == Directive.PUT else "warning"
            
            payload = {
                "attachments": [{
                    "color": color,
                    "title": f"{signal.directive.value} Signal",
                    "text": message,
                    "fields": [
                        {"title": "Confidence", "value": f"{signal.confidence_percentage}%", "short": True},
                        {"title": "Confluence", "value": f"{signal.strategy_confluence_score}/10", "short": True},
                    ]
                }]
            }
            
            req = Request(
                self.slack_webhook,
                data=json.dumps(payload).encode('utf-8'),
                headers={'Content-Type': 'application/json'}
            )
            with urlopen(req, timeout=10) as response:
                if response.status == 200:
                    logger.info("Signal sent to Slack")
                    return True
        except URLError as e:
            logger.error(f"Slack webhook failed: {e}")
        except Exception as e:
            logger.error(f"Slack send error: {e}")
        return False
    
    def _send_generic(self, message: str) -> bool:
        """Send to generic webhook."""
        try:
            payload = {"signal": message}
            req = Request(
                self.generic_webhook,
                data=json.dumps(payload).encode('utf-8'),
                headers={'Content-Type': 'application/json'}
            )
            with urlopen(req, timeout=10) as response:
                if 200 <= response.status < 300:
                    logger.info("Signal sent to generic webhook")
                    return True
        except URLError as e:
            logger.error(f"Generic webhook failed: {e}")
        except Exception as e:
            logger.error(f"Generic webhook send error: {e}")
        return False
